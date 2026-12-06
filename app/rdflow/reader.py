"""The prompt reader, quantized: Qwen3-VL-4B-Instruct's first 27 decoder layers as an 8-bit GGUF, run by llama.cpp.

RD Flow 64 was trained on these features: raw caption tokens (no chat template, no BOS), the decoder cut after layer
27, read through the model's final norm and then RMS-normalised per token, at most 512 tokens. llama.cpp returns the
hidden state after the final norm (pooling "none"), so the only post-processing left is the per-token RMS norm.

Compared with the original bfloat16 PyTorch reader (6.2 GB), the Q8_0 file is 3.3 GB, needs no `transformers`, and
reads a ~230-token caption in about 1-2 s on a modern CPU instead of 7-20 s. See docs/quantization-report.md.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import torch

TEXT_LEN = 512          # tokens; longer captions are cut, exactly like the original reader
TEXT_DIM = 2560


def cpu_budget() -> int:
    """CPUs this process may really use: the affinity mask and any container (cgroup) quota, not the host's count."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]     # cgroup v2
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        try:                                                                       # cgroup v1
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                n = min(n, max(1, quota // period))
        except (OSError, ValueError):
            pass
    return max(1, n)


def threads_hint() -> None:
    """Keep PyTorch's CPU threads within the CPUs we really have (unless the user set OMP_NUM_THREADS)."""
    if "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(torch.get_num_threads(), cpu_budget()))


class GGUFReader:
    """Captions -> [B, L, 2560] bfloat16 features and the [B, L] mask, like the original TextEncoder."""

    def __init__(self, path: str, gpu: bool = False, threads: int | None = None):
        import llama_cpp

        self.path = path
        self.device = "llama.cpp " + ("GPU" if gpu else "CPU")
        self._lock = threading.Lock()      # one llama context; calls are serialised
        # use_mmap=False: llama.cpp repacks Q8_0 weights for faster CPU matmuls. With mmap the file pages stay resident
        # next to the repacked copy (7.0 GB RSS on Apple Silicon); reading the file once instead keeps one copy (4.2 GB)
        # with identical output and speed.
        self._m = llama_cpp.Llama(
            model_path=path, embedding=True, pooling_type=llama_cpp.LLAMA_POOLING_TYPE_NONE,
            n_ctx=TEXT_LEN, n_batch=TEXT_LEN, n_ubatch=TEXT_LEN, n_gpu_layers=-1 if gpu else 0,
            n_threads=threads or cpu_budget(), use_mmap=False, verbose=False)

    def _one(self, caption: str) -> torch.Tensor:
        with self._lock:
            rows = self._m.embed(caption, normalize=False, truncate=True)
        h = torch.from_numpy(np.asarray(rows, dtype=np.float32).reshape(-1, TEXT_DIM))
        return torch.nn.functional.rms_norm(h, (TEXT_DIM,)).to(torch.bfloat16)

    @torch.no_grad()
    def __call__(self, prompts: list[str]):
        feats = [self._one(p) for p in prompts]
        L = max(f.shape[0] for f in feats)
        out = torch.zeros(len(feats), L, TEXT_DIM, dtype=torch.bfloat16)
        mask = torch.zeros(len(feats), L, dtype=torch.bool)
        for i, f in enumerate(feats):          # right padding, zeroed, as the original reader returns
            out[i, :f.shape[0]] = f
            mask[i, :f.shape[0]] = True
        return out, mask
