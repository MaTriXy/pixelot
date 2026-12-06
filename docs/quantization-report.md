# Prompt reader quantization report

Pixelot uses **Q8_0** for RD Flow 64’s 3.1B-parameter prompt reader. It reduces the reader from 6.2 GB to 3.3 GB and maintains the original’s mean CLIP prompt adherence on this test set. Q4_K_M reduces the reader to 2.0 GB at the cost of larger same-seed image changes.

## Method

- The 27-layer reader was repackaged as a Qwen3 text model (`tools/quantize/make_hf_qwen3.py`). For text-only input,
  Qwen3-VL's multi-axis rotary positions reduce to standard rotary positions, so the plain Qwen3 architecture computes
  the same thing. Then it was converted to GGUF with llama.cpp and quantized to Q8_0, Q6_K, Q5_K_M and Q4_K_M.
- Reference: RD Flow 64's own PyTorch bfloat16 reader, exactly as Pixelgen runs it.
- 56 prompts: the 41 official RD Flow 64 example captions plus 15 short prompts. Two seeds per prompt, 112 images per configuration. The six compared configurations produced 672 images, plus 112 images in the reference determinism rerun.
- Same drawing model, seeds and settings for every run. The drawing model gives identical output when rerun on the same
  input (112/112), so the comparison isolates the prompt-reader implementation and precision.
- Hardware: Apple M5 Max, prompt reader on CPU (6 threads), drawing model on the Apple GPU.

## Results

| | Original | llama.cpp bf16 (no quantization) | Q8_0 | Q6_K | Q5_K_M | Q4_K_M | Different seed |
|---|---|---|---|---|---|---|---|
| File size | 6.2 GB | 6.2 GB | 3.3 GB | 2.6 GB | 2.2 GB | 2.0 GB | |
| Reader RAM (llama.cpp estimate) | 5.9 GB measured | 6.6 GB | 3.9 GB | 3.1 GB | 2.8 GB | 2.6 GB | |
| ~230-token prompt, CPU, 6 threads | 7.3 s | 1.2 s | 1.1 s | 1.9 s | 1.8 s | 2.5 s | |
| Feature cosine vs original (long) | 1 | 0.99992 | 0.99960 | 0.99857 | 0.99669 | 0.99012 | |
| Prompt adherence, CLIP (mismatched = 0.174) | 0.339 | 0.339 | 0.340 | 0.339 | 0.339 | 0.339 | |
| Same-seed image similarity, CLIP | 1 | 0.991 | 0.988 | 0.983 | 0.981 | 0.971 | 0.946 |
| Same-seed shape overlap (alpha IoU) | 1 | 0.992 | 0.986 | 0.974 | 0.967 | 0.945 | 0.820 |
| Same-seed colour shift (mean OKLab ΔE) | 0 | 0.017 | 0.023 | 0.035 | 0.043 | 0.061 | 0.165 |

Findings:

- **Quality.** Mean CLIP prompt adherence varies by about 0.001 across configurations. Q8_0 stays closest to the original among the quantized variants. The unquantized llama.cpp run scored 0.991 on same-seed image similarity, so changing the reader implementation also affects the result.
- **Speed.** On the M5 Max, llama.cpp bfloat16 and Q8_0 both read a long prompt in about 1.2 s or less. Q4_K_M took 2.5 s. The timings compare both a runtime change and a precision change, and may rank differently on other CPUs.
- **Memory.** The command-line runner peaked about 1.5–2 GB above llama.cpp’s allocation estimates shown in the table. Use the in-process measurement below for the app footprint.
- **In the app** (llama-cpp-python, `use_mmap=False`): the Q8 reader measures 4.2 GB resident and reads a
  217-token prompt in ~1 s. The whole Pixelot server, reader and drawing model together, measures 5.3 GB while
  generating. With memory mapping enabled, the reader alone reached 7.0 GB RSS on the same Apple Silicon setup. The in-process figures describe the M5 Max test and should be remeasured on target hardware.

![Prompts 1-14](img/grid_1.png)
![Largest Q4 changes](img/grid_worst_q4.png)

More pages: [2](img/grid_2.png), [3](img/grid_3.png), [4](img/grid_4.png). Raw numbers: [scores.json](scores.json),
[clip.json](clip.json).

## Not yet measured

- Speed on Intel/AMD CPUs (the target Linux NUC). The ranking between quantization levels may differ there.
- End-to-end seconds per sprite on the target machines.

## Reproduce

See [tools/quantize/README.md](../tools/quantize/README.md).
