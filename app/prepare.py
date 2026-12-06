"""Download the Pixelot model files (drawing model + 8-bit prompt reader, about 3.9 GB) into the offline cache.

While the model repo is private, log in first: `hf auth login`, or set HF_TOKEN.
"""
import os
from pathlib import Path

from huggingface_hub import snapshot_download

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    snapshot_download(
        os.environ.get("PIXELOT_MODEL_REPO", "matrixy/pixelot"),
        cache_dir=root / "models",
        allow_patterns=["config.json", "rd-flow-64.safetensors", "text_encoder/*.gguf"],
    )
    print("Pixelot model files are ready.", flush=True)
