# Pixelot

Make transparent **64 × 64 pixel-art sprites** on a local canvas. Describe a sprite, try variations, swap its palette, and export a PNG. After downloading the weights, you can work offline.

Pixelot uses [RD Flow 64 by Retro Diffusion](https://retrodiffusion.ai) with an 8-bit prompt reader quantized by **Yossi Elkrief**. The reader runs on the CPU by default. The drawing model uses Apple Metal or CUDA when available and can run on the CPU.

[Install](#install) · [Benchmarks](#benchmarks) · [Model on Hugging Face](https://huggingface.co/matrixy/pixelot) · [Licenses](#license-and-credits)

[![Pixelot demo showing a prompt becoming a sprite, a sepia recolor, and a finished sprite set](docs/media/pixelot-demo.gif)](docs/media/pixelot-launch.mp4)

**[Watch the full launch video · 35 seconds](docs/media/pixelot-launch.mp4)**

## Install

You’ll need Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and enough disk space for a **3.9 GB** model download plus Python packages. Install a C/C++ toolchain if `llama-cpp-python` builds from source. Use Xcode Command Line Tools on macOS (`xcode-select --install`) or your distribution’s development tools (`build-essential` on Debian or Ubuntu).

Pixelot was tested on Apple Silicon. The Linux CPU setup below targets x86-64, including NUCs. The M5 Max test used **5.3 GB** of process memory while generating. **16 GB** of system RAM is a practical starting point. Performance on a Mac mini or Linux NUC still needs measurement.

```sh
git clone https://github.com/MaTriXy/pixelot.git
cd pixelot/app
uv venv --python 3.11 env
```

Install PyTorch for your platform. For NVIDIA, use the wheel recommended by the [PyTorch installer](https://pytorch.org/get-started/locally/).

**Apple Silicon**

```sh
uv pip install --python env/bin/python torch
```

**Linux x86-64 · CPU only**

```sh
uv pip install --python env/bin/python torch --index-url https://download.pytorch.org/whl/cpu
```

Then install Pixelot’s dependencies, download the weights, and start the app.

```sh
uv pip install --python env/bin/python -r requirements.txt
./env/bin/python prepare.py
./env/bin/python server.py
```

Open the `http://127.0.0.1:<port>` address printed by the server. Pixelot is a single-user app that listens on loopback. While the model repository is private, run `./env/bin/hf auth login` before `prepare.py` with a read token that has access to the repo. Subsequent launches only need `./env/bin/python server.py`. Run `prepare.py` again if you change model repositories or clear the model cache.

## Make a sprite

1. Click anywhere on the canvas or press **N**. Try *A small brass lantern with orange glass, a curved metal handle, and warm amber highlights. Three-quarter view, crisp pixel art, transparent background.*
2. Press **Enter** to generate it. Drag sprites into place and use the canvas selector to organize them into separate boards.
3. Select a sprite to **Make variation**, open **Palette…**, or **Download PNG**. Use **Save recolor** to make a palette-swapped copy.

Canvases autosave in `app/data/canvas.sqlite3`. Stop Pixelot before backing up the `app/data` directory. The model cache lives separately under `app/models`.

## Benchmarks

The RD Flow 64 drawing weights are unchanged. Only the Qwen prompt reader was converted to GGUF and quantized to Q8_0.

| Metric | Original reader | Pixelot Q8_0 |
|---|---:|---:|
| Prompt reader download | 6.2 GB | 3.3 GB |
| Total weights download | 6.8 GB | 3.9 GB |
| Prompt reader memory, in process | 5.9 GB | 4.2 GB |
| CPU time for a ~230-token prompt | 7.3 s | 1.1 s |
| Mean CLIP prompt adherence | 0.339 | 0.340 |

Benchmarks used an Apple M5 Max. Prompt timings used six CPU threads and compare PyTorch bfloat16 with llama.cpp Q8_0. Image evaluation used 56 prompts and two seeds per prompt. Same-seed images averaged **0.988** CLIP similarity to the originals. Pixel-level differences are expected. The [benchmark report](docs/quantization-report.md) includes comparisons, raw scores, and reproduction steps.

## Configuration

| Variable | Default | Use |
|---|---|---|
| `PORT` | Automatic | Choose a fixed loopback port, for example `PORT=7860`. |
| `PIXELOT_DATA` | `app/data` | Store canvases in a different directory. |
| `PIXELOT_MODEL_REPO` | `matrixy/pixelot` | Download and load a compatible model snapshot from Hugging Face. |
| `PIXELOT_READER_GPU` | `0` | Set to `1` with a Metal- or CUDA-enabled llama-cpp-python build to offload the reader. |
| `OMP_NUM_THREADS` | Automatic | Set the PyTorch CPU thread count. |

## License and credits

Pixelot’s code is [MIT-licensed](LICENSE), building on [Pixelgen](https://github.com/cocktailpeanut/pixelgen) by cocktailpeanut and the [RD Flow 64 inference code](https://github.com/Retro-Diffusion/rd-flow-64). The [Qwen prompt reader](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) is Apache 2.0.

The drawing weights are **RD Flow 64 by Retro Diffusion**, copyright © 2026 Astropulse, LLC, under the [RD Flow 64 Model License](licenses/RD-FLOW-64-MODEL-LICENSE.md). Running or redistributing those weights is limited to non-commercial purposes under that license. Section 5 permits commercial use of generated images, including pre-generated game assets. Section 4 prohibits using those images to train, fine-tune, or distill models. See [NOTICE.md](NOTICE.md) for the component licenses and changes.
