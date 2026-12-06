# Notices and credits

## Code

- [Pixelgen](https://github.com/cocktailpeanut/pixelgen) by cocktailpeanut. Pixelot adapts the local server and canvas UI, bundles the inference engine, and downloads weights from the Pixelot model repository. The original [MIT license](licenses/PIXELGEN-MIT.txt) applies.
- [RD Flow 64 inference code](https://github.com/Retro-Diffusion/rd-flow-64) by Astropulse, LLC (Retro Diffusion). Pixelot bundles the inference engine, replaces the PyTorch text encoder with a llama.cpp GGUF reader, and omits the optional prompt-writing and ComfyUI modules. The original [MIT license](licenses/RD-FLOW-64-CODE-MIT.txt) applies.

## Weights

Pixelot retrieves its model files from [matrixy/pixelot](https://huggingface.co/matrixy/pixelot).

- [RD Flow 64 by Retro Diffusion](https://retrodiffusion.ai). Copyright © 2026 Astropulse, LLC (Retro Diffusion). The drawing weights and configuration are distributed unchanged under the [RD Flow 64 Model License](licenses/RD-FLOW-64-MODEL-LICENSE.md). Sections 2 and 3 govern use and redistribution for non-commercial purposes. Section 5 permits commercial use of generated images, subject to applicable law and section 4’s restrictions on model training.
- [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) by the Qwen team, Alibaba Cloud. Retro Diffusion extracted the first 27 text layers and final norm. Yossi Elkrief repackaged that reader as Qwen3, converted it to GGUF, and quantized it to Q8_0 without retraining. The reader is licensed under [Apache 2.0](licenses/QWEN3-VL-APACHE-2.0.txt). The model repository includes the reader’s change notice.
