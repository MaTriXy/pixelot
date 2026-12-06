# Reproduce the prompt-reader comparison

The benchmark compares the original RD Flow 64 PyTorch reader with llama.cpp bfloat16, Q8_0, Q6_K, Q5_K_M, and Q4_K_M. It holds the drawing weights, prompts, seeds, and sampler settings fixed. See the [report](../../docs/quantization-report.md) for measurements and outputs.

Run the commands below from `tools/quantize`. You’ll need Git, uv, about 25 GB of free disk space, and the llama.cpp tools `llama-quantize`, `llama-embedding`, and `llama-bench` on your PATH. For the reported timings, the CLI was Homebrew llama.cpp 1.1.1 (commit `1579b0254`). The tested app uses llama-cpp-python 0.3.38.

## Fetch the reference

```sh
mkdir -p work
cd work
uv venv --python 3.11 env
uv pip install --python env/bin/python torch "transformers>=4.57,<5" safetensors huggingface_hub numpy pillow gguf sentencepiece protobuf

git clone https://github.com/ggml-org/llama.cpp llamacpp
git -C llamacpp checkout abc7f6f2dc17821bcd755f9ce19daf3ebb56c7e1
git clone https://github.com/Retro-Diffusion/rd-flow-64 engine
git -C engine checkout 5ba5abdb5f07f8fe0c5a292c25b36a18a984d85b

mkdir -p models gguf feats img out
./env/bin/python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "Retro-Diffusion/rd-flow-64",
    revision="417cbc4a2719ea016ec2d56c75ee5092dec3985e",
    cache_dir="models",
    allow_patterns=["config.json", "rd-flow-64.safetensors", "text_encoder/*"],
)
PY
snapshot=models/models--Retro-Diffusion--rd-flow-64/snapshots/417cbc4a2719ea016ec2d56c75ee5092dec3985e
```

## Convert and quantize

```sh
./env/bin/python ../make_hf_qwen3.py "$snapshot/text_encoder" hf-qwen3-27
./env/bin/python llamacpp/convert_hf_to_gguf.py hf-qwen3-27 --outtype bf16 --outfile gguf/reader-bf16.gguf

for variant in Q8_0 Q6_K Q5_K_M Q4_K_M; do
  llama-quantize gguf/reader-bf16.gguf "gguf/reader-$variant.gguf" "$variant"
done
```

The [published GGUF](https://huggingface.co/matrixy/pixelot) adds the model name and quantizer credit through the converter’s `--metadata` option. The Q8_0 tensor data is identical to the benchmark file. SHA-256 over the concatenated tensor data in GGUF file order is `549352159133e5a041c0e68aa3abc6d9a3856b14826d0eecbe3de0da17585548`.

## Evaluate

```sh
./env/bin/python ../make_prompts.py engine
./env/bin/python ../ref_features.py engine 6
for variant in bf16 Q8_0 Q6_K Q5_K_M Q4_K_M; do
  ./env/bin/python ../gguf_features.py "$variant" 6
done

# Use cpu or cuda in place of mps on other machines.
./env/bin/python ../gen_images.py engine ref,ref_rerun,bf16,Q8_0,Q6_K,Q5_K_M,Q4_K_M mps
./env/bin/python ../score.py
./env/bin/python ../clip_score.py
./env/bin/python ../grids.py

for variant in bf16 Q8_0 Q6_K Q5_K_M Q4_K_M; do
  llama-bench -m "gguf/reader-$variant.gguf" -p 230 -n 0 -t 6 -ngl 0 -dev none
done
```

The first scoring run downloads OpenAI CLIP ViT-L/14. The score files and comparison grids are saved under `out/`. The synthetic `llama-bench` command is a supplementary throughput check. The report’s caption timings come from `ref_features.py` and `gguf_features.py` on the prompt set.
