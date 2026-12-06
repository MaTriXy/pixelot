"""Repackage RD Flow 64's 27-layer Qwen3-VL text encoder as a plain Qwen3ForCausalLM HF checkpoint for llama.cpp."""
import json, shutil, sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
tc = json.load(open(src / "config.json"))["text_config"]
cfg = {
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
    "hidden_size": tc["hidden_size"], "intermediate_size": tc["intermediate_size"],
    "num_hidden_layers": 27, "num_attention_heads": tc["num_attention_heads"],
    "num_key_value_heads": tc["num_key_value_heads"], "head_dim": tc["head_dim"],
    "hidden_act": "silu", "rms_norm_eps": tc["rms_norm_eps"], "rope_theta": tc["rope_theta"],
    "rope_scaling": None, "max_position_embeddings": 40960, "vocab_size": tc["vocab_size"],
    "tie_word_embeddings": True, "attention_bias": False, "torch_dtype": "bfloat16",
    "bos_token_id": tc["bos_token_id"], "eos_token_id": tc["eos_token_id"], "use_cache": False,
    "use_sliding_window": False, "sliding_window": None, "max_window_layers": 27,
}
json.dump(cfg, open(dst / "config.json", "w"), indent=1)
out = {}
with safe_open(str(src / "model.safetensors"), "pt") as f:
    for k in f.keys():
        out["model." + k] = f.get_tensor(k)
save_file(out, str(dst / "model.safetensors"), metadata={"format": "pt"})
for name in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"]:
    if (src / name).exists():
        shutil.copy(src / name, dst / name)
print("wrote", dst)
