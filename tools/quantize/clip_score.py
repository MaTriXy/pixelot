"""Semantic checks with CLIP: prompt adherence (image vs short description) and similarity to the reference image."""
import json, sys
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

VARS = ["ref", "bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
name = "openai/clip-vit-large-patch14"
model, proc = CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name)
prompts = json.load(open("prompts.json"))

def load(path):
    im = Image.open(path).convert("RGBA").resize((224, 224), Image.NEAREST)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert("RGB")

@torch.no_grad()
def img_emb(paths):
    e = model.get_image_features(**proc(images=[load(p) for p in paths], return_tensors="pt"))
    return torch.nn.functional.normalize(e, dim=-1)

@torch.no_grad()
def txt_emb(texts):
    e = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True, truncation=True))
    return torch.nn.functional.normalize(e, dim=-1)

T = txt_emb(["pixel art of " + p["short"] for p in prompts])
emb = {v: torch.stack([img_emb([f"img/{v}/{p['id']}_s0.png", f"img/{v}/{p['id']}_s1.png"]) for p in prompts]) for v in VARS}
res = {}
for v in VARS:
    adh = (emb[v] * T[:, None]).sum(-1)              # [prompts, seeds]
    to_ref = (emb[v] * emb["ref"]).sum(-1)
    res[v] = dict(adherence=float(adh.mean()), adherence_long=float(adh[[p["kind"] == "long" for p in prompts]].mean()),
                  adherence_short=float(adh[[p["kind"] == "short" for p in prompts]].mean()), sim_to_ref=float(to_ref.mean()))
# different-seed baseline: ref seed 0 vs ref seed 1
res["seed_baseline"] = dict(sim_to_ref=float((emb["ref"][:, 0] * emb["ref"][:, 1]).sum(-1).mean()))
# shuffled baseline: adherence of each prompt's ref images against a different prompt's description
res["wrong_prompt_baseline"] = dict(adherence=float((emb["ref"] * T.roll(1, 0)[:, None]).sum(-1).mean()))
json.dump(res, open("out/clip.json", "w"), indent=1)
for k, r in res.items():
    print(f"{k:22s}", "  ".join(f"{a}={b:.4f}" for a, b in r.items()))
