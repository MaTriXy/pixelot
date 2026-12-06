"""Draw every prompt with each prompt reader's features: same drawing model, same seeds, same settings as pixelgen."""
import json, os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, sys.argv[1])
import numpy as np, torch
from PIL import Image
from safetensors.torch import load_file
from rdflow.flow import sample
from rdflow.model import PixelFlowModel
from rdflow.palette import decode
from rdflow.pipeline import _config

variants = sys.argv[2].split(",")
dev = sys.argv[3] if len(sys.argv) > 3 else "mps"
snap = next(iter(os.scandir("models/models--Retro-Diffusion--rd-flow-64/snapshots"))).path
model = PixelFlowModel(_config(f"{snap}/config.json"))
model.load_state_dict({k: v.float() for k, v in load_file(f"{snap}/rd-flow-64.safetensors").items()})
model = model.to(dev, torch.float32).eval().requires_grad_(False)
SEEDS = 2
prompts = json.load(open("prompts.json"))
for v in variants:
    src = "ref" if v == "ref_rerun" else v
    os.makedirs(f"img/{v}", exist_ok=True)
    t0 = time.perf_counter()
    for i, p in enumerate(prompts):
        feats = torch.from_numpy(np.load(f"feats/{src}/{p['id']}.npy"))[None]
        mask = torch.ones(1, feats.shape[1], dtype=torch.bool)
        seeds = [1000 + 17 * i + s for s in range(SEEDS)]
        noise = torch.stack([torch.randn((64, 64, 4), generator=torch.Generator().manual_seed(s)) for s in seeds]).to(dev)
        bg = torch.full((SEEDS,), 2 if p["transparent"] else 1, dtype=torch.long, device=dev)
        with torch.no_grad():
            out = sample(model, feats.to(dev).expand(SEEDS, -1, -1), mask.to(dev).expand(SEEDS, -1), noise, bg)
        pal, tok = out["pal"].cpu().numpy().astype(np.uint8), out["tokens"].cpu().numpy()
        for j in range(SEEDS):
            Image.fromarray(decode(pal[j], tok[j]), "RGBA").save(f"img/{v}/{p['id']}_s{j}.png")
    print(v, f"{time.perf_counter() - t0:.1f}s for {len(prompts) * SEEDS} images", flush=True)
