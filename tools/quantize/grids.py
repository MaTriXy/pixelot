import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLS = [("ref", "Original"), ("Q8_0", "Q8"), ("Q6_K", "Q6"), ("Q5_K_M", "Q5"), ("Q4_K_M", "Q4")]
S, G, LBL = 128, 6, 22
font = ImageFont.load_default(size=15)
small = ImageFont.load_default(size=13)
prompts = json.load(open("prompts.json"))
scores = json.load(open("out/scores.json"))["images"]

def tile(path):
    im = Image.open(path).convert("RGBA").resize((S, S), Image.NEAREST)
    yy, xx = np.mgrid[0:S, 0:S]
    chk = np.where(((yy // 8 + xx // 8) % 2)[..., None] == 0, 236, 214).astype(np.uint8).repeat(3, -1)
    bg = Image.fromarray(np.dstack([chk, np.full((S, S), 255, np.uint8)]), "RGBA")
    return Image.alpha_composite(bg, im)

def page(items, path, per_row=2, title=""):
    bw = len(COLS) * (S + G) + 24
    bh = S + LBL + 20
    rows = (len(items) + per_row - 1) // per_row
    W, H = per_row * bw + 20, rows * bh + 60
    out = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(out)
    d.text((14, 12), title, fill=(20, 20, 20), font=font)
    d.text((14, 32), "Columns: " + " | ".join(c[1] for c in COLS) + "   (same seed, same drawing model; only the prompt reader differs)",
           fill=(90, 90, 90), font=small)
    for k, (p, seed) in enumerate(items):
        x0, y0 = 14 + (k % per_row) * bw, 60 + (k // per_row) * bh
        label = p["short"] if len(p["short"]) < 70 else p["short"][:67] + "..."
        d.text((x0, y0), f"{label}  (seed {seed})", fill=(30, 30, 30), font=small)
        for j, (v, _) in enumerate(COLS):
            out.paste(tile(f"img/{v}/{p['id']}_s{seed}.png"), (x0 + j * (S + G), y0 + LBL))
    out.save(path)
    print(path, out.size)

items = [(p, 0) for p in prompts]
for i in range(0, len(items), 14):
    page(items[i:i + 14], f"out/grid_{i // 14 + 1}.png", title=f"Prompt reader quantization: prompts {i + 1}-{min(i + 14, len(items))} of {len(items)}")
q4 = {(r["id"], r["seed"]): r for r in scores["Q4_K_M"]}
worst = sorted(q4.values(), key=lambda r: r["iou"] - r["de"])[:10]
byid = {p["id"]: p for p in prompts}
page([(byid[r["id"]], r["seed"]) for r in worst], "out/grid_worst_q4.png",
     title="The 10 images where Q4 changed the most (lowest mask overlap / largest colour shift)")
