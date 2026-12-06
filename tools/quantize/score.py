"""Compare each prompt reader against the reference: features, then images drawn from them."""
import json, sys
import numpy as np
from PIL import Image

VARS = ["bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
prompts = json.load(open("prompts.json"))

def oklab(rgb):
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return np.cbrt(c @ M1.T) @ M2.T

def img_cmp(a, b):
    a, b = np.asarray(Image.open(a)), np.asarray(Image.open(b))
    oa, ob = a[..., 3] > 0, b[..., 3] > 0
    same = (a == b).all(-1) | (~oa & ~ob)
    both = oa & ob
    iou = (oa & ob).sum() / max(1, (oa | ob).sum())
    de = np.linalg.norm(oklab(a[both][:, :3]) - oklab(b[both][:, :3]), axis=1).mean() if both.any() else 0.0
    return dict(identical=bool(same.all()), pix=float(same.mean()), iou=float(iou), de=float(de))

res = {"features": {}, "images": {}}
for v in VARS:
    rows = []
    for p in prompts:
        r, q = np.load(f"feats/ref/{p['id']}.npy"), np.load(f"feats/{v}/{p['id']}.npy")
        assert r.shape == q.shape, (v, p["id"], r.shape, q.shape)
        cos = (r * q).sum(-1) / (np.linalg.norm(r, axis=-1) * np.linalg.norm(q, axis=-1))
        rows.append(dict(id=p["id"], kind=p["kind"], cos_mean=float(cos.mean()), cos_min=float(cos.min()),
                         rel_l2=float(np.linalg.norm(q - r) / np.linalg.norm(r))))
    res["features"][v] = rows
for v in VARS + ["seed_baseline"]:
    rows = []
    for p in prompts:
        for s in range(2):
            ref = f"img/ref/{p['id']}_s{s}.png"
            other = f"img/ref/{p['id']}_s{1 - s}.png" if v == "seed_baseline" else f"img/{v}/{p['id']}_s{s}.png"
            rows.append(dict(id=p["id"], kind=p["kind"], seed=s, **img_cmp(ref, other)))
    res["images"][v] = rows
json.dump(res, open("out/scores.json", "w"), indent=1)

def agg(rows, key, kind=None):
    xs = [r[key] for r in rows if kind is None or r["kind"] == kind]
    return np.mean(xs)
print(f"{'variant':14s} {'cos(long)':>10s} {'cos(short)':>10s} {'minTokCos':>9s} {'relL2':>7s} | {'identical':>9s} {'pix%':>6s} {'mask IoU':>8s} {'dE':>6s}")
for v in VARS + ["seed_baseline"]:
    im = res["images"][v]
    if v in res["features"]:
        f = res["features"][v]
        fs = f"{agg(f,'cos_mean','long'):10.5f} {agg(f,'cos_mean','short'):10.5f} {min(r['cos_min'] for r in f):9.4f} {agg(f,'rel_l2'):7.4f}"
    else:
        fs = f"{'':10s} {'':10s} {'':9s} {'':7s}"
    ident = sum(r["identical"] for r in im)
    print(f"{v:14s} {fs} | {ident:4d}/{len(im):<4d} {100*agg(im,'pix'):6.1f} {agg(im,'iou'):8.3f} {agg(im,'de'):6.3f}")
for kind in ["long", "short"]:
    print(kind, "pix%:", "  ".join(f"{v}={100*agg(res['images'][v],'pix',kind):.1f}" for v in VARS + ["seed_baseline"]))
