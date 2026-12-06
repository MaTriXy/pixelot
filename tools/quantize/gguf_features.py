"""Features from llama.cpp GGUF prompt readers (CPU only), post-processed exactly like rdflow.text.TextEncoder."""
import json, os, re, subprocess, sys, time
import numpy as np, torch

variant, threads = sys.argv[1], sys.argv[2]
os.makedirs(f"feats/{variant}", exist_ok=True)
times = {}
for p in json.load(open("prompts.json")):
    t = time.perf_counter()
    r = subprocess.run(["llama-embedding", "-m", f"gguf/reader-{variant}.gguf", "-p", p["prompt"], "--pooling", "none",
                        "--embd-normalize", "-1", "--embd-output-format", "raw", "-dev", "none", "-t", threads,
                        "-c", "1024", "-b", "1024", "-ub", "1024"], capture_output=True, text=True, check=True)
    wall = time.perf_counter() - t
    rows = [list(map(float, l.split())) for l in r.stdout.splitlines() if l.strip()]
    h = torch.tensor(rows, dtype=torch.float32)
    f = torch.nn.functional.rms_norm(h, (h.shape[-1],)).to(torch.bfloat16).float()
    np.save(f"feats/{variant}/{p['id']}.npy", f.numpy())
    m = re.search(r"prompt eval time =\s*([\d.]+) ms", r.stderr)
    times[p["id"]] = (wall, float(m.group(1)) / 1000 if m else None, len(rows))
    print(variant, p["id"], f"wall {wall:.2f}s eval {times[p['id']][1]}s", len(rows), "tokens", flush=True)
json.dump(times, open(f"out/{variant}_times_t{threads}.json", "w"), indent=1)
