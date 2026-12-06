"""Reference features: RD Flow 64's own PyTorch prompt reader (bf16, CPU), exactly as pixelgen runs it."""
import json, os, sys, time
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, sys.argv[1])
import numpy as np, torch
from rdflow.text import TextEncoder

threads = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if threads:
    torch.set_num_threads(threads)
os.makedirs("feats/ref", exist_ok=True)
t0 = time.perf_counter()
enc = TextEncoder("cpu", cache_dir="models")
print(f"load {time.perf_counter() - t0:.1f}s threads={torch.get_num_threads()}", flush=True)
times = {}
for p in json.load(open("prompts.json")):
    t = time.perf_counter()
    f, m = enc([p["prompt"]])
    times[p["id"]] = (time.perf_counter() - t, int(m.sum()))
    np.save(f"feats/ref/{p['id']}.npy", f[0].float().numpy())
    print(p["id"], f"{times[p['id']][0]:.2f}s", times[p["id"]][1], "tokens", flush=True)
json.dump(times, open(f"out/ref_times_t{torch.get_num_threads()}.json", "w"), indent=1)
