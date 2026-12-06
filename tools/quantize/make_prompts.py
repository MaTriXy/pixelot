import json, sys
eng = sys.argv[1]
out = []
for e in json.load(open(f"{eng}/examples/examples.json")):
    out.append({"id": "ex_" + e["file"].rsplit(".", 1)[0], "prompt": e["caption"], "transparent": e["transparent"],
                "short": e["request"], "kind": "long"})
for cat, caps in json.load(open(f"{eng}/rdflow/caption_examples.json")).items():
    for i, c in enumerate(caps):
        out.append({"id": f"cap_{cat}_{i}", "prompt": c, "transparent": cat == "transparent",
                    "short": c.split(". ")[0], "kind": "long"})
shorts = ["a frog", "a red health potion", "a knight with a sword and shield", "a treasure chest full of gold coins",
          "a blue slime monster", "a wizard casting a fireball", "an old oak tree", "a pixel heart", "a skeleton warrior",
          "a cute orange cat sleeping", "a spaceship flying to the right", "a glowing purple crystal",
          "a mushroom house with a red roof", "a pirate with an eyepatch", "a golden key"]
for i, s in enumerate(shorts):
    out.append({"id": f"short_{i:02d}", "prompt": s, "transparent": True, "short": s, "kind": "short"})
json.dump(out, open("prompts.json", "w"), indent=1)
print(len(out), sum(p["kind"] == "long" for p in out), "long")
