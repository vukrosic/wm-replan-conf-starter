"""Write grid.jsonl from chosen rows of runs/new.jsonl: the reproduce protocol.

    python3 analysis/make_grid.py runs/new.jsonl grid.jsonl <score_key> <script> tag1 tag2 ...
"""
import json, sys

src, dst, key, script, tags = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
rows = {}
for l in open(src):
    try: r = json.loads(l); rows[r["tag"]] = r
    except (ValueError, KeyError): pass
with open(dst, "w") as f:
    for t in tags:
        r = rows[t]
        f.write(json.dumps({"tag": t, "script": script, "args": r["args"], "score_key": key, "expected_score": r[key],
                            "expected_val_loss": r["val_loss"], "wall_s": r["wall_s"]}) + "\n")
print(f"wrote {len(tags)} rows to {dst}")
