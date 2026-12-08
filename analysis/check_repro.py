"""Compare a rerun of grid.jsonl with each row's expected values.

    python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl [--tol 0.003]
Checks the validation loss (expected_val_loss) and the main score (expected_score, the field named in "score_key").
"""
import argparse, json, sys

ap = argparse.ArgumentParser(); ap.add_argument("grid"); ap.add_argument("rerun"); ap.add_argument("--tol", type=float, default=0.003)
a = ap.parse_args()
grid = [json.loads(l) for l in open(a.grid) if l.strip()]
got = {}
for l in open(a.rerun):
    try: r = json.loads(l); got[r["tag"]] = r
    except (ValueError, KeyError): pass
bad = 0
for g in grid:
    r = got.get(g["tag"])
    if r is None: print(f"MISSING {g['tag']}"); bad += 1; continue
    dv = r["val_loss"] - g["expected_val_loss"]; ds = r[g["score_key"]] - g["expected_score"]
    ok = abs(dv) <= a.tol and abs(ds) <= a.tol; bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {g['tag']:40s} val_loss {g['expected_val_loss']:.4f} -> {r['val_loss']:.4f}   {g['score_key']} {g['expected_score']:.4f} -> {r[g['score_key']]:.4f}   {r.get('wall_s', 0):.1f} s")
print(f"{len(grid) - bad}/{len(grid)} runs match within {a.tol}")
sys.exit(1 if bad else 0)
