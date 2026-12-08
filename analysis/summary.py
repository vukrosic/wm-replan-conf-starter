"""All numbers in the paper, from runs/new.jsonl. Writes runs/summary.json.

    python3 analysis/summary.py
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {}
for l in open(os.path.join(ROOT, "runs", "new.jsonl")):
    d = json.loads(l)
    if d["wall_s"] <= 10: D[d["tag"]] = d
TASKS = ("push", "wind"); LEARNED = ("t30", "t100", "t300"); MODELS = LEARNED + ("true",)
R = (1, 2, 3, 5); K = (64, 128, 256, 512, 1024)
r3 = lambda x: round(float(x), 3)


def s(t, m, arm, k="success", both=True):
    """Success of one arm; mean over both test-episode sets when the second exists."""
    v = [D[f"{t}-{m}-{arm}"][k]]
    if both and f"{t}-{m}-{arm}-e1" in D: v.append(D[f"{t}-{m}-{arm}-e1"][k])
    return float(np.mean(v))


def has(t, m, arm): return f"{t}-{m}-{arm}" in D
SL = [(t, m) for t in TASKS for m in LEARNED]
out = {"runs": len(D), "wall_min": min(d["wall_s"] for d in D.values()), "wall_max": max(d["wall_s"] for d in D.values()),
       "second_set_arms": sorted({t.split("-", 2)[2][:-3] for t in D if t.endswith("-e1")})}
# 1. grid on the first episode set: mean over the 6 learned settings and over the 2 true-model settings
grid = {}
for grp, ss in (("learned", SL), ("true", [(t, "true") for t in TASKS])):
    grid[grp] = {f"r{r}": {k: r3(np.mean([s(t, m, f"r{r}-k{k}", both=False) for t, m in ss])) for k in K if all(has(t, m, f"r{r}-k{k}") for t, m in ss)} for r in R}
out["grid_set0"] = grid
# 2. replan every block vs every 5 blocks at the same K, both sets, per model
gap = {}
for m in MODELS:
    gap[m] = {t: {k: r3(s(t, m, f"r1-k{k}") - s(t, m, f"r5-k{k}")) for k in (256, 1024)} for t in TASKS}
out["r1_minus_r5"] = gap
out["r1_minus_r5_mean"] = {m: r3(np.mean([v for t in TASKS for v in gap[m][t].values()])) for m in MODELS}
# 3. equal planner budget (plans x K per episode, 14 blocks)
eq = {}
for t, m in [(t, m) for t in TASKS for m in MODELS]:
    eq[f"{t}-{m}"] = {"r1 K256 (3584)": r3(s(t, m, "r1-k256")), "r5 K1024 (3072)": r3(s(t, m, "r5-k1024")),
                      "r1 K512 (7168)": r3(s(t, m, "r1-k512")), "r2 K1024 (7168)": r3(s(t, m, "r2-k1024"))}
out["equal_budget"] = eq
out["equal_budget_learned_mean"] = {c: r3(np.mean([eq[f"{t}-{m}"][c] for t, m in SL])) for c in eq["push-t30"]}
out["equal_budget_true_mean"] = {c: r3(np.mean([eq[f"{t}-true"][c] for t in TASKS])) for c in eq["push-t30"]}
# 4. error-triggered replanning (replan 5, plus early replan when the one-block prediction misses by tau)
tau = {}
for a in ("tau0.1", "tau0.2", "tau0.4"):
    for k in (256, 1024):
        if not all(has(t, m, f"{a}-k{k}") for t, m in SL): continue
        d = [s(t, m, f"{a}-k{k}") - s(t, m, f"r1-k{k}") for t, m in SL]
        tau[f"{a}-k{k}"] = {"mean_minus_r1": r3(np.mean(d)), "min": r3(min(d)), "max": r3(max(d)),
                            "plans_mean": r3(np.mean([s(t, m, f"{a}-k{k}", "plans") for t, m in SL])),
                            "plans_range": [r3(min(s(t, m, f"{a}-k{k}", "plans") for t, m in SL)), r3(max(s(t, m, f"{a}-k{k}", "plans") for t, m in SL))],
                            "minus_r5": r3(np.mean([s(t, m, f"{a}-k{k}") - s(t, m, f"r5-k{k}") for t, m in SL])),
                            "minus_r2": r3(np.mean([s(t, m, f"{a}-k{k}") - s(t, m, f"r2-k{k}") for t, m in SL]))}
out["tau_vs_r1_learned"] = tau
out["tau_plans_per_model"] = {f"{t}-{m}": r3(s(t, m, "tau0.1-k1024", "plans")) for t, m in SL}
out["tau_true_fires"] = {f"{t}-{a}": D[f"{t}-true-{a}-k1024"]["early"] for t in TASKS for a in ("tau0.1", "tau0.2", "tau0.4") if has(t, "true", f"{a}-k1024")}
# 5. warm start with the rest of the previous plan
kp = [s(t, m, "kp-k256") - s(t, m, "r1-k256") for t, m in SL]
out["keep_prev_minus_r1_k256"] = {"mean": r3(np.mean(kp)), "min": r3(min(kp)), "max": r3(max(kp)), "per": {f"{t}-{m}": r3(v) for (t, m), v in zip(SL, kp)}}
kp64 = [s(t, m, "kp-k64") - s(t, m, "r1-k64") for t, m in SL]
out["keep_prev_minus_r1_k64"] = {"mean": r3(np.mean(kp64)), "min": r3(min(kp64)), "max": r3(max(kp64))}
# 6. the true model on wind: is replanning every block best?
out["wind_true"] = {f"r{r}": {k: r3(s("wind", "true", f"r{r}-k{k}")) for k in K} for r in R}
# 7. model error per training size (one-block validation loss, rollout error)
out["model_error"] = {f"{t}-{m}": {"val_loss": D[f"{t}-{m}-r1-k256"]["val_loss"], "roll_err": D[f"{t}-{m}-r1-k256"]["roll_err"]} for t, m in SL}
# 8. Table 1: five baselines, mean over the 6 learned settings and the 2 true settings, K 256 and 1024, both sets
rows = [("1. every block", "r1"), ("2. every 2 blocks", "r2"), ("3. every 5 blocks", "r5"), ("4. error trigger 0.1", "tau0.1"), ("4b. error trigger 0.2", "tau0.2"), ("5. warm start", "kp")]
tab = {}
for n, a in rows:
    tab[n] = {}
    for k in (256, 1024):
        if all(has(t, m, f"{a}-k{k}") for t, m in SL):
            tab[n][f"learned K{k}"] = r3(np.mean([s(t, m, f"{a}-k{k}") for t, m in SL]))
            tab[n][f"plans K{k}"] = r3(np.mean([s(t, m, f"{a}-k{k}", "plans") for t, m in SL]))
        if all(has(t, "true", f"{a}-k{k}") for t in TASKS):
            tab[n][f"true K{k}"] = r3(np.mean([s(t, "true", f"{a}-k{k}") for t in TASKS]))
    tab[n]["per_setting_K1024" if a != "kp" else "per_setting_K256"] = {f"{t}-{m}": r3(s(t, m, f"{a}-k{1024 if a != 'kp' else 256}")) for t, m in SL + [(t, "true") for t in TASKS] if has(t, m, f"{a}-k{1024 if a != 'kp' else 256}")}
out["table1"] = tab
# 9. error trigger against the fixed-interval curve at the same plan count (first set, K 1024, linear interpolation)
fr = {}
for a in ("tau0.1", "tau0.2", "tau0.4"):
    d = []
    for t, m in SL:
        xs = [s(t, m, f"r{r}-k1024", "plans", both=False) for r in R][::-1]; ys = [s(t, m, f"r{r}-k1024", both=False) for r in R][::-1]
        d.append(s(t, m, f"{a}-k1024", both=False) - float(np.interp(s(t, m, f"{a}-k1024", "plans", both=False), xs, ys)))
    fr[a] = {"mean": r3(np.mean(d)), "above": sum(v > 0 for v in d), "of": len(d), "per": [r3(v) for v in d]}
out["trigger_above_fixed_curve"] = fr
json.dump(out, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1)
if __name__ == "__main__": print(json.dumps(out, indent=1))
