"""World-model bed: learn a block-level dynamics model of a 2D task from logged data, then plan with it (MPC).

Tasks come from world.py (push, wind, reach, rooms). An action is 2 numbers held for SKIP steps (one block).
The model maps (state, action) to the next block's state; it predicts the change, normalised per dimension.
Planning searches plans of H blocks inside the model and runs the first --replan blocks in the true task.

    python3 testbed/wm.py --task push --width 128 --steps 1500
Every flag is one knob. One JSON line per run goes to --out (default runs/new.jsonl):
  success      share of report episodes whose disk (push/wind) or body ends within the task threshold of the goal
  val_loss     one-step validation error of the model (mean squared error in units of the change's std)
  roll_err     5-block open-loop rollout error on the same validation data (same units)
  val_expert, roll_expert  the same two errors on held-out noisy-expert trajectories only (states a good plan visits)
Errors are in units of the validation set's own change std and use the ensemble mean.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import world as W

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("--task", default="push")
    # data
    A("--traj", type=int, default=300); A("--T", type=int, default=24)
    A("--rand_frac", type=float, default=0.5, help="share of trajectories with smooth random actions; the rest is a noisy expert")
    A("--expert_noise", type=float, default=0.3); A("--skip", type=int, default=5)
    A("--data_seed", type=int, default=0)
    # model
    A("--width", type=int, default=128); A("--depth", type=int, default=2); A("--ens", type=int, default=1)
    A("--steps", type=int, default=1500); A("--lr", type=float, default=3e-3); A("--batch", type=int, default=256)
    A("--wd", type=float, default=0.0, help="decoupled weight decay, applied as p -= lr*wd*p after each Adam step")
    A("--in_noise", type=float, default=0.0, help="Gaussian noise added to normalised inputs while training")
    A("--dropout", type=float, default=0.0); A("--target", default="delta", choices=["delta", "abs"])
    A("--roll_k", type=int, default=1, help="training rollout length in blocks (1 = one-step loss)")
    # planner
    A("--planner", default="rs", choices=["rs", "cem", "mppi", "true_rs", "true_cem", "true_mppi"])
    A("--K", type=int, default=256); A("--iters", type=int, default=1); A("--elite", type=float, default=0.1)
    A("--H", type=int, default=5); A("--replan", type=int, default=1, help="run this many blocks of each plan before planning again"); A("--ep_blocks", type=int, default=14)
    A("--tau", type=float, default=0.0, help=">0: also replan an episode early when the observed state differs from the model's one-block prediction by more than tau (mean abs error in units of the data's per-block change std)")
    A("--keep_prev", type=int, default=0, help="1: when replanning, add the rest of the previous plan (padded with zero actions) as one candidate")
    A("--pen", type=float, default=0.0, help="ensemble disagreement penalty weight in the plan cost")
    A("--ens_use", default="mean", choices=["mean", "rand", "worst"])
    A("--diag", type=int, default=0, help="1: log the rank correlation of ensemble spread with the model's plan-cost error over the first 3 decisions")
    A("--mppi_temp", type=float, default=0.05); A("--smooth", type=float, default=0.0)
    A("--episodes", type=int, default=96); A("--ep_set", type=int, default=0, help="which set of report episodes (0, 1, ...)"); A("--offset", type=int, default=50)
    A("--seed", type=int, default=0); A("--tag", default=""); A("--out", default=os.path.join(HERE, "runs", "new.jsonl"))
    return ap.parse_args(argv)


def collect(a, n, seed):
    """n trajectories of T blocks: a share rand_frac with smooth random actions, the rest a noisy expert heading to random targets."""
    rng = np.random.default_rng([seed, 7, W.TASKS.index(a.task)])
    s = W.init(a.task, rng, n); t = W.target(a.task, s, rng)
    rand = np.arange(n) < int(round(a.rand_frac * n)); rng.shuffle(rand)
    R = rng.uniform(-1, 1, (n, 2)); X, U = [s], []
    for i in range(a.T):
        R = np.clip(0.7 * R + 0.6 * rng.uniform(-1, 1, (n, 2)), -1, 1)
        if i % 8 == 0 and i: t = W.target(a.task, s, rng)
        act = np.where(rand[:, None], R, W.expert(a.task, s, t) + rng.normal(0, a.expert_noise, (n, 2)))
        act = np.clip(act, -1, 1); s = W.block(a.task, s, act); X.append(s); U.append(act)
    return np.stack(X, 1).astype(np.float32), np.stack(U, 1).astype(np.float32)


class Ens(torch.nn.Module):
    """E independent MLPs evaluated together with batched matmuls. Input (E, N, d_in) -> (E, N, d_out)."""
    def __init__(s, E, din, dout, width, depth, dropout):
        super().__init__()
        dims = [din] + [width] * depth + [dout]; s.W = torch.nn.ParameterList(); s.b = torch.nn.ParameterList(); s.p = dropout
        for i, o in zip(dims[:-1], dims[1:]):
            w = torch.empty(E, i, o); [torch.nn.init.kaiming_uniform_(w[e].T, a=5 ** 0.5) for e in range(E)]
            s.W.append(torch.nn.Parameter(w)); s.b.append(torch.nn.Parameter(torch.zeros(E, 1, o)))
        with torch.no_grad(): s.W[-1].mul_(0.1)

    def forward(s, x):
        for j, (w, b) in enumerate(zip(s.W, s.b)):
            x = torch.baddbmm(b, x, w)
            if j < len(s.W) - 1:
                x = torch.nn.functional.silu(x)
                if s.p and s.training: x = torch.nn.functional.dropout(x, s.p)
        return x


class Model:
    def __init__(s, a, S, A, S2):
        s.a = a; sd = S.shape[1]
        s.mu, s.sd = S.mean(0), S.std(0) + 1e-6
        D = S2 - S if a.target == "delta" else S2
        s.dmu, s.dsd = D.mean(0), D.std(0) + 1e-6
        s.net = Ens(a.ens, sd + 2, sd, a.width, a.depth, a.dropout)

    def __call__(s, x, u, noise=0.0):
        """x (E, N, sd), u (E, N, 2) -> next state (E, N, sd)."""
        z = torch.cat([(x - s.mu) / s.sd, u], -1)
        if noise: z = z + noise * torch.randn_like(z)
        out = s.net(z) * s.dsd + s.dmu
        return x + out if s.a.target == "delta" else out


def train(a, X, U):
    """X (n, T+1, sd), U (n, T, 2). Returns the trained model and its history."""
    torch.manual_seed(a.seed)
    S, A_, S2 = X[:, :-1].reshape(-1, X.shape[2]), U.reshape(-1, 2), X[:, 1:].reshape(-1, X.shape[2])
    St, At, S2t = map(torch.from_numpy, (S, A_, S2))
    m = Model(a, St, At, S2t)
    opt = torch.optim.Adam(m.net.parameters(), lr=a.lr)
    g = torch.Generator().manual_seed(a.seed)
    Xt, Ut = torch.from_numpy(X), torch.from_numpy(U); n, T = U.shape[:2]; E = a.ens; k = a.roll_k
    for step in range(a.steps):
        lr = a.lr * 0.5 * (1 + np.cos(np.pi * step / a.steps))
        for pg in opt.param_groups: pg["lr"] = lr
        if k == 1:
            i = torch.randint(0, len(St), (E, a.batch), generator=g)
            pred = m(St[i], At[i], a.in_noise)
            loss = (((pred - S2t[i]) / m.dsd) ** 2).mean() if a.target == "delta" else (((pred - S2t[i]) / m.dsd) ** 2).mean()
        else:
            ti = torch.randint(0, T - k + 1, (E, a.batch), generator=g); ni = torch.randint(0, n, (E, a.batch), generator=g)
            x = Xt[ni, ti]; loss = 0
            for j in range(k):
                x = m(x, Ut[ni, ti + j], a.in_noise if j == 0 else 0.0)
                loss = loss + (((x - Xt[ni, ti + j + 1]) / m.dsd) ** 2).mean() / k
        opt.zero_grad(); loss.backward(); opt.step()
        if a.wd:
            with torch.no_grad():
                for p in m.net.W: p.mul_(1 - lr * a.wd)
    m.net.eval()
    return m


@torch.no_grad()
def val_errors(a, m, Xv, Uv):
    """Errors in units of the validation set's own per-dimension change std, so every run is scored on one scale."""
    Xt, Ut = torch.from_numpy(Xv), torch.from_numpy(Uv); E = a.ens
    dsd = (Xt[:, 1:] - Xt[:, :-1]).reshape(-1, Xv.shape[2]).std(0) + 1e-6
    x = Xt[:, :-1].reshape(1, -1, Xv.shape[2]).expand(E, -1, -1); u = Ut.reshape(1, -1, 2).expand(E, -1, -1)
    one = float((((m(x, u).mean(0) - Xt[:, 1:].reshape(-1, Xv.shape[2])) / dsd) ** 2).mean())
    x = Xt[:, 0][None].expand(E, -1, -1); r = 0
    for j in range(5): x = m(x, Ut[:, j][None].expand(E, -1, -1))
    r = float((((x.mean(0) - Xt[:, 5]) / dsd) ** 2).mean())
    return one, r


def plan_cost(a, traj, g):
    """traj (N, H+1, sd) predicted states; true task cost of the end state plus half the mean of the path."""
    N, H1, sd = traj.shape
    c = W.true_cost(a.task, traj.reshape(-1, sd), np.repeat(g, H1, 0)).reshape(N, H1)
    return c[:, -1] + 0.5 * c[:, 1:].mean(1)


@torch.no_grad()
def predict(a, m, s, P, rng):
    """s (N, sd) start states, P (N, H, 2) plans -> predicted states (N, H+1, sd) and ensemble spread (N,)."""
    if a.planner.startswith("true"):
        return W.rollout(a.task, s, P), np.zeros(len(s))
    E = a.ens; x = torch.from_numpy(s.astype(np.float32))[None].expand(E, -1, -1); out = [x]
    Pt = torch.from_numpy(P.astype(np.float32))
    for t in range(P.shape[1]):
        x = m(x, Pt[:, t][None].expand(E, -1, -1)); out.append(x)
    tr = torch.stack(out, 2)                                    # (E, N, H+1, sd)
    spread = tr[..., -1, :].std(0).div(m.dsd).mean(-1).numpy() if E > 1 else np.zeros(len(s))
    if a.ens_use == "mean" or E == 1: return tr.mean(0).numpy(), spread
    if a.ens_use == "rand":
        pick = torch.from_numpy(rng.integers(0, E, len(s))); return tr[pick, torch.arange(len(s))].numpy(), spread
    return tr.numpy(), spread   # worst: handled by caller


def choose(a, m, s, g, rng, prev=None):
    """One plan per episode (n, H, 2) for start states s and goals g; prev (n, H, 2) is added as candidate 0 if given."""
    n, K, H = len(s), a.K, a.H
    mu = np.zeros((n, H, 2)); sig = np.ones((n, H, 2))
    best = None
    for it in range(max(1, a.iters)):
        if a.planner in ("rs", "true_rs") or it == 0 and not a.planner.endswith("mppi"):
            P = rng.uniform(-1, 1, (n, K, H, 2))
            if prev is not None and it == 0: P[:, 0] = prev
        else:
            P = np.clip(mu[:, None] + sig[:, None] * rng.normal(size=(n, K, H, 2)), -1, 1)
        if a.smooth: P[:, :, 1:] = a.smooth * P[:, :, :-1] + (1 - a.smooth) * P[:, :, 1:]
        tr, spread = predict(a, m, np.repeat(s, K, 0), P.reshape(n * K, H, 2), rng)
        gg = np.repeat(g, K, 0)
        if tr.ndim == 4:   # worst case over members
            c = np.max(np.stack([plan_cost(a, tr[e], gg) for e in range(tr.shape[0])]), 0)
        else:
            c = plan_cost(a, tr, gg)
        craw = c.reshape(n, K); sp = spread.reshape(n, K)
        if a.diag and len(STATS["corr"]) < 3 and not a.planner.startswith("true"):
            ct = plan_cost(a, W.rollout(a.task, np.repeat(s, K, 0), P.reshape(n * K, H, 2)), gg).reshape(n, K)
            err = np.abs(ct - craw); rs = lambda x: x.argsort(1).argsort(1).astype(float)
            ra, rb = rs(sp), rs(err); ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
            STATS["corr"].append(float(((ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1)) + 1e-12).mean()))
        c = (c + a.pen * spread).reshape(n, K)
        if a.planner.endswith("mppi"):
            w = np.exp(-(c - c.min(1, keepdims=True)) / a.mppi_temp); w /= w.sum(1, keepdims=True)
            mu = (w[:, :, None, None] * P).sum(1); sig = np.maximum(np.sqrt((w[:, :, None, None] * (P - mu[:, None]) ** 2).sum(1)), 0.05)
            best = mu
        else:
            ne = max(2, int(a.elite * K)); idx = np.argsort(c, 1)[:, :ne]
            el = np.take_along_axis(P, idx[:, :, None, None], 1)
            mu, sig = el.mean(1), np.maximum(el.std(1), 0.05)
            best = np.take_along_axis(P, idx[:, :1, None, None], 1)[:, 0]
            if it == max(1, a.iters) - 1 and not a.planner.startswith("true"):
                i0 = idx[:, 0]; ar = np.arange(n)
                STATS["spread"].append(float(sp[ar, i0].mean()))
                STATS["pred"].append(float(craw[ar, i0].mean()))
                STATS["true"].append(float(plan_cost(a, W.rollout(a.task, s, best), g).mean()))
    return best


STATS = {"spread": [], "pred": [], "true": [], "corr": [], "plans": 0.0, "early": 0.0}
DSD = 1.0


def mpc(a, m):
    """Run the report episodes in parallel; each episode replans when its plan has run `replan` blocks (or H),
    or, with --tau, when the last block landed far from the model's prediction. Returns success, distance, plans per episode."""
    E = W.episodes(a.task, a.episodes, a.ep_set, "report")[a.offset]
    s, g = E[0].copy(), E[1]; rng = np.random.default_rng([a.seed, 99])
    n = len(s); P = np.zeros((n, a.H, 2)); j = np.full(n, 10 ** 6); pred = None; plans = 0; early = 0
    for b in range(a.ep_blocks):
        need = j >= min(a.replan, a.H)
        if a.tau > 0 and pred is not None:
            far = (np.abs(s - pred) / DSD).mean(1) > a.tau
            early += int((far & ~need).sum()); need = need | far
        if need.any():
            idx = np.where(need)[0]; prev = None
            if a.keep_prev and b > 0:
                prev = np.zeros((len(idx), a.H, 2))
                for r, e in enumerate(idx):
                    rest = P[e, j[e]:]; prev[r, :len(rest)] = rest
            P[idx] = choose(a, m, s[idx], g[idx], rng, prev); j[idx] = 0; plans += len(idx)
        u = P[np.arange(n), j]
        if a.tau > 0:
            pred = W.block(a.task, s, u) if a.planner.startswith("true") else predict(a, m, s, u[:, None], rng)[0][:, 1]
        s = W.block(a.task, s, u); j += 1
    d = W.dist(a.task, s, g)
    STATS["plans"] = plans / n; STATS["early"] = early / n
    return float((d < W.THR[a.task]).mean()), float(d.mean())


def main(argv=None):
    a = get_args(argv)
    if os.getpriority(os.PRIO_PROCESS, 0) < 10: os.nice(10)
    torch.set_num_threads(1); t0 = time.time()
    W.SKIP = a.skip
    X, U = collect(a, a.traj, a.data_seed)
    global DSD; DSD = np.asarray((X[:, 1:] - X[:, :-1]).reshape(-1, X.shape[2]).std(0)) + 1e-6
    va = argparse.Namespace(**vars(a)); va.rand_frac = 0.5
    Xv, Uv = collect(va, 200, 1000 + a.data_seed)
    va.rand_frac = 0.0; Xe, Ue = collect(va, 200, 2000 + a.data_seed)
    m = None
    if not a.planner.startswith("true"):
        m = train(a, X, U); one, roll = val_errors(a, m, Xv, Uv); one_e, roll_e = val_errors(a, m, Xe, Ue)
    else:
        one = roll = one_e = roll_e = 0.0
    succ, dist = mpc(a, m)
    row = dict(tag=a.tag, args={k: v for k, v in vars(a).items() if k not in ("out", "tag")}, success=round(succ, 4), final_dist=round(dist, 4), plans=round(STATS['plans'], 3), early=round(STATS['early'], 3),
               val_loss=round(one, 5), roll_err=round(roll, 5), val_expert=round(one_e, 5), roll_expert=round(roll_e, 5),
               chosen_spread=round(float(np.mean(STATS["spread"])), 5) if STATS["spread"] else 0.0,
               pred_cost=round(float(np.mean(STATS["pred"])), 5) if STATS["pred"] else 0.0,
               spread_err_corr=round(float(np.mean(STATS["corr"])), 4) if STATS["corr"] else None,
               true_cost=round(float(np.mean(STATS["true"])), 5) if STATS["true"] else 0.0, wall_s=round(time.time() - t0, 2))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f: f.write(json.dumps(row) + "\n")
    print(f"{a.tag} success {succ:.3f} dist {dist:.3f} val {one:.4f} roll {roll:.4f} vexp {one_e:.4f} rexp {roll_e:.4f} {row['wall_s']}s")
    return row


if __name__ == "__main__":
    main()
