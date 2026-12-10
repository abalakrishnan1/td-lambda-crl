#!/usr/bin/env python3
"""TD lambda contrastive RL on a small grid maze"""
import argparse, csv, glob, json, math, os, time
from collections import deque
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAZE = [
    "###########",
    "#   #     #",
    "# # # ### #",
    "# #   #   #",
    "# ##### # #",
    "#     # # #",
    "##### # # #",
    "#   #   # #",
    "# # ##### #",
    "# #       #",
    "###########",
]
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Maze:
    def __init__(self, layout=MAZE):
        grid = [list(r) for r in layout]
        self.cells = [(r, c) for r, row in enumerate(grid) for c, ch in enumerate(row) if ch != "#"]
        idx = {rc: i for i, rc in enumerate(self.cells)}
        self.N = len(self.cells)
        self.next = np.array([[idx.get((r + dr, c + dc), i) for dr, dc in MOVES]
                              for i, (r, c) in enumerate(self.cells)], dtype=np.int64)
        self.dist = np.full((self.N, self.N), -1, dtype=np.int64)
        for s in range(self.N):  # all pairs BFS
            d = self.dist[s]; d[s] = 0; q = deque([s])
            while q:
                u = q.popleft()
                for v in self.next[u]:
                    if d[v] < 0:
                        d[v] = d[u] + 1; q.append(v)
        assert (self.dist >= 0).all(), "maze is not connected"
        xy = np.array(self.cells, dtype=np.float32)
        self.obs = (xy - xy.mean(0)) / xy.std(0)  # normalized row and col

    def greedy(self, s, g, rng):
        d = self.dist[self.next[s], g]
        return int(rng.choice(np.flatnonzero(d == d.min())))


DATA = {  # trajectory length and count plus target distance range
    "stitch": (8, 2500, (3, 6)),      # short hops so far goals need stitching
    "navigate": (80, 250, (1, 999)),  # long trajectories as a control
}


def collect(maze, name, seed, noise=0.2):
    L, n_traj, (dlo, dhi) = DATA[name]
    rng = np.random.default_rng(1000 + seed)
    S = np.zeros((n_traj, L + 1), np.int64); A = np.zeros((n_traj, L + 1), np.int64)

    def target(s):
        ok = np.flatnonzero((maze.dist[s] >= dlo) & (maze.dist[s] <= dhi))
        return int(rng.choice(ok))

    for i in range(n_traj):
        s = int(rng.integers(maze.N)); g = target(s)
        for t in range(L + 1):  # extra final action for bootstrapping
            if s == g:
                g = target(s)
            a = int(rng.integers(4)) if rng.random() < noise else maze.greedy(s, g, rng)
            S[i, t], A[i, t] = s, a
            s = int(maze.next[s, a])
    return S, A


class Sampler:
    def __init__(self, S, A, gamma, lam, rng):
        self.S, self.A, self.gamma, self.lam, self.rng = S, A, gamma, lam, rng
        self.nT, self.L = S.shape[0], S.shape[1] - 1

    def sample(self, B):
        r = self.rng
        i = r.integers(self.nT, size=B)
        t = r.integers(self.L, size=B)
        R = self.L - t  # future states left
        k = r.geometric(1 - self.gamma, size=B)
        n = r.geometric(1 - self.lam, size=B) if self.lam < 1 else np.full(B, 10**9)
        boot = (n < R) & (k > n)
        goal_t = t + np.minimum(k, R)  # clamp at trajectory end as in CRL
        boot_t = t + np.minimum(n, R)
        return dict(s=self.S[i, t], a=self.A[i, t], g=self.S[i, goal_t],
                    sb=self.S[i, boot_t], ab=self.A[i, boot_t], boot=boot)


def mlp(i, o, h=256):
    return nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.ReLU(),
                         nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(), nn.Linear(h, o))


class Critic(nn.Module):
    def __init__(self, d=64, nA=4):
        super().__init__()
        self.d, self.nA = d, nA
        self.phi_net, self.psi = mlp(2, nA * d), mlp(2, d)

    def phis(self, x):  # B x nA x d
        return self.phi_net(x).view(-1, self.nA, self.d)


def eval_pairs(maze, lo, hi, n=300, seed=0):
    rng = np.random.default_rng(seed)
    p = np.argwhere((maze.dist >= lo) & (maze.dist <= hi))
    return p[rng.choice(len(p), size=min(n, len(p)), replace=False)]


@torch.no_grad()
def success(critic, maze, pairs, obs, max_steps=100, eps=0.1, seed=0):
    rng = np.random.default_rng(seed)
    s, g = pairs[:, 0].copy(), pairs[:, 1]
    done = s == g
    psi = critic.psi(obs[g])
    for _ in range(max_steps):
        q = torch.einsum("nad,nd->na", critic.phis(obs[s]), psi).numpy()
        a = q.argmax(1)
        rnd = rng.random(len(s)) < eps
        a[rnd] = rng.integers(4, size=rnd.sum())
        s = np.where(done, s, maze.next[s, a])
        done |= s == g
    return float(done.mean())


@torch.no_grad()
def dist_corr(critic, maze, obs):
    """Spearman correlation of max_a f with negative shortest path distance on far pairs"""
    pairs = np.argwhere(maze.dist >= 10)
    v = torch.einsum("nad,nd->na", critic.phis(obs[pairs[:, 0]]), critic.psi(obs[pairs[:, 1]])).max(1).values.numpy()
    rank = lambda x: np.argsort(np.argsort(x))
    return float(np.corrcoef(rank(v), rank(-maze.dist[pairs[:, 0], pairs[:, 1]]))[0, 1])


def run(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    maze = Maze()
    S, A = collect(maze, cfg["dataset"], cfg["seed"])
    smp = Sampler(S, A, cfg["gamma"], cfg["lam"], np.random.default_rng(cfg["seed"]))
    obs = torch.tensor(maze.obs)
    critic = Critic(cfg["d"]); target = Critic(cfg["d"]); target.load_state_dict(critic.state_dict())
    opt = torch.optim.Adam(critic.parameters(), lr=cfg["lr"])
    near, far = eval_pairs(maze, 3, 6), eval_pairs(maze, 12, 999)
    B, d = cfg["batch"], cfg["d"]
    ar = torch.arange(B); eye = torch.eye(B, dtype=torch.bool)
    curve, stats, t0 = [], [], time.time()

    for step in range(1, cfg["steps"] + 1):
        b = smp.sample(B)
        s, a, g = obs[b["s"]], torch.as_tensor(b["a"]), obs[b["g"]]
        boot = torch.as_tensor(b["boot"])
        phi = critic.phis(s)[ar, a]
        psi = critic.psi(g)
        logits = phi @ psi.T / math.sqrt(d)  # B x B
        neg = F.softplus(logits).masked_fill(eye, 0).sum(1) / (B - 1)  # mean BCE over negatives
        pos_mc = F.softplus(-logits.diagonal())  # BCE on own future goal
        j = (ar + torch.randint(1, B, (B,))) % B  # random other row goal
        with torch.no_grad():
            tl = (target.phis(obs[b["sb"]])[ar, torch.as_tensor(b["ab"])] * target.psi(g[j])).sum(-1) / math.sqrt(d)
            w_raw = tl.exp()
            w = w_raw.clamp(max=cfg["w_max"])
        pos_boot = w * F.softplus(-logits[ar, j])
        loss = (torch.where(boot, pos_boot, pos_mc) + neg).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, tp in zip(critic.parameters(), target.parameters()):
                tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)

        bf = boot.float()
        stats.append([loss.item(), 1 - bf.mean().item(),
                      (w * bf).sum().item() / max(bf.sum().item(), 1),
                      ((w_raw > cfg["w_max"]).float() * bf).sum().item() / max(bf.sum().item(), 1),
                      logits.diagonal().mean().item(), logits.masked_fill(eye, 0).sum().item() / (B * B - B)])
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            m = np.mean(stats, 0); stats = []
            row = dict(step=step, loss=m[0], mc_frac=m[1], w_mean=m[2], clip_frac=m[3], logit_pos=m[4], logit_neg=m[5],
                       success_near=success(critic, maze, near, obs, seed=step),
                       success_far=success(critic, maze, far, obs, seed=step),
                       dist_corr=dist_corr(critic, maze, obs), time=time.time() - t0)
            curve.append(row)
            print(f"[{cfg['dataset']} lam={cfg['lam']} seed={cfg['seed']}] " +
                  " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    out = dict(cfg=cfg, curve=curve, final=curve[-1])
    os.makedirs(cfg["out"], exist_ok=True)
    with open(os.path.join(cfg["out"], f"{cfg['dataset']}_lam{cfg['lam']}_s{cfg['seed']}.json"), "w") as f:
        json.dump(out, f)
    return out


def plot(out_dir, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out_dir, "*.json")))]
    os.makedirs(fig_dir, exist_ok=True)
    keys = ["success_far", "success_near", "dist_corr", "mc_frac", "w_mean", "clip_frac"]
    groups = {}
    for r in runs:
        groups.setdefault((r["cfg"]["dataset"], r["cfg"]["lam"]), []).append(r)
    rows = []
    for (ds, lam), rs in sorted(groups.items()):
        row = dict(dataset=ds, lam=lam, seeds=len(rs))
        for k in keys:
            v = np.array([r["final"][k] for r in rs])
            row[k] = v.mean(); row[k + "_ci95"] = 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        rows.append(row)
    with open(os.path.join(fig_dir, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    for r in rows:
        print(f"{r['dataset']:9s} lam={r['lam']:<5} n={r['seeds']} far={r['success_far']:.2f}±{r['success_far_ci95']:.2f} "
              f"near={r['success_near']:.2f}±{r['success_near_ci95']:.2f} corr={r['dist_corr']:.2f} "
              f"mc={r['mc_frac']:.2f} w={r['w_mean']:.2f} clip={r['clip_frac']:.3f}")

    datasets = sorted({r["dataset"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, title in zip(axes, ["success_far", "success_near"], ["Far goals (dist >= 12)", "Near goals (dist 3-6)"]):
        for ds in datasets:
            rr = [r for r in rows if r["dataset"] == ds]
            x = np.arange(len(rr))
            ax.errorbar(x, [r[key] for r in rr], yerr=[r[key + "_ci95"] for r in rr], marker="o", capsize=3, label=ds)
            ax.set_xticks(x, [str(r["lam"]) for r in rr])
        ax.set_title(title); ax.set_xlabel("lambda  (0 = 1-step TD, 1 = CRL)"); ax.grid(alpha=.3)
    axes[0].set_ylabel("success rate"); axes[0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "success_vs_lambda.png"), dpi=200)
    print("wrote", fig_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="stitch", choices=list(DATA))
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--eval_every", type=int, default=2000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--w_max", type=float, default=50.0)
    p.add_argument("--out", default="results/runs")
    p.add_argument("--figs", default="results")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--lams", default="0,0.5,0.8,0.9,0.95,1")
    p.add_argument("--datasets", default="stitch,navigate")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    base = {k: v for k, v in vars(a).items() if k not in ("sweep", "lams", "datasets", "seeds", "workers", "plot", "figs")}
    if a.plot:
        return plot(a.out, a.figs)
    if a.sweep:
        cfgs = [dict(base, dataset=ds, lam=float(l), seed=s) for ds in a.datasets.split(",")
                for l in a.lams.split(",") for s in range(a.seeds)]
        cfgs = [c for c in cfgs if not os.path.exists(os.path.join(a.out, f"{c['dataset']}_lam{c['lam']}_s{c['seed']}.json"))]
        print(f"{len(cfgs)} runs on {a.workers} workers")
        with Pool(a.workers) as pool:
            pool.map(run, cfgs, chunksize=1)
        return plot(a.out, a.figs)
    run(base)


if __name__ == "__main__":
    main()
