#!/usr/bin/env python3
"""Online CRL on point Spiral11x11 with an optional TD lambda critic"""
import argparse, csv, glob, json, os, time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import point_env

T = 100  # episode length for 11x11 mazes


def mlp(i, o, h=(256, 256)):
    layers, d = [], i
    for w in h:
        layers += [nn.Linear(d, w), nn.ReLU()]; d = w
    return nn.Sequential(*layers, nn.Linear(d, o))


class Critic(nn.Module):
    def __init__(self, repr_dim=64):
        super().__init__()
        self.sa, self.g = mlp(4, repr_dim), mlp(2, repr_dim)

    def phi(self, s, a):
        return self.sa(torch.cat([s, a], -1))

    def psi(self, g):
        return self.g(g)


class Actor(nn.Module):  # tanh Gaussian policy as in acme
    def __init__(self):
        super().__init__()
        self.net = mlp(4, 4)

    def forward(self, s, g, deterministic=False):
        out = self.net(torch.cat([s, g], -1))
        mu, scale = out[..., :2], F.softplus(out[..., 2:]) + 1e-6
        if deterministic:
            return torch.tanh(mu)
        return torch.tanh(mu + scale * torch.randn_like(mu))


class Replay:
    def __init__(self, cap_eps=10_000):
        self.S = np.zeros((cap_eps, T + 1, 2), np.float32)
        self.A = np.zeros((cap_eps, T + 1, 2), np.float32)
        self.n, self.ptr, self.cap = 0, 0, cap_eps

    def add(self, S, A):
        self.S[self.ptr], self.A[self.ptr] = S, A
        self.ptr = (self.ptr + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, B, gamma, lam, rng):
        e = rng.integers(self.n, size=B)
        t = rng.integers(T, size=B)  # final state has no future
        R = T - t  # future states left
        u = rng.random(B)
        k = np.ceil(np.log1p(-u * (1 - gamma ** R)) / np.log(gamma)).astype(np.int64)  # truncated geometric over the rest of the episode
        k = np.clip(k, 1, R)
        n = rng.geometric(1 - lam, size=B) if lam < 1 else np.full(B, 10**9)
        boot = (n < R) & (k > n)
        bt = t + np.minimum(n, R - 1)
        return dict(s=self.S[e, t], a=self.A[e, t], g=self.S[e, t + k], sb=self.S[e, bt], ab=self.A[e, bt], boot=boot)


def evaluate(actor, n_eps, seed):
    st = np.random.get_state(); np.random.seed(10_000 + seed)
    envs = [point_env.PointEnv("Spiral11x11") for _ in range(n_eps)]
    obs = np.stack([e.reset() for e in envs]); succ = np.zeros(n_eps, bool)
    with torch.no_grad():
        for _ in range(T):
            a = actor(torch.as_tensor(obs[:, :2]), torch.as_tensor(obs[:, 2:]), deterministic=True).numpy()
            for i, e in enumerate(envs):
                obs[i], r, _, _ = e.step(a[i].astype(np.float32)); succ[i] |= r > 0
    np.random.set_state(st)
    return float(succ.mean())


def run(cfg):
    torch.set_num_threads(1)
    seed, lam, gamma, B = cfg["seed"], cfg["lam"], cfg["gamma"], cfg["batch"]
    np.random.seed(seed); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    critic, actor = Critic(), Actor()
    target = Critic(); target.load_state_dict(critic.state_dict())
    oc, oa = torch.optim.Adam(critic.parameters(), lr=3e-4), torch.optim.Adam(actor.parameters(), lr=3e-4)
    rep = Replay()
    envs = [point_env.PointEnv("Spiral11x11") for _ in range(cfg["actors"])]
    obs = np.stack([e.reset() for e in envs])
    epS = np.zeros((len(envs), T + 1, 2), np.float32); epA = np.zeros((len(envs), T + 1, 2), np.float32); tstep = 0
    eye = torch.eye(B, dtype=torch.bool); ar = torch.arange(B)
    curve, stats, env_steps, grad_debt, t0 = [], [], 0, 0.0, time.time()
    train_succ, cur_succ = [], np.zeros(len(envs), bool)

    while env_steps < cfg["env_steps"]:
        # act
        if rep.n * T < cfg["min_replay"]:
            act = np.random.uniform(-1, 1, size=(len(envs), 2)).astype(np.float32)
        else:
            with torch.no_grad():
                act = actor(torch.as_tensor(obs[:, :2]), torch.as_tensor(obs[:, 2:])).numpy().astype(np.float32)
        epS[:, tstep], epA[:, tstep] = obs[:, :2], act
        for i, e in enumerate(envs):
            obs[i], r, _, _ = e.step(act[i]); cur_succ[i] |= r > 0
        tstep += 1; env_steps += len(envs)
        if tstep == T:  # store T+1 states plus the policy action at the last one
            epS[:, T] = obs[:, :2]
            with torch.no_grad():
                epA[:, T] = actor(torch.as_tensor(obs[:, :2]), torch.as_tensor(obs[:, 2:])).numpy()
            for i in range(len(envs)):
                rep.add(epS[i].copy(), epA[i].copy())
            train_succ += list(cur_succ); cur_succ[:] = False
            obs = np.stack([e.reset() for e in envs]); tstep = 0
        if rep.n * T < cfg["min_replay"]:
            continue
        grad_debt += len(envs) * cfg["updates_per_step"]
        while grad_debt >= 1:
            grad_debt -= 1
            b = rep.sample(B, gamma, lam, rng)
            s, a, g = (torch.as_tensor(b[k]) for k in ("s", "a", "g"))
            boot = torch.as_tensor(b["boot"]).float()
            # critic
            logits = critic.phi(s, a) @ critic.psi(g).T
            pos = torch.diag(1 - boot)
            if lam < 1:
                col = (ar + torch.as_tensor(rng.integers(1, B, size=B))) % B
                with torch.no_grad():
                    tl = (target.phi(torch.as_tensor(b["sb"]), torch.as_tensor(b["ab"])) * target.psi(g[col])).sum(-1)
                    w_raw = tl.exp() * (B - 1)
                    w = w_raw.clamp(max=cfg["w_max"]) * boot
                pos = pos.index_put((ar, col), w, accumulate=True)
            loss_c = (pos * F.softplus(-logits) + (~eye).float() * F.softplus(logits)).mean()
            oc.zero_grad(); loss_c.backward(); oc.step()
            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target.parameters()):
                    tp.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
            # actor with half future and half random goals
            s2, g2 = torch.cat([s, s]), torch.cat([g, torch.roll(g, 1, 0)])
            q = (critic.phi(s2, actor(s2, g2)) * critic.psi(g2)).sum(-1)
            loss_a = -q.mean()
            oa.zero_grad(); loss_a.backward(); oa.step()
            if lam < 1:
                nb = max(boot.sum().item(), 1)
                stats.append([1 - boot.mean().item(), w.sum().item() / nb, ((w_raw > cfg["w_max"]).float() * boot).sum().item() / nb])
        if env_steps % cfg["eval_every"] < len(envs) or env_steps >= cfg["env_steps"]:
            m = np.mean(stats, 0) if stats else [1.0, 0.0, 0.0]; stats = []
            row = dict(env_steps=env_steps, success=evaluate(actor, cfg["eval_eps"], seed),
                       train_success=float(np.mean(train_succ[-1000:])) if train_succ else 0.0,
                       mc_frac=float(m[0]), w_mean=float(m[1]), clip_frac=float(m[2]),
                       critic_loss=loss_c.item(), hours=(time.time() - t0) / 3600)
            curve.append(row)
            os.makedirs(cfg["out"], exist_ok=True)  # save every eval so a crash keeps the curve
            json.dump(dict(cfg=cfg, curve=curve, complete=env_steps >= cfg["env_steps"]),
                      open(os.path.join(cfg["out"], f"lam{lam}_s{seed}.json"), "w"))
            print(f"[lam={lam} seed={seed}] " + " ".join(f"{k}={v:.3f}" for k, v in row.items()), flush=True)


def plot(out, fig_dir):
    runs = [json.load(open(p)) for p in glob.glob(os.path.join(out, "*.json"))]
    runs = [r for r in runs if r.get("complete", True)]  # only fully trained runs
    groups = {}
    for r in runs:
        groups.setdefault(r["cfg"]["lam"], []).append(r)
    rows = []
    for lam, rs in sorted(groups.items(), reverse=True):
        n = min(len(r["curve"]) for r in rs)
        y = np.array([[c["success"] for c in r["curve"][:n]] for r in rs]) * 100
        fin = y[:, -3:].mean(1)
        rows.append(dict(lam=lam, seeds=len(rs), success=fin.mean(), std=fin.std(ddof=1) if len(fin) > 1 else 0,
                         mc_frac=np.mean([r["curve"][-1]["mc_frac"] for r in rs]),
                         clip_frac=np.mean([r["curve"][-1]["clip_frac"] for r in rs])))
    os.makedirs(fig_dir, exist_ok=True)
    with open(os.path.join(fig_dir, "spiral_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"lam={r['lam']:<5} n={r['seeds']} success={r['success']:.1f} ± {r['std']:.1f}  mc={r['mc_frac']:.2f} clip={r['clip_frac']:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--env_steps", type=int, default=1_000_000)
    p.add_argument("--actors", type=int, default=4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--updates_per_step", type=float, default=1.0)
    p.add_argument("--min_replay", type=int, default=10_000)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--w_max", type=float, default=20.0)
    p.add_argument("--eval_every", type=int, default=50_000)
    p.add_argument("--eval_eps", type=int, default=100)
    p.add_argument("--out", default="results_spiral/runs")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--lams", default="1,0.99,0.9,0")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    if a.plot:
        return plot(a.out, os.path.dirname(a.out.rstrip("/")))
    base = {k: v for k, v in vars(a).items() if k not in ("sweep", "lams", "seeds", "workers", "plot")}
    if a.sweep:
        def complete(path):
            try:
                return json.load(open(path)).get("complete", False)
            except Exception:
                return False
        cfgs = [dict(base, lam=float(l), seed=s) for l in a.lams.split(",") for s in range(a.seeds)
                if not complete(os.path.join(a.out, f"lam{float(l)}_s{s}.json"))]
        print(f"{len(cfgs)} runs on {a.workers} workers", flush=True)
        with Pool(a.workers) as pool:
            pool.map(run, cfgs, chunksize=1)
        return plot(a.out, os.path.dirname(a.out.rstrip("/")))
    run(base)


if __name__ == "__main__":
    main()
