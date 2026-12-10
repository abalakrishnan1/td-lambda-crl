"""Aggregate OGBench runs as in the OGBench paper"""
import argparse, csv, glob, json, os
from collections import defaultdict

import numpy as np

PUBLISHED = {"pointmaze-medium-stitch-v0": "0 ± 1"}  # CRL in OGBench Table 2


def boot_ci(x, n=10000, seed=0):
    if len(x) < 2:
        return (float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    m = r.choice(x, size=(n, len(x))).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save_dir", default="exp/")
    p.add_argument("--out", default="tdl_results")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    finals, curves, diags = defaultdict(list), defaultdict(list), defaultdict(list)
    for fj in glob.glob(os.path.join(a.save_dir, "*", "*", "*", "flags.json")):
        d = os.path.dirname(fj)
        fl = json.load(open(fj))
        env, lam = fl["env_name"], fl["agent"]["tdl_lambda"]
        if not os.path.exists(os.path.join(d, "eval.csv")):  # run still starting
            continue
        ev = list(csv.DictReader(open(os.path.join(d, "eval.csv"))))
        ev = [e for e in ev if e.get("evaluation/overall_success", "") != ""]
        if len(ev) < 4:  # need 3 evals after the initial one
            continue
        steps = [int(float(e["step"])) for e in ev]
        if steps[-1] < int(fl.get("train_steps", 1_000_000)):  # only fully trained runs
            print(f"skip incomplete run ({steps[-1]} steps): {d}")
            continue
        succ = [float(e["evaluation/overall_success"]) for e in ev]
        finals[(env, lam)].append(np.mean(succ[-3:]) * 100)
        curves[(env, lam)].append((steps, succ))
        tp = os.path.join(d, "train.csv")
        tr = list(csv.DictReader(open(tp))) if os.path.exists(tp) else []
        last = tr[-max(1, len(tr) // 10):]  # last tenth of training logs
        diags[(env, lam)].append({k: np.mean([float(r[f"training/critic/{k}"]) for r in last if r.get(f"training/critic/{k}")])
                                  for k in ["mc_frac", "w_mean", "clip_frac", "logits_pos", "logits_neg", "binary_accuracy"]
                                  if tr and f"training/critic/{k}" in tr[0]})

    rows = []
    for (env, lam), xs in sorted(finals.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        x = np.array(xs); lo, hi = boot_ci(x)
        dg = {k: np.mean([d[k] for d in diags[(env, lam)] if k in d]) for k in set().union(*diags[(env, lam)])}
        rows.append(dict(env=env, lam=lam, seeds=len(x), success_mean=x.mean(), success_std=x.std(ddof=1) if len(x) > 1 else 0,
                         ci_lo=lo, ci_hi=hi, published_CRL=PUBLISHED.get(env, ""), **dg))
    if not rows:
        print("no finished runs yet"); return
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['env']:30s} lam={r['lam']:<5} n={r['seeds']} success={r['success_mean']:5.1f} ± {r['success_std']:4.1f} "
              f"[95% CI {r['ci_lo']:.1f}, {r['ci_hi']:.1f}]  mc={r.get('mc_frac', float('nan')):.2f} "
              f"w={r.get('w_mean', float('nan')):.2f} clip={r.get('clip_frac', float('nan')):.3f}  (published CRL {r['published_CRL']})")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    envs = sorted({r["env"] for r in rows})
    fig, axes = plt.subplots(1, len(envs), figsize=(5 * len(envs), 3.6), squeeze=False)
    for ax, env in zip(axes[0], envs):
        for (e, lam), cs in sorted(curves.items(), key=lambda kv: -kv[0][1]):
            if e != env:
                continue
            n = min(len(c[0]) for c in cs)
            st = cs[0][0][:n]; ys = np.array([c[1][:n] for c in cs]) * 100
            ax.plot(st, ys.mean(0), marker="o", ms=3, label=f"λ={lam}" + (" (CRL)" if lam == 1.0 else ""))
            ax.fill_between(st, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), alpha=.15)
        ax.set_title(env.replace("-v0", "")); ax.set_xlabel("gradient steps"); ax.set_ylabel("success (%)"); ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "curves.png"), dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
