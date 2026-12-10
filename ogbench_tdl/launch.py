"""Run the OGBench TD lambda CRL grid with the official CRL settings"""
import argparse, glob, json, os, subprocess, sys, time

CRL_FLAGS = {  # official CRL flags from impls/hyperparameters.sh
    "pointmaze-medium-stitch-v0": "--agent.actor_p_randomgoal=0.5 --agent.actor_p_trajgoal=0.5 --agent.alpha=0.03",
}


def done(save_dir, group, seed, steps):
    for fj in glob.glob(os.path.join(save_dir, "*", group, "*", "flags.json")):
        if json.load(open(fj)).get("seed") != seed:
            continue
        ev = os.path.join(os.path.dirname(fj), "eval.csv")
        if os.path.exists(ev):
            lines = open(ev).read().strip().splitlines()
            if len(lines) > 1 and lines[-1].split(",")[-1].strip() == str(steps):
                return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--save_dir", default="exp/")
    p.add_argument("--eval_interval", type=int, default=100_000)  # OGBench default
    p.add_argument("--eval_episodes", type=int, default=50)  # OGBench pointmaze setting
    p.add_argument("--env", required=True)
    p.add_argument("--lams", required=True, help="comma separated lambdas")
    p.add_argument("--seed_list", required=True, help="comma separated seeds")
    p.add_argument("--log_dir", default="logs")
    a = p.parse_args()

    jobs = []
    for lam in [float(x) for x in a.lams.split(",")]:
        for seed in [int(x) for x in a.seed_list.split(",")]:
            group = f"{a.env}_lam{lam}"
            if done(a.save_dir, group, seed, a.steps):
                continue
            cmd = (f"{sys.executable} main.py --env_name={a.env} --eval_episodes={a.eval_episodes} --eval_interval={a.eval_interval} --video_episodes=0 "
                   f"--train_steps={a.steps} --seed={seed} --run_group={group} --save_dir={a.save_dir} "
                   f"--agent=agents/crl_tdl.py --agent.tdl_lambda={lam} {CRL_FLAGS[a.env]}")
            jobs.append((group, seed, cmd))
    print(f"{len(jobs)} runs to do, {a.parallel} at a time")

    env = dict(os.environ, WANDB_MODE="offline", WANDB_SILENT="true",
               XLA_PYTHON_CLIENT_PREALLOCATE="false")
    os.makedirs(a.log_dir, exist_ok=True)
    running = []
    while jobs or running:
        while jobs and len(running) < a.parallel:
            group, seed, cmd = jobs.pop(0)
            log = open(os.path.join(a.log_dir, f"{group}_s{seed}.log"), "w")
            running.append((group, seed, subprocess.Popen(cmd.split(), stdout=log, stderr=subprocess.STDOUT, env=env), time.time()))
            print(f"start {group} seed={seed}", flush=True)
        for r in list(running):
            if r[2].poll() is not None:
                running.remove(r)
                print(f"exit={r[2].returncode} {r[0]} seed={r[1]} ({(time.time() - r[3]) / 3600:.2f} h)", flush=True)
        time.sleep(10)


if __name__ == "__main__":
    main()
