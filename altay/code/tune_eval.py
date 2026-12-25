"""Tests for the tuning runs, on the scenes, cameras and pose errors of b3_eval.py.

python tune_eval.py check RUN EPOCH WORKERS     100 scenes x 5 error levels (during training)
python tune_eval.py confirm RUN EPOCH WORKERS   the other 300 scenes x 5 error levels (chosen epoch)"""
import csv
import os
import shutil
import subprocess
import sys

import b3_common as c
import b3_eval as e
import tune_common as t


def setup(mode, run, epoch):
    epoch = int(epoch)
    e.OUT = t.folder(run, mode)
    e.OUT.mkdir(parents=True, exist_ok=True)
    if not (e.OUT / "dev_cameras.json").exists():
        shutil.copyfile(c.HERE / "eval_dev" / "dev_cameras.json", e.OUT / "dev_cameras.json")
    scenes = t.SCENES[mode]
    tasks = [(run, epoch, "dev", s, s, e.SCENE_SEED + k) for s in t.LEVELS for k in scenes]
    e.models, e.all_tasks = lambda: {run: {epoch: t.weights(run, epoch)}}, lambda: tasks
    return tasks


def tell_sigma(mode):
    """B4 is told the size of the error before each rollout: the right one, or a wrong one as a control."""
    import models.act
    import sigma_act
    factor, perturb = t.TOLD.get(mode, 1.0), c.perturb

    def told(pose, sigma_t, sigma_r, *directions):
        sigma_act.TOLD["sigma"] = (factor * sigma_t, factor * sigma_r)
        return perturb(pose, sigma_t, sigma_r, *directions)
    models.act.ACTPolicy, c.perturb = sigma_act.SigmaACT, told


def b2_rate(level, scenes):
    """The original B2 (18k-20k) on the same scenes."""
    wanted = {e.SCENE_SEED + k for k in scenes}
    with open(c.HERE / "eval_dev" / "all_rollouts.csv", newline="") as f:
        hits = [int(r["success"]) for r in csv.DictReader(f) if r["model"] == "B2" and int(r["scene"]) in wanted
                and int(r["sigma_t_cm"]) == int(r["sigma_r_deg"]) == level]
    return sum(hits) / len(hits)


def main(mode, run, epoch, workers):
    tasks, total = setup(mode, run, epoch), int(workers)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    for _ in range(3):              # crashed workers are restarted and skip finished rollouts
        env = {**os.environ, "MUJOCO_EGL_DEVICE_ID": gpu}
        jobs = [subprocess.Popen([sys.executable, "-u", __file__, "worker", str(i), str(total), mode, run, epoch], env=env)
                for i in range(total)]
        if not any([job.wait() for job in jobs]):
            break
    done = e.done_rows()
    if any(task not in done for task in tasks):
        raise SystemExit("some rollouts are missing")
    scenes = t.SCENES[mode]
    rate = [sum(done[(run, int(epoch), "dev", s, s, e.SCENE_SEED + k)] for k in scenes) / len(scenes) for s in t.LEVELS]
    b2 = [b2_rate(s, scenes) for s in t.LEVELS]
    path = e.OUT / f"{mode}.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["epoch", *(f"error_{s}" for s in t.LEVELS), "mean", "b2_mean"])
        w.writerow([epoch, *(round(x, 4) for x in (*rate, sum(rate) / 5, sum(b2) / 5))])
    name = {"check": "success", "confirm": "chosen_epochs"}.get(mode, mode)
    t.log(run, {"epoch": int(epoch), **{f"{name}/error_{s}cm_{s}deg": x for s, x in zip(t.LEVELS, rate)},
                f"{name}/mean_of_5_levels": sum(rate) / 5, f"{name}/mean_minus_original_B2": (sum(rate) - sum(b2)) / 5})
    print(f"[{run}] {mode} epoch {epoch}: " + " ".join(f"{100 * x:.0f}%" for x in rate) + f" mean {20 * sum(rate):.1f}%", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        setup(*sys.argv[4:7])
        if sys.argv[5].startswith("B4"):
            tell_sigma(sys.argv[4])
        e.worker(int(sys.argv[2]), int(sys.argv[3]))
        sys.stdout.flush()
        os._exit(0)
    main(*sys.argv[1:5])
