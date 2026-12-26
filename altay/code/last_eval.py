"""Tests of the last job, with the rollout loop of b3_eval.py.

python last_eval.py peak RUN EPOCH WORKERS      200 development scenes x 4 error levels, during fine-tuning (one GPU)
python last_eval.py compare WORKERS_PER_GPU     B3ft against our B3 on the 400 scenes of the B4 test (all GPUs)

Fixed before the results:
  peak    = the three neighbouring tested epochs with the highest average over 4 error levels and 3 seeds (same epochs for all seeds)
  B3ft or ours = the higher average over 5 error levels, if the 95% range of the difference (resampling scenes) excludes 0.
                 Otherwise it is a tie, and the one with more success without camera error is taken."""
import csv
import fcntl
import os
import shutil
import subprocess
import sys
import time

import b3_common as c
import b3_eval as e
import last_common as l
import tune_common as t

PEAK, FINAL = c.HERE / "eval_last_peak", c.HERE / "eval_last_b3"


def peak_rows(run):
    path = PEAK / run / "peak.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {int(r["epoch"]): float(r["mean"]) for r in csv.DictReader(f)}


def window(kind):
    """The peak: three neighbouring epochs, averaged over the seeds."""
    rows = [peak_rows(f"{kind}_seed_{s}") for s in (0, 1, 2)]
    mean = {x: sum(r[x] for r in rows) / 3 for x in l.TESTED}
    options = [l.TESTED[i:i + 3] for i in range(len(l.TESTED) - 2)]
    return max(options, key=lambda w: sum(mean[x] for x in w)), mean


def plan(mode, run=None, epoch=None):
    """Tells b3_eval.py which models, scenes and errors to use."""
    if mode == "peak":
        e.OUT, cameras = PEAK / run, c.HERE / "eval_dev" / "dev_cameras.json"
        files, levels, scenes = {run: {int(epoch): l.weights(run, int(epoch))}}, l.LEVELS, l.PEAK_SCENES
    else:
        e.OUT, cameras, e.SCENE_SEED = FINAL, c.HERE / "eval_contest" / "dev_cameras.json", 300_000
        chosen = window("B3ft_altay")[0]
        files = {f"{kind}_seed_{s}": {x: l.weights(f"{kind}_seed_{s}", x) for x in epochs}
                 for kind, epochs in (("B3ft_altay", chosen), ("B3_max5", l.MAX5_EPOCHS)) for s in (0, 1, 2)}
        levels, scenes = l.FINAL_LEVELS, range(e.SCENES)
    e.OUT.mkdir(parents=True, exist_ok=True)
    if not (e.OUT / "dev_cameras.json").exists():
        shutil.copyfile(cameras, e.OUT / "dev_cameras.json")
    tasks = [(m, x, "dev", s, s, e.SCENE_SEED + k) for m, epochs in files.items() for x in epochs for s in levels for k in scenes]
    e.models, e.all_tasks = lambda: files, lambda: tasks
    return files, tasks


def tell_sigma():
    """Hasan's B4 is told the size of the error before each rollout."""
    import models.act
    import sigma_input
    perturb = c.perturb

    def told(pose, sigma_t, sigma_r, *directions):
        sigma_input.TOLD["sigma"] = (float(sigma_t), float(sigma_r))
        return perturb(pose, sigma_t, sigma_r, *directions)
    models.act.ACTPolicy, c.perturb = sigma_input.InputSigmaACT, told


def rollouts(tasks, total, gpus, *mode):
    for _ in range(3):              # crashed workers are restarted and skip finished rollouts
        jobs = [subprocess.Popen([sys.executable, "-u", __file__, "worker", str(i), str(total), *mode],
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus[i % len(gpus)], "MUJOCO_EGL_DEVICE_ID": gpus[i % len(gpus)]})
                for i in range(total)]
        if not any([job.wait() for job in jobs]):
            break
    done = e.done_rows()
    if any(x not in done for x in tasks):
        raise SystemExit("some rollouts are missing")
    return done


def peak(run, epoch, workers):
    if int(epoch) in peak_rows(run):
        return
    _, tasks = plan("peak", run, epoch)
    with open(f"/tmp/last_eval_{os.environ['USER']}.lock", "w") as lock:       # one test at a time on a machine, so memory is never short
        fcntl.flock(lock, fcntl.LOCK_EX)
        # six training runs share this GPU: only 10 to 15 test processes fit, the others crashed (25 December)
        done = rollouts(tasks, min(int(workers), 10), [os.environ["CUDA_VISIBLE_DEVICES"]], "peak", run, epoch)
    rate = [sum(done[run, int(epoch), "dev", s, s, e.SCENE_SEED + k] for k in l.PEAK_SCENES) / len(l.PEAK_SCENES) for s in l.LEVELS]
    path, mean = PEAK / run / "peak.csv", sum(rate) / len(rate)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["epoch", *(f"error_{s}" for s in l.LEVELS), "mean"])
        w.writerow([epoch, *(round(x, 4) for x in (*rate, mean))])
    t.log(run, {"epoch": int(epoch), **{f"success/error_{s}cm_{s}deg": x for s, x in zip(l.LEVELS, rate)}, "success/mean_of_4_levels": mean})
    print(f"[{run}] epoch {epoch}: " + " ".join(f"{100 * x:.0f}%" for x in rate) + f" mean {100 * mean:.1f}%", flush=True)


def fetch(files):
    """Checkpoints that were moved to W&B to free space: ask the login machine to bring them back."""
    paths = [p for epochs in files.values() for p in epochs.values()]
    with open(t.LIVE / "need.txt", "a") as f:
        f.writelines(f"{p.relative_to(c.HERE)}\n" for p in paths)
    for _ in range(90):
        missing = [p.name for p in paths if not p.exists()]
        if not missing:
            return
        print("waiting for", missing, flush=True)
        time.sleep(60)
    raise SystemExit("some checkpoints did not come back")


def compare(per_gpu):
    import numpy as np
    import torch
    for kind in ("B3ft_altay", "B4ft_altay"):
        best, mean = window(kind)
        note = "  THE PEAK IS AT THE LAST EPOCH: train longer" if best[-1] == l.TESTED[-1] else ""
        print(f"{kind}: chosen epochs {best}; mean per epoch " + " ".join(f"{x}: {100 * v:.1f}%" for x, v in mean.items()) + note, flush=True)
    files, tasks = plan("compare")
    fetch(files)
    count = torch.cuda.device_count()
    done = rollouts(tasks, count * int(per_gpu), [str(i) for i in range(count)], "compare")
    with open(FINAL / "all_rollouts.csv", "w", newline="") as f:
        csv.writer(f).writerows([e.FIELDS[:7], *((*k, v) for k, v in sorted(done.items()))])
    # scenes x levels x (seed, epoch), averaged over the last one
    x = {kind: 100 * np.array([[[done[m, y, "dev", s, s, e.SCENE_SEED + k] for m in files if m.startswith(kind) for y in files[m]]
                                for s in l.FINAL_LEVELS] for k in range(e.SCENES)], dtype=float) for kind in ("B3ft_altay", "B3_max5")}
    draws = np.random.default_rng(0).integers(e.SCENES, size=(10_000, e.SCENES))

    def text(v):
        low, high = np.percentile(v[draws].mean(1), [2.5, 97.5])
        return f"{v.mean():.1f} ({low:.1f} to {high:.1f})", low, high
    table = [["model", "epochs", *(f"{s} cm + {s} deg" for s in l.FINAL_LEVELS), "average", *(f"average of seed {s}" for s in (0, 1, 2))]]
    for kind, v in x.items():
        table.append([kind, " ".join(map(str, files[f"{kind}_seed_0"])), *v.mean((0, 2)).round(1), text(v.mean((1, 2)))[0],
                      *v.reshape(e.SCENES, len(l.FINAL_LEVELS), 3, 3).mean((0, 1, 3)).round(1)])
    gap = x["B3ft_altay"].mean(2) - x["B3_max5"].mean(2)
    whole, low, high = text(gap.mean(1))
    table.append(["B3ft minus ours", "", *(text(gap[:, i])[0] for i in range(len(l.FINAL_LEVELS))), whole, "", "", ""])
    clean = "B3ft" if gap[:, 0].mean() > 0 else "ours"
    result = "B3ft is better" if low > 0 else "ours is better" if high < 0 else f"tie; more success without error: {clean}"
    table.append(["result", result, *[""] * (len(table[0]) - 2)])
    with open(FINAL / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(table)
    for line in table:
        print(" | ".join(map(str, line)), flush=True)
    if not t.finished(l.COMPARE):
        t.log(l.COMPARE, {"config": {"files": {m: list(v) for m, v in files.items()}, "scenes": e.SCENES, "result": result}})
        for i, s in enumerate(l.FINAL_LEVELS):
            t.log(l.COMPARE, {"error_level": s, **{f"success/{kind}": v[:, i].mean() / 100 for kind, v in x.items()}})
        t.log(l.COMPARE, {"finished": True})


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        plan(*sys.argv[4:])
        if "B4ft_altay" in " ".join(sys.argv[4:]):
            tell_sigma()
        e.worker(int(sys.argv[2]), int(sys.argv[3]))
        sys.stdout.flush()
        os._exit(0)
    {"peak": peak, "compare": compare}[sys.argv[1]](*sys.argv[2:])
