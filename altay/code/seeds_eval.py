"""Success tests for B1/B2 seeds 1 and 2, with the rollout code, scenes, cameras and pose errors of b3_eval.py.

python seeds_eval.py curve RUN EPOCH WORKERS   during training: 100 scenes, no pose error, one checkpoint
python seeds_eval.py final WORKERS_PER_GPU     after training: 400 scenes x 3 checkpoints; B2 at all 11 error levels
python seeds_eval.py summary                   table of seeds 0, 1 and 2"""
import csv
import os
import shutil
import subprocess
import sys

import b3_common as c
import b3_eval as e

RUNS = ("B1_seed_1", "B1_seed_2", "B2_seed_1", "B2_seed_2")
KEEP = (18_000, 19_000, 20_000)
CURVE_SCENES = 100
SEED_0 = c.HERE / "eval_dev"        # B1/B2 seed 0 were tested there on the same scenes


def setup(mode, run=None, epoch=None):
    """Point the shared evaluation code at these models and this output folder."""
    if mode == "curve":
        e.OUT = c.HERE / "eval_curve" / run
        files = {run: {int(epoch): c.HERE / "weights_check" / f"{run}.pt"}}
        tasks = [(run, int(epoch), "dev", 0, 0, e.SCENE_SEED + k) for k in range(CURVE_SCENES)]
    else:
        e.OUT = c.HERE / "eval_seeds"
        files = {r: {n: c.WEIGHTS / r / f"{r}_epoch_{n}.pt" for n in KEEP} for r in RUNS}
        tasks = [(r, n, "dev", t, d, e.SCENE_SEED + k) for r in RUNS for n in KEEP
                 for t, d in (e.CONDITIONS if r.startswith("B2") else [(0, 0)]) for k in range(e.SCENES)]
    e.OUT.mkdir(parents=True, exist_ok=True)
    if not (e.OUT / "dev_cameras.json").exists():
        shutil.copyfile(SEED_0 / "dev_cameras.json", e.OUT / "dev_cameras.json")
    e.models, e.all_tasks = lambda: files, lambda: tasks
    return tasks


def run_workers(tasks, mode_args, gpus, total):
    """gpus: list of GPU numbers. Crashed workers are restarted and skip finished rollouts."""
    for attempt in range(3):
        jobs = []
        for i in range(total):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus[i % len(gpus)]}
            if env["MUJOCO_GL"] == "egl":
                env["MUJOCO_EGL_DEVICE_ID"] = gpus[i % len(gpus)]
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, "worker", str(i), str(total), *mode_args], env=env))
        if not any([job.wait() for job in jobs]):
            break
        print(f"attempt {attempt + 1}: some workers failed", flush=True)
    done = e.done_rows()
    missing = [t for t in tasks if t not in done]
    if missing:
        raise SystemExit(f"MISSING {len(missing)} rollouts")
    return done


def curve(run, epoch, workers):
    tasks = setup("curve", run, epoch)
    done = run_workers(tasks, ["curve", run, epoch], [os.environ["CUDA_VISIBLE_DEVICES"]], int(workers))
    by_epoch = {}
    for key, success in done.items():
        by_epoch.setdefault(key[1], []).append(success)
    with open(e.OUT / "curve.csv", "w", newline="") as f:
        csv.writer(f).writerows([["epoch", "scenes", "success"],
                                 *([n, len(v), sum(v) / len(v)] for n, v in sorted(by_epoch.items()))])


def final(per_gpu):
    import torch
    tasks = setup("final")
    gpus = [str(i) for i in range(torch.cuda.device_count())]
    print(f"{len(tasks)} rollouts, {len(e.done_rows())} done, {len(gpus)} GPUs x {per_gpu} workers", flush=True)
    run_workers(tasks, ["final"], gpus, len(gpus) * int(per_gpu))
    summary()
    print("EVAL COMPLETE", flush=True)


def summary():
    """Mean over the three seeds, each seed alone, and a 95% interval that resamples scenes (not seeds)."""
    import numpy as np
    setup("final")
    rows = dict(e.done_rows())
    e.OUT = SEED_0
    rows |= {(f"{k[0]}_seed_0", *k[1:]): v for k, v in e.done_rows().items() if k[0] in ("B1", "B2") and k[2] == "dev"}
    e.OUT = c.HERE / "eval_seeds"
    scenes = {}
    for (model, _, _, t, r, scene), success in rows.items():
        scenes.setdefault((model, t, r), {}).setdefault(scene, []).append(success)
    draws = np.random.default_rng(0).integers(e.SCENES, size=(4000, e.SCENES))
    table = [["model", "condition", "seed_0", "seed_1", "seed_2", "mean", "low", "high", "sd_seeds"]]
    for t, r in e.CONDITIONS:
        for variant in ("B1", "B2"):
            seeds = [scenes.get((f"{variant}_seed_{s}", t, r), {}) for s in range(3)]
            if any(len(s) != e.SCENES for s in seeds):
                continue
            values = np.array([[np.mean(v) for _, v in sorted(s.items())] for s in seeds])
            low, high = np.percentile(values.mean(0)[draws].mean(1), [2.5, 97.5])
            each = values.mean(1)
            table.append([variant, f"{t} cm + {r} deg", *(round(100 * float(x), 1) for x in
                                                          (*each, each.mean(), low, high, each.std(ddof=1)))])
    with open(e.OUT / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(table)
    for line in table:
        print("  ".join(str(x).ljust(w) for x, w in zip(line, (6, 16, 7, 7, 7, 6, 6, 6, 8))))
    wb = c.start_wandb("B1_B2_seeds_eval", {"scenes": e.SCENES, "checkpoints": KEEP}, "seeds_eval")
    if wb is not None:
        c.log_wandb(wb, {"seeds_summary": wb.Table(columns=table[0], data=[[str(x) for x in line] for line in table[1:]])})
        wb.finish()


if __name__ == "__main__":
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "worker":
        setup(*rest[2:])
        e.worker(int(rest[0]), int(rest[1]))
        sys.stdout.flush()
        os._exit(0)
    {"curve": curve, "final": final, "summary": summary}[mode](*rest)
