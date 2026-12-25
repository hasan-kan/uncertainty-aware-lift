"""Compare all models on the same scenes with many parallel rollouts over all GPUs.   python b3_eval.py WORKERS_PER_GPU

Development set: 400 new scenes with 400 new cameras (none used in training or in the earlier tests).
Three checkpoints per model, so 1200 rollouts per model and error level. Another set stays unused for the final test.
One CSV row per rollout; a restarted job skips what is done."""
import csv
import glob
import itertools
import json
import os
import subprocess
import sys
import time

import b3_common as c

OUT = c.HERE / "eval_dev"
SCENES, SCENE_SEED, CAMERA_SEED = 400, 100_000, 2027
CONDITIONS = [(0, 0), (1, 1), (2, 2), (5, 5), (10, 10), (0, 2), (0, 5), (0, 10), (2, 0), (5, 0), (10, 0)]   # cm, degrees
REFERENCE = {"B1": (18_000, 19_000, 20_000), "B2": (18_000, 19_000, 20_000)}
FIELDS = ["model", "epoch", "set", "sigma_t_cm", "sigma_r_deg", "scene", "success", "steps", "sec"]


def models():
    """model -> {epoch: weights file}, only those that exist."""
    found = {m: {e: c.HERE / "input" / f"{m}_seed_0_epoch_{e}.pt" for e in es} for m, es in REFERENCE.items()}
    found |= {r: {e: c.WEIGHTS / r / f"{r}_epoch_{e}.pt" for e in c.KEEP} for r in c.RUNS}
    return {m: {e: p for e, p in files.items() if p.exists()} for m, files in found.items()}


def all_tasks():
    tasks = []
    for model, files in models().items():
        for epoch in files:
            conditions = [(0, 0)] if model == "B1" else CONDITIONS
            tasks += [(model, epoch, "dev", t, r, SCENE_SEED + k) for t, r in conditions for k in range(SCENES)]
    return tasks


def done_rows():
    rows = {}
    for path in glob.glob(str(OUT / "part_*.csv")):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["sec"]:
                    rows[(r["model"], int(r["epoch"]), r["set"], int(r["sigma_t_cm"]), int(r["sigma_r_deg"]), int(r["scene"]))] = int(r["success"])
    return rows


def cameras():
    import numpy as np
    from cam_utils import generate_camera_poses
    path = OUT / "dev_cameras.json"
    if not path.exists():
        generate_camera_poses(num_cameras=SCENES, azimuth_range=180, output_file=str(path), seed=CAMERA_SEED)
    new = np.array(json.loads(path.read_text())["poses"]).reshape(-1, 4, 4)
    return {"dev": {SCENE_SEED + k: p for k, p in enumerate(new)}}


def worker(index, total):
    import contextlib
    import io
    import numpy as np
    import torch
    from eval import Evaluator
    from models.act import ACTPolicy

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    done, files, poses = done_rows(), models(), cameras()
    todo = [t for t in all_tasks()[index::total] if t not in done]
    env, policies, loaded = c.build_env(), {}, None
    out = open(OUT / f"part_{index}_{int(time.time())}.csv", "w", newline="")
    writer = csv.writer(out)
    writer.writerow(FIELDS)
    for n, (model, epoch, name, s_t, s_r, scene) in enumerate(todo):
        if loaded != (model, epoch):
            data = c.load_weights(files[model][epoch])
            assert int(data["epoch"]) == epoch
            args = c.args_from(data["config"], pose_files=["test_cameras.json"])
            kind = bool(args.use_plucker)
            if kind not in policies:
                policies[kind] = ACTPolicy(args).cuda().eval()
            policy = policies[kind]
            policy.load_state_dict(data["model_state_dict"])
            with contextlib.redirect_stdout(io.StringIO()):
                evaluator = Evaluator(env=env, norm_stats=data["dataset_stats"], dataset_path=str(c.DEMO_PATH), args=args)
            evaluator.camera_poses_by_name = poses
            to_tensor, draw, supplied = evaluator._image_to_tensor, evaluator._render_cam_image, {}
            evaluator._image_to_tensor = lambda image, pose: to_tensor(image, supplied["pose"])

            def checked(pose):
                image = draw(pose)
                return image if c.usable(image) else draw(pose)
            evaluator._render_cam_image = checked
            loaded = (model, epoch)
        rng = np.random.default_rng([c.NOISE_SEED, scene])     # same error direction for every model and level
        z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
        supplied["pose"] = c.perturb(poses[name][scene], s_t, s_r, z_t, z_r)
        if c.render_fault():
            env.reset()
        started = time.time()
        with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
            _, success, steps = evaluator.evaluate(policy, "", "", name, episode_num=scene)
        writer.writerow([model, epoch, name, s_t, s_r, scene, int(success), steps, round(time.time() - started, 2)])
        out.flush()
        if index == 0 and n % 25 == 0:
            print(f"worker 0: {n + 1}/{len(todo)} rollouts, {(time.time() - started):.1f} s for the last one", flush=True)


def summary():
    """Success per model and error level (all checkpoints pooled) and paired difference to B2.
    Intervals resample scenes, because rollouts on the same scene are not independent."""
    import numpy as np
    rows, rng = done_rows(), np.random.default_rng(0)
    draws = rng.integers(SCENES, size=(4000, SCENES))
    groups = {}
    for (model, epoch, name, t, r, scene), success in rows.items():
        groups.setdefault((model, name, t, r), {}).setdefault(scene, []).append(success)
    level = lambda key: np.array([np.mean(v) for _, v in sorted(groups[key].items())])
    table = []

    def add(label, what, values, base):
        lo, hi = np.percentile(values[draws].mean(1), [2.5, 97.5]) if len(values) == SCENES else (np.nan, np.nan)
        line = [label, what, len(values), *(round(100 * x, 1) for x in (values.mean(), lo, hi))]
        if base is not None and len(base) == len(values) == SCENES:
            gap = values - base
            line += [round(100 * x, 1) for x in (gap.mean(), *np.percentile(gap[draws].mean(1), [2.5, 97.5]))]
        else:
            line += ["", "", ""]
        table.append(line)
    for t, r in CONDITIONS:
        base = level(("B2", "dev", t, r)) if ("B2", "dev", t, r) in groups else None
        for key in sorted(k for k in groups if k[1:] == ("dev", t, r)):
            add(key[0], f"{t} cm + {r} deg", level(key), base)
    combined = CONDITIONS[:5]
    whole = lambda m: all(len(groups.get((m, "dev", t, r), {})) == SCENES for t, r in combined)
    mean = lambda m: np.mean([level((m, "dev", t, r)) for t, r in combined], axis=0)
    for model in sorted({k[0] for k in groups}):
        if whole(model) and whole("B2"):
            add(model, "MEAN of 0/1/2/5/10 combined", mean(model), mean("B2"))
    head = ["model", "condition", "scenes", "success", "low", "high", "minus_B2", "gap_low", "gap_high"]
    with open(OUT / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows([head, *table])
    with open(OUT / "all_rollouts.csv", "w", newline="") as f:
        csv.writer(f).writerows([FIELDS[:7], *((*k, v) for k, v in sorted(rows.items()))])
    for line in [head, *table]:
        print("  ".join(str(x).ljust(w) for x, w in zip(line, (9, 28, 6, 7, 6, 6, 8, 7, 7))))
    wb = c.start_wandb("B3_altay_dev_eval", {"scenes": SCENES, "conditions": CONDITIONS}, "B3_altay")
    if wb is not None:
        c.log_wandb(wb, {"dev_summary": wb.Table(columns=head, data=[[str(x) for x in line] for line in table])})
        wb.finish()


def main(per_gpu):
    import torch
    OUT.mkdir(exist_ok=True)
    cameras()
    gpus = torch.cuda.device_count()
    total = gpus * per_gpu
    print(f"{len(all_tasks())} rollouts, {len(done_rows())} done, {gpus} GPUs x {per_gpu} workers", flush=True)
    for attempt in range(3):        # crashed workers are restarted and skip finished rollouts
        jobs = []
        for i in range(total):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(i % gpus)}
            if env["MUJOCO_GL"] == "egl":
                env["MUJOCO_EGL_DEVICE_ID"] = str(i % gpus)
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, "worker", str(i), str(total)], env=env))
        codes = [job.wait() for job in jobs]
        if not any(codes):
            break
        print(f"attempt {attempt + 1}: {sum(map(bool, codes))} workers failed", flush=True)
    summary()
    missing = len(set(all_tasks()) - set(done_rows()))
    print(f"MISSING {missing} rollouts" if missing else "EVAL COMPLETE", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
        sys.stdout.flush()
        os._exit(0)
    elif sys.argv[1] == "summary":
        summary()
    else:
        main(int(sys.argv[1]))
