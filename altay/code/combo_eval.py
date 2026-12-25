"""B4 candidates that need no policy training, on the 400 development scenes with both errors at 0/1/2/5/10 (tune_common.COMBOS).

python combo_eval.py run mixes GPUS WORKERS_PER_GPU        blends of B2 and B3 (GPUS like 0,1,2,3)
python combo_eval.py run corrected GPUS WORKERS_PER_GPU    B2 with the pose corrected first by the newest pose finder
python combo_eval.py summary

weights: one network, every weight = share of B2 + share of B3.   actions: both networks run, their actions are averaged.
B4's rule, fixed before the results: 0% B3 without error, 25% at 1, 50% at 2, 100% from 5 (cm and degrees)."""
import csv
import glob
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import b3_common as c
import b3_eval as e
import tune_common as t

OUT, SCENES = c.HERE / "eval_b4", 400
RULE = {0: 0, 1: 25, 2: 50, 5: 100, 10: 100}


def blended(name):
    return Path(os.environ["LOCAL_DIR"]) / f"{name}.pt"


def tasks_of(group):
    return [(name, 0, "dev", s, s, e.SCENE_SEED + k) for name in t.COMBOS[group] for s in t.LEVELS for k in range(SCENES)]


def finder_file():
    return max((c.WEIGHTS / "POSE_finder").glob("*.pt"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def blend(group):
    """Writes the mixed networks once, so the workers only load them."""
    import torch
    for name, (kind, parts) in t.COMBOS[group].items():
        if kind != "weights" or blended(name).exists():
            continue
        data = {k: c.load_weights(c.HERE / t.FILES[k]) for k in parts}
        first = next(iter(data.values()))
        state = {k: v.clone() for k, v in first["model_state_dict"].items()}
        for d in data.values():
            assert d["model_state_dict"].keys() == state.keys()
            for key, value in first["dataset_stats"].items():
                assert torch.equal(torch.as_tensor(value), torch.as_tensor(d["dataset_stats"][key])), key
        for key, value in state.items():
            if value.is_floating_point():
                state[key] = sum(share * data[k]["model_state_dict"][key] for k, share in parts.items())
        torch.save({"config": first["config"], "dataset_stats": first["dataset_stats"], "model_state_dict": state}, blended(name))
        print("blended", name, parts, flush=True)


class Together:
    """Averages the actions of several networks. Each gets its own copy, because the policy normalises the image in place."""

    def __init__(self, policies):
        self.policies = policies

    def __call__(self, data):
        return sum(share * policy({k: v.clone() for k, v in data.items()}) for policy, share in self.policies)


def worker(index, total, group):
    import contextlib
    import io
    import numpy as np
    import torch
    from eval import Evaluator
    from models.act import ACTPolicy

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    e.OUT = OUT
    done, poses, env = e.done_rows(), e.cameras(), c.build_env()
    todo = [x for x in tasks_of(group)[index::total] if x not in done]
    pool, finder, loaded, now = [], None, None, {}
    stamp = int(time.time())
    out, found = (open(OUT / f"{name}_{group}_{index}_{stamp}.csv", "w", newline="") for name in ("part", "poses"))
    writer, pose_writer = csv.writer(out), csv.writer(found)
    writer.writerow(e.FIELDS)
    pose_writer.writerow(["model", "level", "scene", "cm_before", "degrees_before", "pixels_before", "cm_after", "degrees_after", "pixels_after"])
    for n, (model, epoch, name, s_t, s_r, scene) in enumerate(todo):
        if loaded != model:
            kind, parts = t.COMBOS[group][model]
            files = [(blended(model), 1.0)] if kind == "weights" else [(c.HERE / t.FILES[k], share) for k, share in parts.items()]
            chosen = []
            for i, (path, share) in enumerate(files):
                data = c.load_weights(path)
                args = c.args_from(data["config"], pose_files=["test_cameras.json"])
                if len(pool) <= i:
                    pool.append(ACTPolicy(args).cuda().eval())
                pool[i].load_state_dict(data["model_state_dict"])
                chosen.append((pool[i], share))
            policy = chosen[0][0] if len(chosen) == 1 else Together(chosen)
            with contextlib.redirect_stdout(io.StringIO()):
                evaluator = Evaluator(env=env, norm_stats=data["dataset_stats"], dataset_path=str(c.DEMO_PATH), args=args)
            evaluator.camera_poses_by_name = poses
            to_tensor, draw = evaluator._image_to_tensor, evaluator._render_cam_image
            if kind.startswith("corrected") and finder is None:
                from pose_finder import Finder, errors
                finder = Finder(finder_file(), float(np.asarray(evaluator.intrinsics)[0, 0]))

            def policy_input(image, pose):
                if now["used"] is None:         # the first image of the episode decides the pose for the whole episode
                    now["used"] = now["supplied"]
                    if kind.startswith("corrected"):
                        now["used"] = finder.correct(image, now["supplied"], now["sigma"] if kind == "corrected with sigma" else None)
                return to_tensor(image, now["used"])

            def checked(pose):
                image = draw(pose)
                return image if c.usable(image) else draw(pose)
            evaluator._image_to_tensor, evaluator._render_cam_image = policy_input, checked
            loaded = model
        rng = np.random.default_rng([c.NOISE_SEED, scene])     # same error direction for every model and level
        z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
        truth = poses[name][scene]
        now.update(supplied=c.perturb(truth, s_t, s_r, z_t, z_r), sigma=(s_t, s_r), used=None)
        if c.render_fault():
            env.reset()
        started = time.time()
        with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
            _, success, steps = evaluator.evaluate(policy, "", "", name, episode_num=scene)
        writer.writerow([model, epoch, name, s_t, s_r, scene, int(success), steps, round(time.time() - started, 2)])
        out.flush()
        if kind.startswith("corrected"):
            pose_writer.writerow([model, s_t, scene, *(round(float(x), 3) for p in ("supplied", "used") for x in errors(now[p], truth, finder.focal))])
            found.flush()


def rates(done, name):
    """level -> success, or None while rollouts are missing"""
    hits = {s: [done.get((name, 0, "dev", s, s, e.SCENE_SEED + k)) for k in range(SCENES)] for s in t.LEVELS}
    return None if any(None in h for h in hits.values()) else {s: sum(h) / SCENES for s, h in hits.items()}


def report(group, shown):
    """Every finished combination becomes one line on W&B: success against the size of the error."""
    done = e.done_rows()
    for name in t.COMBOS[group]:
        rate = None if name in shown else rates(done, name)
        if rate:
            shown.add(name)
            mean = sum(rate.values()) / len(rate)
            if not t.finished(f"B4_{name}"):
                kind, parts = t.COMBOS[group][name]
                t.log(f"B4_{name}", {"config": {"kind": kind, "parts": parts, "scenes": SCENES}})
                for s, x in rate.items():
                    t.log(f"B4_{name}", {"error_level": s, "success": x, "mean_of_5_levels": mean})
                t.log(f"B4_{name}", {"finished": True})
            print(f"{time.strftime('%H:%M')} {name}: " + " ".join(f"{100 * x:.0f}%" for x in rate.values()) + f" mean {100 * mean:.1f}%", flush=True)


def run(group, gpus, per_gpu):
    gpus = gpus.split(",")
    total, shown = len(gpus) * int(per_gpu), set()
    e.OUT = OUT
    OUT.mkdir(exist_ok=True)
    if not (OUT / "dev_cameras.json").exists():
        shutil.copyfile(c.HERE / "eval_dev" / "dev_cameras.json", OUT / "dev_cameras.json")
    blend(group)
    for _ in range(3):              # crashed workers are restarted and skip finished rollouts
        jobs = [subprocess.Popen([sys.executable, "-u", __file__, "worker", str(i), str(total), group],
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus[i % len(gpus)], "MUJOCO_EGL_DEVICE_ID": gpus[i % len(gpus)]})
                for i in range(total)]
        while any(job.poll() is None for job in jobs):
            time.sleep(30)
            report(group, shown)
        if not any(job.returncode for job in jobs):
            break
        print(f"{sum(bool(job.returncode) for job in jobs)} workers failed", flush=True)
    report(group, shown)
    if len(shown) < len(t.COMBOS[group]):
        raise SystemExit("some rollouts are missing")
    if group == "mixes":
        summary()


def summary():
    """All blends on the same scenes. A rule picked from the results is picked on scenes 0-199 and scored on 200-399."""
    import numpy as np
    e.OUT = OUT
    done, levels = e.done_rows(), list(t.LEVELS)
    table = lambda name: np.array([[done[(name, 0, "dev", s, s, e.SCENE_SEED + k)] for s in levels] for k in range(SCENES)], dtype=float)

    def known(model, epoch, files):
        hit = {}
        for path in files:
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    if r["model"] == model and int(r["epoch"]) == epoch and r["sigma_t_cm"] == r["sigma_r_deg"]:
                        hit[int(r["scene"]) - e.SCENE_SEED, int(r["sigma_t_cm"])] = int(r["success"])
        return np.array([[hit[k, s] for s in levels] for k in range(SCENES)], dtype=float)
    parts = lambda run: glob.glob(str(c.HERE / "eval_tune" / run / "part_*.csv"))
    b2 = known("B2", 20_000, [c.HERE / "eval_dev" / "all_rollouts.csv"])
    end = {"max5": known("B3_max5_const", 22_000, parts("B3_max5_const")), "max2": known("B3_max2_shrink", 25_000, parts("B3_max2_shrink"))}
    draws = np.random.default_rng(0)

    def text(x):
        x = 100 * x.mean(1)
        boot = x[draws.integers(len(x), size=(5000, len(x)))].mean(1)
        return f"{x.mean():.1f} ({np.percentile(boot, 2.5):.1f} to {np.percentile(boot, 97.5):.1f})"
    lines = [["model", "scenes", *levels, "average", "minus B2"]]

    def add(name, x, rows=slice(None)):
        lines.append([name, len(x[rows]), *(round(100 * v, 1) for v in x[rows].mean(0)), text(x[rows]), text(x[rows] - b2[rows])])
    add("B2 20k", b2)
    for partner, x in end.items():
        add(f"B3 {partner}", x)
    for name in t.COMBOS["mixes"]:
        if rates(done, name):
            add(name, table(name))
    first, second = slice(0, SCENES // 2), slice(SCENES // 2, SCENES)
    for kind, partner in (("weights", "max5"), ("weights", "max2"), ("actions", "max5")):
        names = {s: f"{kind}_{partner}_{s}" for s in t.SHARES}
        if not all(rates(done, n) for n in names.values()):
            continue
        by = {0: b2, **{s: table(n) for s, n in names.items()}, 100: end[partner]}
        pick = lambda rule: np.stack([by[rule[s]][:, i] for i, s in enumerate(levels)], axis=1)
        best, fixed = {s: max(by, key=lambda q: by[q][first, i].mean()) for i, s in enumerate(levels)}, max(by, key=lambda q: by[q][first].mean())
        add(f"B4 {kind} {partner}, fixed rule", pick(RULE))
        add(f"switch {partner}", pick({0: 0, 1: 0, 2: 0, 5: 100, 10: 100}))
        add(f"B4 {kind} {partner}, rule from the first half {tuple(best.values())}", pick(best), second)
        add(f"switch {partner}, second half", pick({0: 0, 1: 0, 2: 0, 5: 100, 10: 100}), second)
        add(f"one share for all errors, from the first half ({fixed}%)", by[fixed], second)
    with open(OUT / "summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(lines)
    for line in lines:
        print(" | ".join(map(str, line)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
        sys.stdout.flush()
        os._exit(0)
    elif sys.argv[1] == "summary":
        summary()
    else:
        run(*sys.argv[2:5])
