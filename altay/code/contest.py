"""Which B4 is best? Hasan's B4, our trained B4, and a blend of B2 and the B3 variants, on 400 scenes nobody has used.

python contest.py run WORKERS_PER_GPU      all rollouts on all GPUs, then the summary
python contest.py summary

Everything below is fixed before the results. All players see the same scenes, cameras and error directions.
  Winner of a pair: the higher average over the seven errors, if the 95% range of the difference (resampling scenes) excludes 0.
  Our trained B4 is the average of its three chosen epochs. Hasan's fine-tuned B4 exists at one epoch only."""
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import b3_common as c
import b3_eval as e
import tune_common as t

OUT, FILES = c.HERE / "eval_contest", c.HERE / "input" / "contest"
SCENES = 400
ERRORS = [(0, 0), (1, 1), (2, 2), (3, 3), (5, 5), (1, 4), (4, 1)]       # sigma: cm, degrees
e.OUT, e.SCENE_SEED, e.CAMERA_SEED, e.SCENES = OUT, 300_000, 4051, SCENES      # new scenes and cameras

B2, MAX2, MAX5 = "B2_seed_0_epoch_20000", "B3_max2_shrink_epoch_25000", "B3_max5_shrink_epoch_20000"


def size(cm, degrees):
    """One number for both errors. For B2, 1 degree hurts about as much as 1.5 cm. n cm + n degrees gives n."""
    return math.sqrt(degrees ** 2 + (cm / 1.5) ** 2) / math.sqrt(1 + 1 / 1.5 ** 2)


def recipe(cm, degrees):
    """The blend for this error: B2 up to size 1, max2 at 2, max5 from 5, and the two nearest models in between."""
    stops, x = [(1, B2), (2, MAX2), (5, MAX5)], round(size(cm, degrees), 6)
    if x <= 1:
        return {B2: 1.0}
    for (low, a), (high, b) in zip(stops, stops[1:]):
        if x <= high:
            share = (x - low) / (high - low)
            return {k: v for k, v in ((a, 1 - share), (b, share)) if v > 0}
    return {MAX5: 1.0}


# network -> (kind, {file: share}, sigma the network is told: 1 = the right one, 0 = none)
NETWORKS = {
    "b2": ("plain", {B2: 1}, 1),
    "b2_finder": ("finder", {B2: 1}, 1),
    "hasan": ("sigma as input", {"B4ft_seed_0_epoch_3000": 1}, 1),
    "hasan_zero": ("sigma as input", {"B4ft_seed_0_epoch_3000": 1}, 0),
    **{f"ours_{k}": ("sigma on map", {f"B4_max5_sigma_epoch_{k}000": 1}, 1) for k in (18, 19, 20)},
    **{f"ours_{k}_zero": ("sigma on map", {f"B4_max5_sigma_epoch_{k}000": 1}, 0) for k in (18, 19, 20)},
    "max5": ("plain", {MAX5: 1}, 1),
    "max2": ("plain", {MAX2: 1}, 1),
}
single = {B2: "b2", MAX2: "max2", MAX5: "max5"}
blend_plan = {}
for error in ERRORS:
    parts = recipe(*error)
    blend_plan[error] = single[next(iter(parts))] if len(parts) == 1 else "B4_blend_{}cm_{}deg".format(*error)
    if len(parts) > 1:
        NETWORKS[blend_plan[error]] = ("plain", parts, 1)
always = lambda network, clean=None: {x: clean if clean and x == (0, 0) else network for x in ERRORS}
PLAYERS = {     # player -> the network it uses at each error size
    "B2": always("b2"),
    "B2_pose_finder": always("b2_finder", "b2"),        # sigma = 0 leaves the pose unchanged
    "hasan_B4ft": always("hasan"),
    "hasan_B4ft_told_zero": always("hasan_zero", "hasan"),
    **{f"our_B4_{k}k": always(f"ours_{k}") for k in (18, 19, 20)},
    **{f"our_B4_{k}k_told_zero": always(f"ours_{k}_zero", f"ours_{k}") for k in (18, 19, 20)},
    "blend": blend_plan,
}
assert set(PLAYERS) == set(t.CONTEST)


def tasks():
    cells = dict.fromkeys((player[x], x) for player in PLAYERS.values() for x in ERRORS)
    order = list(NETWORKS)
    return [(network, 0, "dev", *x, e.SCENE_SEED + k) for network, x in sorted(cells, key=lambda y: (order.index(y[0]), y[1])) for k in range(SCENES)]


def ready(network):
    parts = NETWORKS[network][1]
    return FILES / f"{next(iter(parts))}.pt" if len(parts) == 1 else c.WEIGHTS / "B4_blend" / f"{network}.pt"


def blend():
    import torch
    for network, (_, parts, _) in NETWORKS.items():
        if len(parts) == 1 or ready(network).exists():
            continue
        data = {k: c.load_weights(FILES / f"{k}.pt") for k in parts}
        first = next(iter(data.values()))
        state = {k: v.clone() for k, v in first["model_state_dict"].items()}
        for d in data.values():
            assert d["model_state_dict"].keys() == state.keys()
            for key, value in first["dataset_stats"].items():
                assert torch.equal(torch.as_tensor(value), torch.as_tensor(d["dataset_stats"][key])), key
        for key, value in state.items():
            if value.is_floating_point():
                state[key] = sum(share * data[k]["model_state_dict"][key] for k, share in parts.items())
        path = ready(network)
        path.parent.mkdir(exist_ok=True)
        torch.save({"config": first["config"], "dataset_stats": first["dataset_stats"], "model_state_dict": state, "parts": parts}, path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
        print("blended", network, parts, flush=True)


def with_sigma(policy, kind, sigma):
    """The policy as the simulator loop calls it. sigma = (cm, degrees) that it is told."""
    import torch
    if kind == "sigma as input":        # Hasan's format: two more numbers after the robot state, divided by 5
        return lambda data: policy({**data, "qpos": torch.cat([data["qpos"], data["qpos"].new_tensor([sigma]) / 5.0], dim=1)})
    if kind == "sigma on map":
        return lambda data: policy({**data, "sigma": torch.tensor([sigma])})
    return policy


def worker(index, total):
    import contextlib
    import io
    import numpy as np
    import torch
    from eval import Evaluator
    from models.act import ACTPolicy
    from pose_finder import Finder, errors
    from sigma_act import SigmaACT

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    done, poses, env = e.done_rows(), e.cameras(), c.build_env()
    todo = [x for x in tasks()[index::total] if x not in done]
    pool, finder, loaded, now = {}, None, None, {}
    stamp = int(time.time())
    out, found = (open(OUT / f"{name}_{index}_{stamp}.csv", "w", newline="") for name in ("part", "poses"))
    writer, pose_writer = csv.writer(out), csv.writer(found)
    writer.writerow(e.FIELDS)
    pose_writer.writerow(["model", "sigma_t_cm", "sigma_r_deg", "scene", "cm_before", "degrees_before", "pixels_before", "cm_after", "degrees_after", "pixels_after"])
    for network, epoch, name, s_t, s_r, scene in todo:
        kind, _, told = NETWORKS[network]
        if loaded != network:
            data = c.load_weights(ready(network))
            args = c.args_from(data["config"], pose_files=["test_cameras.json"])
            shape = kind if kind.startswith("sigma") else "plain"
            if shape not in pool:
                pool[shape] = (SigmaACT if kind == "sigma on map" else ACTPolicy)(args).cuda().eval()
            policy = pool[shape]
            policy.load_state_dict(data["model_state_dict"])
            with contextlib.redirect_stdout(io.StringIO()):
                evaluator = Evaluator(env=env, norm_stats=data["dataset_stats"], dataset_path=str(c.DEMO_PATH), args=args)
            evaluator.camera_poses_by_name = poses
            to_tensor, draw = evaluator._image_to_tensor, evaluator._render_cam_image
            if kind == "finder" and finder is None:
                finder = Finder(FILES / "POSE_finder_epoch_36000.pt", float(np.asarray(evaluator.intrinsics)[0, 0]))

            def policy_input(image, pose):
                if now["used"] is None:         # the first image decides the pose for the whole episode
                    now["used"] = finder.correct(image, now["supplied"], now["sigma"]) if now["kind"] == "finder" else now["supplied"]
                return to_tensor(image, now["used"])

            def checked(pose):
                image = draw(pose)
                return image if c.usable(image) else draw(pose)
            evaluator._image_to_tensor, evaluator._render_cam_image = policy_input, checked
            loaded = network
        rng = np.random.default_rng([c.NOISE_SEED, scene])     # same error direction for every network and level
        z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
        now.update(kind=kind, supplied=c.perturb(poses[name][scene], s_t, s_r, z_t, z_r), sigma=(s_t, s_r), used=None)
        if c.render_fault():
            env.reset()
        started = time.time()
        act = with_sigma(policy, kind, (float(told * s_t), float(told * s_r)))
        with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
            _, success, steps = evaluator.evaluate(act, "", "", name, episode_num=scene)
        writer.writerow([network, epoch, name, s_t, s_r, scene, int(success), steps, round(time.time() - started, 2)])
        out.flush()
        if kind == "finder":
            truth = poses[name][scene]
            pose_writer.writerow([network, s_t, s_r, scene, *(round(float(x), 3) for p in ("supplied", "used") for x in errors(now[p], truth, finder.focal))])
            found.flush()


def cell(done, network, error):
    """0/1 for each scene, or None while rollouts are missing"""
    hits = [done.get((network, 0, "dev", *error, e.SCENE_SEED + k)) for k in range(SCENES)]
    return None if None in hits else hits


def report(shown):
    """Every finished player becomes one line on W&B: success against the size of the error."""
    done = e.done_rows()
    for player, plan in PLAYERS.items():
        cells = None if player in shown else {x: cell(done, plan[x], x) for x in ERRORS}
        if not cells or None in cells.values():
            continue
        shown.add(player)
        rate = {x: sum(hits) / SCENES for x, hits in cells.items()}
        mean, log = sum(rate.values()) / len(rate), f"B4_contest_{player}"
        if not t.finished(log):
            t.log(log, {"config": {"networks": {"{} cm + {} deg".format(*x): n for x, n in plan.items()}, "scenes": SCENES}})
            both = {"success_1cm_4deg": rate[1, 4], "success_4cm_1deg": rate[4, 1], "mean_of_7_errors": mean}
            for (cm, degrees), value in rate.items():
                if cm == degrees:
                    t.log(log, {"error_level": cm, "success": value, **both})
            t.log(log, {"finished": True})
        print(f"{time.strftime('%H:%M')} {player}: " + " ".join(f"{100 * x:.0f}%" for x in rate.values()) + f" mean {100 * mean:.1f}%", flush=True)


def summary():
    import numpy as np
    done, rng = e.done_rows(), np.random.default_rng(0)
    with open(OUT / "all_rollouts.csv", "w", newline="") as f:      # one row per attempt; the networks behind each player are in PLAYERS
        csv.writer(f).writerows([e.FIELDS[:7], *((*k, v) for k, v in sorted(done.items()))])
    draws = rng.integers(SCENES, size=(10_000, SCENES))
    x = {p: 100 * np.array([cell(done, plan[y], y) for y in ERRORS], dtype=float).T for p, plan in PLAYERS.items()}
    x["our_B4"] = np.mean([x[f"our_B4_{k}k"] for k in (18, 19, 20)], axis=0)
    x["our_B4_told_zero"] = np.mean([x[f"our_B4_{k}k_told_zero"] for k in (18, 19, 20)], axis=0)
    names = ["{} cm + {} deg".format(*y) for y in ERRORS]

    def text(v):
        low, high = np.percentile(v[draws].mean(1), [2.5, 97.5])
        return f"{v.mean():.1f} ({low:.1f} to {high:.1f})"
    lines = [["player", *names, "average", "minus B2"]]
    for p in sorted(x, key=lambda p: -x[p].mean()):
        lines.append([p, *x[p].mean(0).round(1), text(x[p].mean(1)), text((x[p] - x["B2"]).mean(1))])
    pairs = [("our_B4", "hasan_B4ft"), ("blend", "hasan_B4ft"), ("blend", "our_B4"),
             ("hasan_B4ft", "hasan_B4ft_told_zero"), ("our_B4", "our_B4_told_zero"),
             ("B2_pose_finder", "blend")]
    versus = [["first", "second", *(f"difference at {n}" for n in names), "difference of the averages", "result"]]
    for a, b in pairs:
        d = x[a] - x[b]
        low, high = np.percentile(d.mean(1)[draws].mean(1), [2.5, 97.5])
        versus.append([a, b, *(text(d[:, i]) for i in range(len(ERRORS))), text(d.mean(1)),
                       f"{a} is better" if low > 0 else f"{b} is better" if high < 0 else "no clear difference"])
    for name, table in (("summary", lines), ("pairs", versus)):
        with open(OUT / f"{name}.csv", "w", newline="") as f:
            csv.writer(f).writerows(table)
        for line in table:
            print(" | ".join(map(str, line)), flush=True)


def run(per_gpu):
    import torch
    OUT.mkdir(exist_ok=True)
    e.cameras()
    blend()
    gpus, shown = torch.cuda.device_count(), set()
    total = gpus * int(per_gpu)
    print(f"{len(tasks())} rollouts, {len(e.done_rows())} done, {gpus} GPUs x {per_gpu} workers", flush=True)
    for _ in range(3):              # crashed workers are restarted and skip finished rollouts
        jobs = [subprocess.Popen([sys.executable, "-u", __file__, "worker", str(i), str(total)],
                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i % gpus), "MUJOCO_EGL_DEVICE_ID": str(i % gpus)})
                for i in range(total)]
        while any(job.poll() is None for job in jobs):
            time.sleep(30)
            report(shown)
        if not any(job.returncode for job in jobs):
            break
        print(f"{sum(bool(job.returncode) for job in jobs)} workers failed", flush=True)
    report(shown)
    if set(tasks()) - set(e.done_rows()):
        raise SystemExit("some rollouts are missing")
    summary()
    print("ALL FINISHED", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
        sys.stdout.flush()
        os._exit(0)
    elif sys.argv[1] == "summary":
        summary()
    else:
        run(sys.argv[2])
