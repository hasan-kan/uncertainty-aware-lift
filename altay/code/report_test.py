"""The final test for the report: all models, three seeds, on 300 scenes and cameras that nobody has used.

python report_test.py prepare                 checks all files, draws the cameras, writes settings.json
python report_test.py calibrate SEED          pose finder SEED: how well it estimates the size of the error, and the factors a (proposal, section 4)
python report_test.py run GROUP WORKERS       GROUP = policies (needs no pose finder) or finder
python report_test.py media                   pictures of a few attempts, for figures and videos
python report_test.py summary                 all tables; needs only numpy, so it also runs on the PC

Everything here is fixed before the results. Every row sees the same scenes, cameras and error directions."""
import csv
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import b3_common as c

OUT, FILES = c.HERE / "eval_report", c.HERE / "input" / "report"
SCENES, SCENE_SEED, CAMERA_SEED, SEEDS = 300, 500_000, 6111, (0, 1, 2)
ERRORS = [(0, 0), (.5, 1), (1, 2), (2, 5), (5, 10)]                 # the proposal's table: sigma per axis in cm, degrees
NAMES = ["accurate", "small", "moderate", "large", "beyond training"]
ALL, WRONG = (0, 1, 2, 3, 4), (1, 2, 3, 4)
EPOCHS = {"B1": (18_000, 19_000, 20_000), "B2": (18_000, 19_000, 20_000),           # the last three
          "B3": (1000, 2000, 3000), "B4": (1000, 2000, 3000)}                       # best three on the development scenes
RUN = {"B3": "B3ft_altay", "B4": "B4ft_altay"}
# row -> (network, pose it is given, sigma it is told as a multiple of the true one or "estimated", errors, group)
ROWS = {
    "B1": ("B1", "supplied", None, (0,), "policies"),               # never sees the pose, so one condition is enough
    "B2": ("B2", "supplied", None, ALL, "policies"),
    "B3": ("B3", "supplied", None, ALL, "policies"),
    "B4_given": ("B4", "supplied", 1.0, ALL, "policies"),
    "B4_told_half": ("B4", "supplied", 0.5, WRONG, "policies"),
    "B4_told_double": ("B4", "supplied", 2.0, WRONG, "policies"),
    "B2_pose_finder": ("B2", "found", None, ALL, "finder"),         # is not told sigma
    "B4_estimated": ("B4", "supplied", "estimated", ALL, "finder"),
    "B2_pose_finder_told_sigma": ("B2", "found with sigma", None, WRONG, "finder"),     # sigma = 0 would be B2 itself
}
PAIRS = [("B2", "B1"), ("B3", "B2"), ("B3", "B1"), ("B4_given", "B3"), ("B4_estimated", "B3"), ("B4_estimated", "B4_given"),
         ("B4_told_half", "B4_given"), ("B4_told_double", "B4_given"), ("B2_pose_finder", "B2"), ("B2_pose_finder", "B3"),
         ("B2_pose_finder", "B4_given"), ("B2_pose_finder_told_sigma", "B2_pose_finder")]
FIELDS = ["row", "seed", "epoch", "error", "scene", "success", "first_success_step", "cube_raised_cm", "closest_cm", "steps", "sec"]
POSES = ["row", "seed", "epoch", "error", "scene", "true_cm", "true_deg", "estimated_cm", "estimated_deg", "left_cm", "left_deg",
         "told_cm", "told_deg", "finder_ms"]


def weights(network, seed, epoch):
    return FILES / f"{RUN.get(network, network)}_seed_{seed}_epoch_{epoch}.pt"


def finder_file(seed):
    return FILES / f"POSE_finder_seed_{seed}.pt"


def tasks(group):
    """Sorted by importance and by network, so that a stopped job has the main rows first and workers rarely change networks."""
    return [(row, s, e, x, SCENE_SEED + k) for row, (net, _, _, errors, g) in ROWS.items() if g == group
            for s in SEEDS for e in EPOCHS[net] for x in errors for k in range(SCENES)]


def read(kind):
    rows = {}
    for path in glob.glob(str(OUT / f"{kind}_*.csv")):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r[(FIELDS if kind == "part" else POSES)[-1]]:            # a line cut off by a crash has no last field
                    rows[r["row"], int(r["seed"]), int(r["epoch"]), int(r["error"]), int(r["scene"])] = r
    return rows


def cameras():
    import numpy as np
    return np.array(json.loads((OUT / "cameras.json").read_text())["poses"]).reshape(-1, 4, 4)


def prepare():
    import numpy as np
    import torch
    from cam_utils import generate_camera_poses
    leftovers()
    OUT.mkdir(exist_ok=True)
    if not (OUT / "cameras.json").exists():
        generate_camera_poses(num_cameras=SCENES, azimuth_range=180, output_file=str(OUT / "cameras.json"), seed=CAMERA_SEED)
    new = cameras()
    assert new.shape == (SCENES, 4, 4)
    for path in [c.HERE / "eval_dev" / "dev_cameras.json", c.HERE / "eval_contest" / "dev_cameras.json",
                 c.POLICY_DIR / "camera_poses" / "train_cameras.json", c.POLICY_DIR / "camera_poses" / "test_cameras.json"]:
        old = np.array(json.loads(path.read_text())["poses"]).reshape(-1, 4, 4)
        assert np.abs(new[:, None, :3, 3] - old[None, :, :3, 3]).max(-1).min() > 1e-6, f"camera already used in {path}"
    md5 = {}
    for network, epochs in EPOCHS.items():
        for seed in SEEDS:
            for epoch in epochs:
                path = weights(network, seed, epoch)
                data = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
                assert int(data["epoch"]) == epoch, path
                assert bool(data["config"]["use_plucker"]) == (network != "B1"), path
                assert int(data["config"]["obs_dim"]) == (9 if network == "B4" else 7), path
                if "seed" in data:
                    assert int(data["seed"]) == seed, path
                if "variant" in data:
                    assert data["variant"] in (network, f"{network}_seed_{seed}", f"{RUN.get(network)}_seed_{seed}"), (path, data["variant"])
                md5[path.name] = hashlib.md5(path.read_bytes()).hexdigest()
    assert len(set(md5.values())) == len(md5) == 36, "two files are the same model"
    from importlib.metadata import distributions
    packages = sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions()})
    code = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(c.HERE.glob("*.py"))}
    (OUT / "settings.json").write_text(json.dumps({
        "scenes": SCENES, "scene_seed": SCENE_SEED, "camera_seed": CAMERA_SEED, "noise_seed": c.NOISE_SEED, "max_steps": 150,
        "errors_cm_deg": ERRORS, "epochs": EPOCHS, "rows": ROWS, "pairs": PAIRS, "models_md5": md5, "code_md5": code,
        "reference_commit": "e0647105", "packages": packages, "renderer": c.renderer_env()}, indent=1))
    print(f"36 models are correct; {sum(len(tasks(g)) for g in ('policies', 'finder'))} attempts planned", flush=True)


# ------------------------------------------------------------------ one attempt
class Simulator:
    """Runs one attempt of any row, with the evaluation loop of the reference code."""

    def __init__(self):
        import torch
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32 = False
        self.env, self.poses = c.build_env(), cameras()
        self.networks, self.finders, self.loaded, self.now, self.factors = {}, {}, {}, {}, {}
        step = self.env.step

        def watched(action):            # follows the cube and the gripper, for the analysis of failures
            env, now = self.env, self.now
            if now["count"] == 0:
                now["start"] = float(env.sim.data.body_xpos[env.cube_body_id][2])
            out = step(action)
            cube = env.sim.data.body_xpos[env.cube_body_id]
            hand = env.sim.data.site_xpos[env.sim.model.site_name2id("gripper0_right_grip_site")]
            now["count"] += 1
            now["raised"] = max(now["raised"], 100 * (float(cube[2]) - now["start"]))
            now["closest"] = min(now["closest"], 100 * math.dist(cube, hand))
            if out[1] == 1 and now["first"] is None:
                now["first"] = now["count"]
            if now["film"] is not None and now["count"] % 3 == 0:
                now["film"].append(self.draw(now["truth"]))
            return out
        self.env.step = watched

    def policy(self, network, seed, epoch):
        import contextlib
        import io
        from eval import Evaluator
        from models.act import ACTPolicy
        from sigma_input import InputSigmaACT
        if self.loaded.get(network) != (seed, epoch):
            data = c.load_weights(weights(network, seed, epoch))
            args = c.args_from(data["config"], pose_files=["test_cameras.json"])
            if network not in self.networks:
                self.networks[network] = (InputSigmaACT if network == "B4" else ACTPolicy)(args).cuda().eval()
            self.networks[network].load_state_dict(data["model_state_dict"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.evaluator = Evaluator(env=self.env, norm_stats=data["dataset_stats"], dataset_path=str(c.DEMO_PATH), args=args)
            self.evaluator.camera_poses_by_name = {"new": {SCENE_SEED + k: p for k, p in enumerate(self.poses)}}
            to_tensor, draw = self.evaluator._image_to_tensor, self.evaluator._render_cam_image

            def checked(pose):
                image = draw(pose)
                return image if c.usable(image) else draw(pose)

            def policy_input(image, pose):
                now = self.now
                if now["used"] is None:         # the first image decides for the whole attempt
                    self.first_image(image)
                return to_tensor(image, now["used"])
            self.draw = checked
            self.evaluator._render_cam_image, self.evaluator._image_to_tensor = checked, policy_input
            self.loaded = {network: (seed, epoch)}
        return self.networks[network]

    def finder(self, seed):
        import numpy as np
        from pose_finder import Finder
        if seed not in self.finders:
            self.finders = {seed: Finder(finder_file(seed), float(np.asarray(self.evaluator.intrinsics)[0, 0]))}
            self.factors[seed] = json.loads((OUT / f"calibration_seed_{seed}.json").read_text())["factors"]
        return self.finders[seed]

    def first_image(self, image):
        """Decides the pose for the ray map and the sigma that is told."""
        from pose_finder import errors
        now = self.now
        now["used"], now["told"] = now["supplied"], (0.0, 0.0)
        if isinstance(now["sigma"], float):
            now["told"] = tuple(now["sigma"] * x for x in now["true_sigma"])
        if now["pose"] != "supplied" or now["sigma"] == "estimated":
            finder, started = self.finder(now["seed"]), time.time()
            found = finder.correct(image, now["supplied"], now["true_sigma"] if now["pose"] == "found with sigma" else None)
            now["ms"] = 1000 * (time.time() - started)
            now["estimate"] = errors(found, now["supplied"], finder.focal)[:2]
            now["left"] = errors(found, now["truth"], finder.focal)[:2]
            if now["pose"] != "supplied":
                now["used"] = found
            else:
                now["told"] = tuple(a * x for a, x in zip(self.factors[now["seed"]], now["estimate"]))
        now["image"] = image

    def attempt(self, row, seed, epoch, error, scene, film=False):
        import contextlib
        import io
        import numpy as np
        import torch
        network, pose, sigma, _, _ = ROWS[row]
        act = self.policy(network, seed, epoch)
        rng = np.random.default_rng([c.NOISE_SEED, scene])      # same error direction for every row and size
        z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
        truth = self.poses[scene - SCENE_SEED]
        self.now = now = dict(seed=seed, pose=pose, sigma=sigma, truth=truth, true_sigma=tuple(map(float, ERRORS[error])), used=None,
                              supplied=c.perturb(truth, *ERRORS[error], z_t, z_r), count=0, raised=0.0, closest=math.inf, first=None,
                              film=[] if film else None, ms=None, estimate=None, left=None)
        if c.render_fault():
            self.env.reset()
        told = (lambda data: act({**data, "sigma": torch.tensor([now["told"]])})) if network == "B4" else act
        started = time.time()
        with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
            _, success, steps = self.evaluator.evaluate(told, "", "", "new", episode_num=scene)
        assert (now["first"] is not None) == bool(success)
        result = [row, seed, epoch, error, scene, int(success), now["first"] or 0, round(now["raised"], 2), round(now["closest"], 2), steps,
                  round(time.time() - started, 2)]
        if now["ms"] is None:
            return result, None
        from pose_finder import errors
        size = errors(now["supplied"], truth, self.finder(seed).focal)[:2]
        return result, [row, seed, epoch, error, scene, *(round(float(x), 4) for x in (*size, *now["estimate"], *now["left"], *now["told"])),
                        round(now["ms"], 1)]


def worker(index, total, group):
    done, sim, stamp = read("part"), Simulator(), int(time.time())
    todo = [x for x in tasks(group)[index::total] if x not in done]
    with open(OUT / f"part_{group}_{index}_{stamp}.csv", "w", newline="") as a, open(OUT / f"poses_{group}_{index}_{stamp}.csv", "w", newline="") as b:
        rows, poses = csv.writer(a), csv.writer(b)
        rows.writerow(FIELDS)
        poses.writerow(POSES)
        for n, task in enumerate(todo):
            result, pose = sim.attempt(*task)
            if pose:
                poses.writerow(pose)
                b.flush()
            rows.writerow(result)
            a.flush()
            if index == 0 and n % 50 == 0:
                print(f"{time.strftime('%H:%M')} {group}: {n + 1}/{len(todo)} attempts of worker 0, {result[-1]} s for this one", flush=True)


def run(group, workers):
    total, wanted = int(workers), set(tasks(group))
    if not wanted - set(read("part")):
        print(f"{group}: all {len(wanted)} attempts were already done", flush=True)
        sys.exit(0)
    start = lambda numbers: [subprocess.Popen([sys.executable, "-u", __file__, "worker", str(i), str(total), group]) for i in numbers]
    half = total if group == "finder" else 0        # these tests get a second group of workers when the GPU is free
    total += half
    for turn in range(4):           # crashed workers are restarted and skip finished attempts
        jobs = start(range(half or total))
        if half:
            others = set(tasks("policies"))
            while any(job.poll() is None for job in jobs) and others - set(read("part")):
                time.sleep(60)
            time.sleep(60)          # the other tests' workers have left the GPU memory by then
            print(f"{time.strftime('%H:%M')} {group}: {half} more workers", flush=True)
            jobs += start(range(half, total))
        failed = sum(bool(job.wait()) for job in jobs)
        if not failed:
            break
        print(f"{group}: {failed} of {total} workers crashed in round {turn + 1}", flush=True)
    missing = len(wanted - set(read("part")))
    print(f"{time.strftime('%H:%M')} {group}: " + (f"{missing} ATTEMPTS ARE MISSING" if missing else f"all {len(wanted)} attempts done"), flush=True)
    sys.exit(1 if missing else 0)


# ------------------------------------------------------------------ can we estimate the size of the error? (question 4)
def fit(rows):
    """Factor a with sigma = a * estimate (least squares through 0). rows: (sigma, estimate)"""
    return sum(s * e for s, e in rows) / sum(e * e for _, e in rows)


def development_cameras():
    import numpy as np
    return np.array(json.loads((c.HERE / "eval_dev" / "dev_cameras.json").read_text())["poses"]).reshape(-1, 4, 4)


def first_view(k, keep={}):
    """The first picture of development scene k, and the focal length. A few cameras see only the white table; such pictures stay, as in the tests."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    if not keep:
        keep.update(env=c.build_env(), poses=development_cameras())
    env, truth = keep["env"], keep["poses"][k]
    np.random.seed(100_000 + k)
    env.reset()
    cam = env.sim.model.camera_name2id("agentview")
    env.sim.model.cam_pos[cam] = truth[:3, 3]
    x, y, z, w = Rotation.from_matrix(truth[:3, :3]).as_quat()
    env.sim.model.cam_quat[cam] = [w, x, y, z]
    env.sim.forward()
    draw = lambda: np.flipud(env.sim.render(camera_name="agentview", height=256, width=256, depth=False)).copy()
    image = draw()
    return image if c.usable(image) else draw(), 256 / (2 * math.tan(math.radians(env.sim.model.cam_fovy[cam]) / 2))


def calibrate(seed, scenes=400, processes=10):
    """400 episodes of the development scenes with the training noise of B3 and B4. The final test scenes are not touched."""
    import multiprocessing
    import numpy as np
    seed = int(seed)
    target = OUT / f"calibration_seed_{seed}.json"
    if target.exists():
        return
    old = development_cameras()[:scenes]
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        views = pool.map(first_view, range(len(old)), chunksize=5)
    images, focal = np.stack([v[0] for v in views]), views[0][1]
    white = sum(not c.usable(x) for x in images)
    if white > len(old) // 20:
        raise SystemExit(f"{white} of {len(old)} pictures are blank")
    if seed == 1 and not (OUT / "calibration_seed_0.json").exists():        # its own turn crashed on a white picture (26 December)
        fit_factors(0, old, images, focal)
    fit_factors(seed, old, images, focal)
    if all((OUT / f"calibration_seed_{s}.json").exists() for s in SEEDS):
        try:
            os.mkdir(OUT / "finder_tests_started")          # only the last calibration does this
        except FileExistsError:
            return
        run("finder", 24)


def fit_factors(seed, old, images, focal):
    import numpy as np
    from pose_finder import Finder, errors
    target, finder, rows = OUT / f"calibration_seed_{seed}.json", Finder(finder_file(seed), focal), []
    for k, (truth, image) in enumerate(zip(old, images)):
        s_t, s_r, z_t, z_r = c.draw_noise(100_000, k, 5.0)          # 100,000 = noise at full strength, as in last_common.py
        supplied = c.perturb(truth, s_t, s_r, z_t, z_r)
        found = finder.correct(image, supplied, None)
        rows.append([k, s_t, s_r, *errors(supplied, truth, finder.focal)[:2], *errors(found, supplied, finder.focal)[:2],
                     *errors(found, truth, finder.focal)[:2]])
    with open(OUT / f"calibration_seed_{seed}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["scene", "sigma_cm", "sigma_deg", "true_cm", "true_deg", "estimated_cm", "estimated_deg", "left_cm", "left_deg"], *rows])
    left = float(np.median([r[7] for r in rows]))
    print(f"pose finder {seed}: {left:.1f} cm and {np.median([r[8] for r in rows]):.1f} degrees left (median of {len(rows)} development scenes)", flush=True)
    if left > 5:            # the first pose finder left 2.3 cm on the same cameras
        raise SystemExit("this pose finder or its pictures are wrong")
    factors, report = [], {}
    for name, s, e in (("cm", 1, 5), ("deg", 2, 6)):
        pairs = [(r[s], r[e]) for r in rows]
        folds = [[p for i, p in enumerate(pairs) if i % 5 == j] for j in range(5)]
        miss = {"fitted factor": [], "divided by 1.6": [], "constant": []}
        for j, held in enumerate(folds):
            rest = [p for i, fold in enumerate(folds) if i != j for p in fold]
            a, mean = fit(rest), sum(p[0] for p in rest) / len(rest)
            for sigma, estimate in held:
                for how, guess in (("fitted factor", a * estimate), ("divided by 1.6", estimate / 1.6), ("constant", mean)):
                    miss[how].append((guess - sigma) ** 2)
        factors.append(fit(pairs))
        report[name] = {how: math.sqrt(sum(v) / len(v)) for how, v in miss.items()}
    target.write_text(json.dumps({"factors": factors, "rmse_of_sigma_out_of_fold": report}, indent=1))
    print(f"pose finder {seed}: factors {factors}, out-of-fold error of sigma {report}", flush=True)


def leftovers():
    """Waits for pose finder trainings and calibrations that an earlier round of the job left running."""
    clear = 0
    while clear < 5:
        busy = False
        for path in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                with open(path, "rb") as f:
                    line = f.read().replace(b"\0", b" ").decode(errors="ignore")
            except OSError:
                continue
            busy |= "pose_finder.py 28" in line or "report_test.py calibrate" in line
        clear = 0 if busy else clear + 1
        time.sleep(10)


# ------------------------------------------------------------------ pictures for figures and videos
def media():
    """8 scenes, seed 0, middle epoch. One zip of JPEGs per attempt: every third step, the true camera. first.npz: input of the first step."""
    import io as memory
    import zipfile
    import numpy as np
    from PIL import Image
    if any(set(tasks(group)) - set(read("part")) for group in ("policies", "finder")):
        raise SystemExit("no pictures yet: the tests are not complete")
    folder, sim, results = OUT / "media", Simulator(), []
    folder.mkdir(exist_ok=True)
    for row in ("B1", "B2", "B3", "B4_given", "B2_pose_finder"):
        for error in ((0,) if row == "B1" else (0, 3, 4)):
            for scene in range(SCENE_SEED, SCENE_SEED + 8):
                result, _ = sim.attempt(row, 0, EPOCHS[ROWS[row][0]][1], error, scene, film=True)
                now, name = sim.now, f"{row}_error_{error}_scene_{scene - SCENE_SEED}"
                results.append([name, *result])
                with zipfile.ZipFile(folder / f"{name}.zip", "w") as z:
                    for i, image in enumerate([now["image"], *now["film"]]):
                        data = memory.BytesIO()
                        Image.fromarray(image).save(data, "JPEG", quality=92)
                        z.writestr(f"{i:03d}.jpg", data.getvalue())
                np.savez_compressed(folder / f"{name}_first.npz", image=now["image"], truth=now["truth"], supplied=now["supplied"], used=now["used"])
    with open(folder / "results.csv", "w", newline="") as f:
        csv.writer(f).writerows([["name", *FIELDS], *results])
    print(f"{len(results)} filmed attempts", flush=True)


# ------------------------------------------------------------------ tables
def table(rows, row, field="success"):
    """scenes x errors x seeds x epochs. B1 does not see the pose, so its one condition stands for all."""
    import numpy as np
    net, _, _, errors, _ = ROWS[row]
    x = np.full((SCENES, len(ERRORS), len(SEEDS), 3), np.nan)
    for i in range(len(ERRORS)):
        source = 0 if row == "B1" else i
        if source in errors:
            for s in SEEDS:
                for j, epoch in enumerate(EPOCHS[net]):
                    x[:, i, s, j] = [float(rows[row, s, epoch, source, SCENE_SEED + k][field]) for k in range(SCENES)]
        elif i == 0 and row in ("B4_told_half", "B4_told_double"):       # half or double of 0 is 0
            x[:, 0] = table(rows, "B4_given", field)[:, 0]
        elif i == 0 and row == "B2_pose_finder_told_sigma":              # a known error of 0 leaves the pose unchanged
            x[:, 0] = table(rows, "B2", field)[:, 0]
    return x


def save(name, lines):
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows(lines)
    print(f"\n{name}", *(" | ".join(map(str, line)) for line in lines), sep="\n", flush=True)


def summary():
    import numpy as np
    rows, found = read("part"), read("poses")
    missing = {g: len(set(tasks(g)) - set(rows)) for g in ("policies", "finder")}
    print("missing attempts:", missing, flush=True)
    present = [r for r in ROWS if not missing[ROWS[r][4]] and not (r == "B2_pose_finder_told_sigma" and missing["policies"])]
    draws = np.random.default_rng(0).integers(SCENES, size=(10_000, SCENES))

    def text(v):            # v: one number per scene. The range resamples scenes.
        low, high = np.percentile(v[draws].mean(1), [2.5, 97.5])
        return f"{v.mean():.1f} ({low:.1f} to {high:.1f})"
    x = {r: 100 * table(rows, r) for r in present}
    heads = [f"{n}: {a} cm + {b} deg" for n, (a, b) in zip(NAMES, ERRORS)]
    groups = [*((h, [i]) for i, h in enumerate(heads)), ("average of the first four", [0, 1, 2, 3]), ("average of all five", [0, 1, 2, 3, 4])]
    with open(OUT / "all_attempts.csv", "w", newline="") as f:
        csv.writer(f).writerows([FIELDS, *([r[k] for k in FIELDS] for _, r in sorted(rows.items()))])
    with open(OUT / "all_poses.csv", "w", newline="") as f:
        csv.writer(f).writerows([POSES, *([r[k] for k in POSES] for _, r in sorted(found.items()))])
    epochs = {r: " ".join(map(str, EPOCHS[ROWS[r][0]])) for r in present}
    save("success", [["row", "epochs (averaged)", "condition", "mean", "sd over seeds", "seed 0", "seed 1", "seed 2", "mean (95% range, scenes)"],
                     *([r, epochs[r], name, round(v.mean(), 1), round(float(np.std(v.mean((0, 1, 3)), ddof=1)), 1), *v.mean((0, 1, 3)).round(1),
                        text(v.mean((1, 2, 3)))] for r in present for name, pick in groups for v in [x[r][:, pick]])])
    save("success_by_epoch", [["row", "epoch", *heads], *([r, e, *x[r][:, :, :, j].mean((0, 2)).round(1)] for r in present
                                                          for j, e in enumerate(EPOCHS[ROWS[r][0]]))])
    save("differences", [["first", "minus", "condition", "difference (95% range, scenes)", "seed 0", "seed 1", "seed 2", "clear"],
                         *([a, b, name, text(d.mean((1, 2, 3))), *d.mean((0, 1, 3)).round(1),
                            "yes" if np.prod(np.percentile(d.mean((1, 2, 3))[draws].mean(1), [2.5, 97.5])) > 0 else "no"]
                           for a, b in PAIRS if a in x and b in x for name, pick in groups for d in [x[a][:, pick] - x[b][:, pick]])])
    lines = [["row", "condition", "reached the cube (within 3 cm)", "raised it at least 1 cm", "success", "median step of success"]]
    for r in present:
        close, up, first = (table(rows, r, k) for k in ("closest_cm", "cube_raised_cm", "first_success_step"))
        for i, name in enumerate(heads[:1] if r == "B1" else heads):
            ok = x[r][:, i] > 0
            lines.append([r, name, round(100 * (close[:, i] <= 3).mean(), 1), round(100 * (up[:, i] >= 1).mean(), 1), round(100 * ok.mean(), 1),
                          float(np.median(first[:, i][ok])) if ok.any() else ""])
    save("where_attempts_fail", lines)
    if "B2_pose_finder" not in x:
        return
    # question 4: the finder's own accuracy; one entry per seed, error and scene (the epochs of B2 see the same first image)
    rank = lambda v: np.unique(v, return_inverse=True)[1].astype(float)          # ties are rare: these are measured numbers
    typical, lines = {}, [["condition", "unit", "size of the error (median)", "left after correction (median)", "left (mean)",
                           "mean absolute error of the estimated size", "same for a constant guess", "Pearson", "Spearman"]]
    for unit in ("cm", "deg"):
        for s in SEEDS:         # the constant guess: the median error under the training noise
            with open(OUT / f"calibration_seed_{s}.csv", newline="") as f:
                typical[unit, s] = float(np.median([float(r[f"true_{unit}"]) for r in csv.DictReader(f)]))
        entries = [r for (row, _, epoch, _, _), r in found.items() if row == "B2_pose_finder" and epoch == EPOCHS["B2"][0]]
        for i in (*range(len(ERRORS)), None):
            v = np.array([[float(r[f"{k}_{unit}"]) for k in ("true", "estimated", "left")] + [typical[unit, int(r["seed"])]]
                          for r in entries if i is None or int(r["error"]) == i])
            same = min(v[:, 0].std(), v[:, 1].std()) < 1e-9
            lines.append([heads[i] if i is not None else "all five together", unit, *np.median(v[:, [0, 2]], axis=0).round(2), v[:, 2].mean().round(2),
                          np.abs(v[:, 1] - v[:, 0]).mean().round(2), np.abs(v[:, 3] - v[:, 0]).mean().round(2),
                          *(["", ""] if same else (round(np.corrcoef(f(v[:, 0]), f(v[:, 1]))[0, 1], 2) for f in (lambda q: q, rank)))])
    save("pose_finder_accuracy", lines)
    lines = [["pose finder seed", "unit", "factor a", "error of sigma: fitted factor", "divided by 1.6", "constant"]]
    for s in SEEDS:
        data = json.loads((OUT / f"calibration_seed_{s}.json").read_text())
        for i, unit in enumerate(("cm", "deg")):
            lines.append([s, unit, round(data["factors"][i], 3), *(round(v, 2) for v in data["rmse_of_sigma_out_of_fold"][unit].values())])
    save("sigma_from_estimate", lines)


if __name__ == "__main__":
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "worker":
        worker(int(rest[0]), int(rest[1]), rest[2])
    else:
        {"prepare": prepare, "calibrate": calibrate, "run": run, "leftovers": leftovers, "media": media, "summary": summary}[what](*rest)
    sys.stdout.flush()
    os._exit(0)
