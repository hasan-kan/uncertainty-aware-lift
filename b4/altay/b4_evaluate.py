"""Evaluate B4 and B4ft checkpoints with the team's held-out camera tests."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import campose_b4 as b4


EPOCHS = (18_000, 19_000, 20_000)
LEVELS = (0.5, 1, 2, 5, 10)
CONDITIONS = (
    ("clean", 0, 0),
    *((f"rot_{level:g}deg", 0, level) for level in LEVELS),
    *((f"trans_{level:g}cm", level, 0) for level in LEVELS),
)
MAP_CONTROLS = (("wrong_cam", 0, 0), ("zero_map", 0, 0))
FIELDS = (
    "variant", "epoch", "condition", "sigma_t_cm", "sigma_r_deg", "episode", "success",
    "err_t_cm", "err_r_deg", "steps", "sec",
)


def rollout_pose(poses, episode, condition, sigmas):
    import numpy as np

    true = poses[episode]
    if condition == "zero_map":
        # The reference evaluator produces six zero Plücker channels for a missing pose.
        return None, float("nan"), float("nan")
    if condition == "wrong_cam":
        from scipy.spatial.transform import Rotation

        true = np.asarray(true)
        other = np.asarray(poses[(episode + 50) % len(poses)])
        translation = np.linalg.norm(other[:3, 3] - true[:3, 3]) * 100
        rotation = np.rad2deg(Rotation.from_matrix(true[:3, :3].T @ other[:3, :3]).magnitude())
        return other, translation, rotation

    sigma_t, sigma_r = sigmas
    rng = np.random.default_rng([1234, episode])
    z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
    # B3ft applies translation in world axes and rotation in camera axes.
    pose = b4.perturb_camera(true, np.eye(3), sigmas, z_t, z_r)
    return pose, np.linalg.norm(z_t) * sigma_t, np.linalg.norm(z_r) * sigma_r


def evaluate(cfg, epochs, conditions, episodes, output, checkpoint_dir=None, lock_path=None):
    import torch
    from colab_b4_rgb_recovery import raw_rgb_is_usable
    from eval import Evaluator
    from models.act import ACTPolicy
    from utils import set_seed

    class B4Evaluator(Evaluator):
        def _image_to_tensor(self, cam_img, true_pose):
            if not raw_rgb_is_usable(cam_img):
                cam_img = self._render_cam_image(true_pose)
                if not raw_rgb_is_usable(cam_img):
                    raise RuntimeError(f"Unusable RGB in {self.rollout_label} after same-camera retry.")
            return super()._image_to_tensor(cam_img, self.supplied_pose)

    args = b4.args_for(cfg)
    args.pose_files = ["test_cameras.json"]
    args.eval_max_steps = 150
    variant = "B4ft" if "init_b2_sha256" in cfg else "B4"
    if args.seed:
        variant = f"{variant}_s{args.seed}"
    checkpoint_dir = b4.HERE if checkpoint_dir is None else checkpoint_dir
    checkpoints = {epoch: checkpoint_dir / f"epoch_{epoch}.pt" for epoch in epochs}
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / ".eval.lock" if lock_path is None else lock_path
    with lock_path.open("a") as lock, (output / "noise_test_results.csv").open("a+", newline="") as results:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results.seek(0)
        reader = csv.DictReader(results)
        header = reader.fieldnames
        if header is not None and header != list(FIELDS):
            raise ValueError(f"Unexpected CSV columns in {results.name}")
        completed = {}
        for row in reader:
            if row["variant"] != variant:
                raise ValueError(f"{results.name} contains another variant. Choose a separate --output-dir.")
            completed[(int(row["epoch"]), row["condition"], int(row["episode"]))] = int(row["success"])
        results.seek(0, os.SEEK_END)
        writer = csv.writer(results)
        if header is None:
            writer.writerow(FIELDS)
            results.flush()

        summary = []
        set_seed(args.seed)
        env = b4.build_env(args)
        try:
            policy = ACTPolicy(args).cuda().eval()
            for epoch, checkpoint_path in checkpoints.items():
                checkpoint = b4.read_checkpoint(checkpoint_path, cfg)
                if (checkpoint["epoch"], checkpoint["updates"]) != (epoch, 3 * epoch):
                    raise ValueError(f"Unexpected epoch or update count in epoch_{epoch}.pt")
                policy.load_state_dict(checkpoint["model"])
                evaluator = B4Evaluator(env, checkpoint["stats"], args.dataset_path, args)
                del checkpoint
                poses = evaluator.camera_poses_by_name["test_cameras"]
                if len(poses) < episodes:
                    raise ValueError(f"Requested {episodes} episodes with only {len(poses)} held-out cameras.")

                for name, sigma_t, sigma_r in conditions:
                    sigmas = [[sigma_t, sigma_r]]

                    def act(data):
                        actions = policy(b4.model_input(data, sigmas))
                        if not torch.isfinite(actions).all().item():
                            raise RuntimeError(f"Nonfinite B4 actions in {evaluator.rollout_label}.")
                        return actions

                    for episode in range(episodes):
                        key = (epoch, name, episode)
                        if key in completed:
                            continue
                        evaluator.rollout_label = f"epoch {epoch}, {name}, episode {episode}"
                        evaluator.supplied_pose, err_t, err_r = rollout_pose(poses, episode, name, sigmas[0])
                        started = time.monotonic()
                        with torch.inference_mode():
                            _, success, steps = evaluator.evaluate(
                                act, str(output), f"ep{episode}", "test_cameras", episode_num=episode,
                            )
                        writer.writerow((
                            variant, epoch, name, sigma_t, sigma_r, episode, int(success),
                            round(err_t, 4), round(err_r, 4),
                            steps, round(time.monotonic() - started, 2),
                        ))
                        results.flush()
                        completed[key] = int(success)

                    successes = sum(completed[(epoch, name, episode)] for episode in range(episodes))
                    summary.append((variant, epoch, name, sigma_t, sigma_r, successes, episodes, successes / episodes))
                    print(f"{variant} {epoch} {name}: {successes}/{episodes} Lift successes", flush=True)
        finally:
            env.close()

        temporary = output / "noise_test_summary.part"
        with temporary.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow((*FIELDS[:5], "success_count", "rollouts", "success_rate"))
            writer.writerows(summary)
        temporary.replace(output / "noise_test_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run three episodes in three conditions; default to the last snapshot.")
    parser.add_argument("--epochs", nargs="+", type=int)
    parser.add_argument("--map-controls", action="store_true", help="Include wrong-camera and zero-map conditions.")
    parser.add_argument("--checkpoint-dir", type=Path, default=b4.HERE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lock-path", type=Path)
    options = parser.parse_args()
    cfg = json.loads((b4.HERE / "b4_config.json").read_text())
    snapshots = tuple(cfg.get("snapshot_epochs", EPOCHS))
    epochs = tuple(options.epochs) if options.epochs else snapshots[-1:] if options.pilot else snapshots
    if any(epoch not in snapshots for epoch in epochs):
        parser.error(f"--epochs must select from the configured snapshot epochs: {snapshots}")
    if options.pilot:
        pilot_conditions = MAP_CONTROLS if options.map_controls else (CONDITIONS[5], CONDITIONS[-1])
        conditions = (CONDITIONS[0], *pilot_conditions)
    else:
        conditions = (*CONDITIONS, *MAP_CONTROLS) if options.map_controls else CONDITIONS
    if not b4.DEMO_PATH.is_file() or b4.digest(b4.DEMO_PATH) != b4.DEMO_SHA256:
        raise ValueError(f"Original HDF5 missing or checksum mismatch: {b4.DEMO_PATH}")
    renderer = cfg["renderer"]
    os.environ.update(MUJOCO_EGL_DEVICE_ID="0", MUJOCO_GL=renderer, PYOPENGL_PLATFORM=renderer)
    sys.path[:0] = [str(b4.POLICY_DIR), str(b4.HERE.parent / "colab")]

    default_output = b4.HERE / ("b4_eval_pilot" if options.pilot else "b4_eval")
    evaluate(cfg, epochs, conditions, 3 if options.pilot else 100, options.output_dir or default_output,
             checkpoint_dir=options.checkpoint_dir, lock_path=options.lock_path)
    print("B4 EVAL PILOT COMPLETE" if options.pilot else "B4 EVAL COMPLETE", flush=True)


if __name__ == "__main__":
    main()
