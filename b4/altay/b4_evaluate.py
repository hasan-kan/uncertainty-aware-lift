"""Evaluate B4 checkpoints with the B3 held-out noise-test protocol."""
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
FIELDS = (
    "variant", "epoch", "condition", "sigma_t_cm", "sigma_r_deg", "episode", "success",
    "err_t_cm", "err_r_deg", "steps", "sec",
)


def evaluate(cfg, epochs, conditions, episodes, output, checkpoint_dir=None, lock_path=None):
    import numpy as np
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
        completed = {
            (int(row["epoch"]), row["condition"], int(row["episode"])): int(row["success"])
            for row in reader
        }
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
                        rng = np.random.default_rng([1234, episode])
                        z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
                        # B3 applies translation in world axes and rotation in camera axes.
                        evaluator.supplied_pose = b4.perturb_camera(poses[episode], np.eye(3), sigmas[0], z_t, z_r)
                        started = time.monotonic()
                        with torch.inference_mode():
                            _, success, steps = evaluator.evaluate(
                                act, str(output), f"ep{episode}", "test_cameras", episode_num=episode,
                            )
                        writer.writerow((
                            "B4", epoch, name, sigma_t, sigma_r, episode, int(success),
                            round(np.linalg.norm(z_t) * sigma_t, 4), round(np.linalg.norm(z_r) * sigma_r, 4),
                            steps, round(time.monotonic() - started, 2),
                        ))
                        results.flush()
                        completed[key] = int(success)

                    successes = sum(completed[(epoch, name, episode)] for episode in range(episodes))
                    summary.append(("B4", epoch, name, sigma_t, sigma_r, successes, episodes, successes / episodes))
                    print(f"B4 {epoch} {name}: {successes}/{episodes} Lift successes", flush=True)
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
    parser.add_argument("--pilot", action="store_true", help="Run three episodes in three conditions at epoch 20000.")
    parser.add_argument("--epochs", nargs="+", type=int, choices=EPOCHS)
    parser.add_argument("--checkpoint-dir", type=Path, default=b4.HERE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lock-path", type=Path)
    options = parser.parse_args()
    cfg = json.loads((b4.HERE / "b4_config.json").read_text())
    if not b4.DEMO_PATH.is_file() or b4.digest(b4.DEMO_PATH) != b4.DEMO_SHA256:
        raise ValueError(f"Original HDF5 missing or checksum mismatch: {b4.DEMO_PATH}")
    renderer = cfg["renderer"]
    os.environ.update(MUJOCO_EGL_DEVICE_ID="0", MUJOCO_GL=renderer, PYOPENGL_PLATFORM=renderer)
    sys.path[:0] = [str(b4.POLICY_DIR), str(b4.HERE.parent / "colab")]

    epochs = tuple(options.epochs) if options.epochs else (20_000,) if options.pilot else EPOCHS
    conditions = (CONDITIONS[0], CONDITIONS[5], CONDITIONS[-1]) if options.pilot else CONDITIONS
    default_output = b4.HERE / ("b4_eval_pilot" if options.pilot else "b4_eval")
    evaluate(cfg, epochs, conditions, 3 if options.pilot else 100, options.output_dir or default_output,
             checkpoint_dir=options.checkpoint_dir, lock_path=options.lock_path)
    print("B4 EVAL PILOT COMPLETE" if options.pilot else "B4 EVAL COMPLETE", flush=True)


if __name__ == "__main__":
    main()
