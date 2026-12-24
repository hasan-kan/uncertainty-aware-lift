"""Measure the effects of Plücker maps and sigma inputs with the frozen B4 20k checkpoint."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from statistics import mean, median
import sys

import campose_b4 as b4


EPOCH = 20_000
NOISE = {"clean": (0, 0), "translation_5cm": (5, 0), "rotation_5deg": (0, 5)}
# First element selects the pose used for the ray map. Second selects the sigma supplied to ACT.
CONDITIONS = {
    "clean": ("clean", "clean"),
    "translation_zero_sigma": ("translation_5cm", "clean"),
    "translation_correct_sigma": ("translation_5cm", "translation_5cm"),
    "rotation_zero_sigma": ("rotation_5deg", "clean"),
    "rotation_correct_sigma": ("rotation_5deg", "rotation_5deg"),
}
CONTRASTS = {
    "plucker_translation": ("clean", "translation_zero_sigma"),
    "sigma_translation": ("translation_zero_sigma", "translation_correct_sigma"),
    "plucker_rotation": ("clean", "rotation_zero_sigma"),
    "sigma_rotation": ("rotation_zero_sigma", "rotation_correct_sigma"),
}
MAP_CONTROL_CONDITIONS = {
    "clean": ("clean", "clean"),
    "wrong_cam": ("wrong_cam", "clean"),
    "zero_map": ("zero_map", "clean"),
}
MAP_CONTROL_CONTRASTS = {
    "wrong_cam": ("clean", "wrong_cam"),
    "zero_map": ("clean", "zero_map"),
}


def write_csv(path, header, rows):
    temporary = path.with_suffix(".part")
    with temporary.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    temporary.replace(path)


def write_results(output, reports, conditions, contrasts):
    rollouts = [
        (report["episode"], name, result["success"], result["steps"], result["max_reward"])
        for report in reports for name, result in report["rollouts"].items()
    ]
    write_csv(output / "ablation_rollouts.csv", ("episode", "condition", "success", "steps", "max_reward"), rollouts)
    probes = [
        (report["episode"], name, delta)
        for report in reports for name, delta in report["first_action_chunk_mae"].items()
    ]
    write_csv(output / "ablation_first_frame.csv", ("episode", "contrast", "normalized_action_mae"), probes)

    rows = []
    for name in conditions:
        successes = sum(report["rollouts"][name]["success"] for report in reports)
        rows.append((name, successes, len(reports), successes / len(reports)))
    write_csv(output / "ablation_summary.csv", ("condition", "success_count", "rollouts", "success_rate"), rows)

    paired = []
    for name, (baseline, treatment) in contrasts.items():
        deltas = [report["first_action_chunk_mae"][name] for report in reports]
        wins = losses = 0
        for report in reports:
            reference = report["rollouts"][baseline]["success"]
            changed = report["rollouts"][treatment]["success"]
            wins += changed > reference
            losses += changed < reference
        paired.append((name, baseline, treatment, wins, losses, len(reports) - wins - losses,
                       (wins - losses) / len(reports), mean(deltas), median(deltas)))
    write_csv(output / "ablation_contrasts.csv", (
        "contrast", "baseline", "treatment", "gained_success", "lost_success", "unchanged",
        "success_rate_delta", "mean_normalized_action_mae", "median_normalized_action_mae",
    ), paired)


def supplied_poses(poses, episode, map_controls):
    import numpy as np

    if map_controls:
        # Match B3ft: take the ray map from camera (k + 50) modulo the test split size.
        # The reference evaluator maps a missing pose to six zero Plücker channels.
        return {"clean": poses[episode], "wrong_cam": poses[(episode + 50) % len(poses)], "zero_map": None}

    rng = np.random.default_rng([1234, episode])
    z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
    return {name: b4.perturb_camera(poses[episode], np.eye(3), sigmas, z_t, z_r)
            for name, sigmas in NOISE.items()}


def evaluate(cfg, checkpoint_path, episodes, output, map_controls=False):
    import numpy as np
    import torch
    from colab_b4_rgb_recovery import raw_rgb_is_usable
    from eval import Evaluator
    from models.act import ACTPolicy
    from utils import set_seed

    class AblationEvaluator(Evaluator):
        def _image_to_tensor(self, cam_img, true_pose):
            if not raw_rgb_is_usable(cam_img):
                cam_img = self._render_cam_image(true_pose)
                if not raw_rgb_is_usable(cam_img):
                    raise RuntimeError(f"Unusable RGB in episode {self.episode}, {self.condition}.")
            if self.first_rgb is None:
                self.first_rgb = cam_img.copy()
                self.first_state = self.env.sim.get_state().flatten().copy()
            return super()._image_to_tensor(cam_img, self.supplied_pose)

        def alternate_image(self, pose):
            return super()._image_to_tensor(self.first_rgb, pose)[None, None]

    if not torch.cuda.is_available():
        raise RuntimeError("The Slurm job cannot see a CUDA GPU.")
    checkpoint = b4.read_checkpoint(checkpoint_path, cfg)
    if (checkpoint["epoch"], checkpoint["updates"]) != (EPOCH, 3 * EPOCH):
        raise ValueError("Expected the 20,000-epoch B4 checkpoint with 60,000 updates.")
    args = b4.args_for(cfg)
    args.pose_files = ["test_cameras.json"]
    args.eval_max_steps = 150
    conditions = MAP_CONTROL_CONDITIONS if map_controls else CONDITIONS
    contrasts = MAP_CONTROL_CONTRASTS if map_controls else CONTRASTS
    set_seed(args.seed)
    env = b4.build_env(args)
    try:
        policy = ACTPolicy(args).cuda().eval()
        policy.load_state_dict(checkpoint["model"])
        evaluator = AblationEvaluator(env, checkpoint["stats"], args.dataset_path, args)
        del checkpoint
        poses = evaluator.camera_poses_by_name["test_cameras"]
        if episodes > len(poses):
            raise ValueError(f"Requested {episodes} episodes with only {len(poses)} test poses.")

        def predict(observation, sigmas):
            # ACT normalizes RGB in place. Give every comparison an untouched copy.
            observation = {**observation, "image": observation["image"].clone()}
            actions = policy(b4.model_input(observation, [sigmas]))
            if not torch.isfinite(actions).all().item():
                raise RuntimeError(f"Nonfinite actions in episode {evaluator.episode}, {evaluator.condition}.")
            return actions

        reports = []
        episode_dir = output / "episodes"
        episode_dir.mkdir(exist_ok=True)
        for episode in range(episodes):
            saved = episode_dir / f"{episode:03d}.json"
            if saved.is_file():
                report = json.loads(saved.read_text())
                if report["rollouts"].keys() != conditions.keys() or report["first_action_chunk_mae"].keys() != contrasts.keys():
                    raise ValueError(f"{saved} uses different conditions. Choose a separate --output-dir.")
                reports.append(report)
                continue

            supplied = supplied_poses(poses, episode, map_controls)
            report = {"episode": episode, "rollouts": {}, "first_action_chunk_mae": {}}
            initial_state = initial_rgb = None
            for condition, (pose_name, sigma_name) in conditions.items():
                set_seed(episode)
                evaluator.episode, evaluator.condition = episode, condition
                evaluator.first_rgb = evaluator.first_state = None
                evaluator.supplied_pose = supplied[pose_name]
                sigmas = NOISE[sigma_name]

                def act(observation):
                    nominal = predict(observation, sigmas)
                    if condition == "clean" and not report["first_action_chunk_mae"]:
                        image = observation["image"]
                        images = {name: evaluator.alternate_image(pose).to(image)
                                  for name, pose in supplied.items() if name != "clean"}
                        for name, alternate in images.items():
                            if not torch.equal(alternate[:, :, :3], image[:, :, :3]):
                                raise RuntimeError("The same-frame probe changed RGB.")
                            if torch.equal(alternate[:, :, 3:], image[:, :, 3:]):
                                raise RuntimeError("The Plücker perturbation did not change the ray map.")
                            if name == "zero_map" and torch.count_nonzero(alternate[:, :, 3:]).item():
                                raise RuntimeError("The zero-map probe produced nonzero Plücker channels.")
                        actions = {"clean": nominal}
                        for name, (ray_name, input_name) in conditions.items():
                            if name != "clean":
                                actions[name] = predict({**observation, "image": images[ray_name]}, NOISE[input_name])
                        report["first_action_chunk_mae"] = {
                            name: (actions[baseline] - actions[treatment]).abs().mean().item()
                            for name, (baseline, treatment) in contrasts.items()
                        }
                    return nominal

                with torch.inference_mode():
                    metrics, success, steps = evaluator.evaluate(
                        act, str(output), condition, "test_cameras", init_state=initial_state, episode_num=episode,
                    )
                if initial_state is None:
                    initial_state, initial_rgb = evaluator.first_state, evaluator.first_rgb
                elif (not np.allclose(initial_state, evaluator.first_state, rtol=0, atol=1e-8)
                      or not np.array_equal(initial_rgb, evaluator.first_rgb)):
                    raise RuntimeError(f"Initial state or RGB differs in episode {episode}, {condition}.")
                report["rollouts"][condition] = {
                    "success": int(success), "steps": int(steps), "max_reward": float(max(metrics["max_rewards"])),
                }

            temporary = saved.with_suffix(".part")
            temporary.write_text(json.dumps(report, allow_nan=False) + "\n")
            temporary.replace(saved)
            reports.append(report)
            print(f"B4 ablation episode {episode + 1}/{episodes} complete", flush=True)
        write_results(output, reports, conditions, contrasts)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--map-controls", action="store_true", help="Run clean, wrong_cam, and zero_map as in B3ft.")
    parser.add_argument("--output-dir", type=Path)
    options = parser.parse_args()
    if not 1 <= options.episodes <= 100:
        parser.error("--episodes must be between 1 and 100")
    cfg = json.loads((b4.HERE / "b4_config.json").read_text())
    if not b4.DEMO_PATH.is_file() or b4.digest(b4.DEMO_PATH) != b4.DEMO_SHA256:
        raise ValueError(f"Original HDF5 missing or checksum mismatch: {b4.DEMO_PATH}")
    checkpoint = b4.HERE / f"epoch_{EPOCH}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    renderer = cfg["renderer"]
    os.environ.update(MUJOCO_EGL_DEVICE_ID="0", MUJOCO_GL=renderer, PYOPENGL_PLATFORM=renderer)
    sys.path[:0] = [str(b4.POLICY_DIR), str(b4.HERE.parent / "colab")]
    default_output = b4.HERE / ("b4_map_controls_20k" if options.map_controls else "b4_ablation_20k")
    output = options.output_dir or default_output
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".ablation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(cfg, checkpoint, options.episodes, output, map_controls=options.map_controls)
    count = len(MAP_CONTROL_CONDITIONS if options.map_controls else CONDITIONS)
    print(f"B4 ABLATION COMPLETE: {options.episodes} episodes, {count * options.episodes} rollouts", flush=True)


if __name__ == "__main__":
    main()
