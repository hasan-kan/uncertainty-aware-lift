"""Compare six stored B4 checkpoints on the same 100 clean Lift starts."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import campose_b4 as b4


EPOCHS = (18_000, 19_000, 20_000)
EPISODES = 100
CAMERA_SPLIT = "test_cameras"


def checkpoint_sources(runs):
    sources = {}
    directories = set()
    for run, seed, directory in runs:
        directory = directory.resolve(strict=True)
        if directory in directories:
            raise ValueError(f"The two runs must use different checkpoint directories: {directory}.")
        directories.add(directory)
        cfg = json.loads((directory / "b4_config.json").read_text())
        if cfg.get("seed", 0) != seed or "init_b2_sha256" in cfg or cfg["smoke_test"]:
            raise ValueError(f"Expected the normal B4 configuration for seed {seed} in {directory}.")
        for epoch in EPOCHS:
            path = directory / f"epoch_{epoch}.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
            sources[run, seed, epoch] = path, cfg
    return sources


def load_models(sources, args, env, policy_class, evaluator_class):
    models = {}
    for (run, seed, epoch), (path, cfg) in sources.items():
        saved = b4.read_checkpoint(path, cfg)
        if (saved["epoch"], saved["updates"]) != (epoch, 3 * epoch):
            raise ValueError(f"Unexpected epoch or optimizer update count in {path}.")
        policy = policy_class(args)
        policy.load_state_dict(saved["model"], strict=True)
        evaluator = evaluator_class(env, saved["stats"], args.dataset_path, args)
        del saved
        models[run, seed, epoch] = policy.cuda().eval(), evaluator
        print(f"Loaded B4 seed {seed}, epoch {epoch} ({run}): {path}", flush=True)
    return models


def evaluate(sources, output, distinguish_runs=False):
    import numpy as np
    import torch
    from colab_b4_rgb_recovery import raw_rgb_is_usable
    from eval import Evaluator
    from models.act import ACTPolicy
    from utils import set_seed

    class CleanEvaluator(Evaluator):
        def _image_to_tensor(self, cam_img, true_pose):
            if not raw_rgb_is_usable(cam_img):
                cam_img = self._render_cam_image(true_pose)
                if not raw_rgb_is_usable(cam_img):
                    raise RuntimeError(f"Unusable RGB after camera retry: {self.label}.")
            if self.first_state is None:
                self.first_state = self.env.sim.get_state().flatten().copy()
                self.first_rgb = cam_img.copy()
            return super()._image_to_tensor(cam_img, true_pose)

    if not torch.cuda.is_available():
        raise RuntimeError("The Slurm job cannot see a CUDA GPU.")
    _, baseline_config = next(iter(sources.values()))
    args = b4.args_for(baseline_config)
    args.pose_files = [f"{CAMERA_SPLIT}.json"]
    args.eval_max_steps = 150
    set_seed(0)
    env = b4.build_env(args)
    try:
        models = load_models(sources, args, env, ACTPolicy, CleanEvaluator)
        for _, evaluator in models.values():
            if len(evaluator.camera_poses_by_name[CAMERA_SPLIT]) < EPISODES:
                raise ValueError(f"Expected {EPISODES} held-out camera poses.")

        successes = dict.fromkeys(models, 0)
        run_header = ("run",) if distinguish_runs else ()
        with (output / "clean_rollouts.csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("seed", "epoch", "condition", "episode", "success", "steps", *run_header))
            for episode in range(EPISODES):
                set_seed(episode)
                env.reset()
                initial_state = env.sim.get_state().flatten().copy()
                first_state = first_rgb = None
                rows = []
                for (run, seed, epoch), (policy, evaluator) in models.items():
                    set_seed(episode)
                    evaluator.first_state = evaluator.first_rgb = None
                    evaluator.label = f"{run}, seed {seed}, epoch {epoch}, episode {episode}"

                    def act(observation):
                        actions = policy(b4.model_input(observation, [[0.0, 0.0]]))
                        if not torch.isfinite(actions).all().item():
                            raise RuntimeError(f"Nonfinite actions: {evaluator.label}.")
                        return actions

                    with torch.inference_mode():
                        _, success, steps = evaluator.evaluate(
                            act, str(output), f"{run}_{epoch}_ep{episode}", CAMERA_SPLIT,
                            init_state=initial_state.copy(), episode_num=episode,
                        )
                    if evaluator.first_state is None:
                        raise RuntimeError(f"Rollout did not produce a first frame: {evaluator.label}.")
                    if first_state is None:
                        first_state, first_rgb = evaluator.first_state, evaluator.first_rgb
                    elif (not np.allclose(first_state, evaluator.first_state, rtol=0, atol=1e-8)
                          or not np.array_equal(first_rgb, evaluator.first_rgb)):
                        raise RuntimeError(f"Initial simulator state or RGB differs: {evaluator.label}.")
                    successes[run, seed, epoch] += int(success)
                    run_column = (run,) if distinguish_runs else ()
                    rows.append((seed, epoch, "clean", episode, int(success), steps, *run_column))

                writer.writerows(rows)
                file.flush()
                print(f"B4 CLEAN starting states verified: {episode + 1}/{EPISODES}", flush=True)
    finally:
        env.close()

    temporary = output / "clean_summary.part"
    with temporary.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "epoch", "condition", "success_count", "rollouts", "success_rate", *run_header))
        for (run, seed, epoch), count in successes.items():
            run_column = (run,) if distinguish_runs else ()
            writer.writerow((seed, epoch, "clean", count, EPISODES, count / EPISODES, *run_column))
            label = f"{run}, seed {seed}" if distinguish_runs else f"seed {seed}"
            print(f"B4 {label}, epoch {epoch}, clean: {count}/{EPISODES}", flush=True)
    temporary.replace(output / "clean_summary.csv")
    print(f"B4 CLEAN COMPARISON COMPLETE: {EPISODES} matched starts, {len(sources) * EPISODES} rollouts.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed0-dir", type=Path, required=True)
    comparison = parser.add_mutually_exclusive_group(required=True)
    comparison.add_argument("--seed1-dir", type=Path)
    comparison.add_argument("--repeat-seed0-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.repeat_seed0_dir is None:
        runs = (("seed0", 0, args.seed0_dir), ("seed1", 1, args.seed1_dir))
    else:
        runs = (("original_seed0", 0, args.seed0_dir), ("repeat_seed0", 0, args.repeat_seed0_dir))
    sources = checkpoint_sources(runs)
    if not b4.DEMO_PATH.is_file() or b4.digest(b4.DEMO_PATH) != b4.DEMO_SHA256:
        raise ValueError(f"Original HDF5 missing or checksum mismatch: {b4.DEMO_PATH}")
    os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa")
    sys.path[:0] = [str(b4.POLICY_DIR), str(b4.HERE.parent / "colab")]
    args.output_dir.mkdir(parents=True)
    evaluate(sources, args.output_dir, distinguish_runs=args.repeat_seed0_dir is not None)


if __name__ == "__main__":
    main()
