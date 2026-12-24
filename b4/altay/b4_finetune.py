"""Fine-tune B4 from the team's clean-pose B2 checkpoint on Altay."""
import argparse
import fcntl
from functools import partial
import json
import os
import sys

import campose_b4 as b4
from b4ft_metrics import EpochHistory, write_figures


B2_FILENAME = "B2_seed_0_epoch_20000.pt"
SIGMA_PROJECTIONS = {
    "model.encoder_joint_proj.weight",
    "model.input_proj_robot_state.weight",
}
MODEL_SETTINGS = (
    "policy_class", "num_episodes", "train_poses_file", "use_plucker", "use_cam_pose", "default_cam",
    "num_side_cam", "n", "m", "transform", "prob_drop_proprio", "original", "backbone", "patch_size",
    "dropout", "latent_drop_prob", "kl_weight", "chunk_size", "hidden_dim", "nheads", "ffn_dim",
    "enc_layers", "dec_layers", "pre_norm", "activation", "lr", "weight_decay",
)


def expand_b2_weights(source, target):
    if source.keys() != target.keys():
        missing = sorted(target.keys() - source.keys())
        extra = sorted(source.keys() - target.keys())
        raise ValueError(f"B2/B4 state keys differ. Missing: {missing}. Extra: {extra}.")
    if not SIGMA_PROJECTIONS <= source.keys():
        raise ValueError("Expected both ACT sigma projections in the checkpoint.")

    weights = {}
    for name, old_weight in source.items():
        new_weight = target[name]
        if old_weight.dtype != new_weight.dtype:
            raise ValueError(f"B2/B4 dtype mismatch for {name}.")
        if name in SIGMA_PROJECTIONS:
            if (len(old_weight.shape) != 2 or old_weight.shape[1] != 7
                or new_weight.shape != (old_weight.shape[0], 9)):
                raise ValueError(f"Expected a 7-to-9 input expansion for {name}.")
            padded = old_weight.new_zeros(new_weight.shape)
            padded[:, :7] = old_weight
            weights[name] = padded
        else:
            if old_weight.shape != new_weight.shape:
                raise ValueError(f"Unexpected B2/B4 shape difference for {name}.")
            weights[name] = old_weight
    return weights


def initialize_from_b2(policy, args, loader, stats, checkpoint_path):
    import numpy as np
    import torch
    from models.act import ACTPolicy

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["variant"], checkpoint["seed"], checkpoint["epoch"], checkpoint["ref_commit"]) != (
        "B2", 0, 20_000, b4.REFERENCE_SHA,
    ):
        raise ValueError("Expected the team's B2 seed-0 20k checkpoint at the pinned reference revision.")
    for key in MODEL_SETTINGS:
        if checkpoint["config"][key] != getattr(args, key):
            raise ValueError(f"B2/B4 model or training configuration differs for {key}.")
    for key in ("state_mean", "state_std", "action_mean", "action_std"):
        np.testing.assert_allclose(stats[key], checkpoint["dataset_stats"][key], rtol=1e-6, atol=1e-7, err_msg=key)

    original = checkpoint["model_state_dict"]
    policy.load_state_dict(expand_b2_weights(original, policy.state_dict()), strict=True)
    b2_args = argparse.Namespace(**{**vars(args), "obs_dim": 7})
    b2 = ACTPolicy(b2_args).cuda().eval()
    b2.load_state_dict(original, strict=True)
    sample = loader.dataset[0]
    b4.check_rgb(sample["image"].unsqueeze(0), stage="B4ft transfer check")

    # Compare identical observations before any optimizer step. ACT mutates RGB in place.
    observation = {name: sample[name].unsqueeze(0) for name in ("qpos", "image", "cam_extrinsics")}
    policy.eval()
    with torch.inference_mode():
        b2_actions = b2({**observation, "image": observation["image"].clone()})
        b4_actions = policy(b4.model_input(observation, [[0.0, 0.0]]))
        torch.testing.assert_close(b4_actions, b2_actions, rtol=1e-4, atol=2e-5)
        max_difference = (b4_actions - b2_actions).abs().max().item()
    policy.train()
    print(f"B4FT TRANSFER PASS: identical observation with zero sigma; max action difference {max_difference:.3g}",
          flush=True)
    print("Starting B4ft seed 0 from B2 epoch 20000 at fine-tune epoch 0 with a fresh optimizer.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "train"))
    options = parser.parse_args()
    cfg = json.loads((b4.HERE / "b4_config.json").read_text())
    if (cfg.get("seed"), cfg.get("start_from_scratch"), cfg.get("sigma_distribution"), cfg.get("train_epochs")) != (
        0, True, "loguniform", 3000,
    ):
        raise ValueError("Use the isolated B4ft 3,000-epoch configuration in this directory.")
    source = b4.HERE / B2_FILENAME
    if not source.is_file() or b4.digest(source) != cfg["init_b2_sha256"]:
        raise ValueError(f"Missing B2 checkpoint or checksum mismatch: {source}")
    if not b4.DEMO_PATH.is_file() or b4.digest(b4.DEMO_PATH) != b4.DEMO_SHA256:
        raise ValueError(f"Original HDF5 missing or checksum mismatch: {b4.DEMO_PATH}")

    renderer = cfg["renderer"]
    os.environ.update(MUJOCO_EGL_DEVICE_ID="0", MUJOCO_GL=renderer, PYOPENGL_PLATFORM=renderer)
    sys.path[:0] = [str(b4.POLICY_DIR), str(b4.HERE.parent / "colab")]
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The Slurm job cannot see a CUDA GPU.")
    print(f"Altay GPU: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}", flush=True)
    print(f"B4ft configuration: {json.dumps(cfg, sort_keys=True)}", flush=True)
    initialize = partial(initialize_from_b2, checkpoint_path=source)
    with (b4.STORAGE / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if options.command == "check":
            if any(path.is_file() for path in (b4.STORAGE / "checkpoint.pt", *b4.SLOTS)):
                raise RuntimeError("Run the transfer pilot before starting B4ft training.")
            b4.train(cfg, check_only=True, initialize=initialize)
            return
        history = EpochHistory(b4.STORAGE / "training_metrics.csv", job_id=os.environ.get("SLURM_JOB_ID", ""))
        b4.train(cfg, initialize=initialize, record_epoch=history.record)
        write_figures(b4.STORAGE, history.rows, target=cfg["train_epochs"])
    print("B4FT REPORT READY: training_metrics.csv, training_loss.svg, training_noise.svg", flush=True)


if __name__ == "__main__":
    main()
