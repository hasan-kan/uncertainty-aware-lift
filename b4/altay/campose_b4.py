"""Altay single-GPU entry points for B4 ACT training."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import pickle
import time

HERE = Path(__file__).resolve().parent
STORAGE = HERE
REFERENCE = HERE / "reference"
REFERENCE_SHA = "e0647105a0f3946581d253c55dc9fd1218fa0974"
POLICY_DIR = REFERENCE / "policy_robosuite"
DEMO_NAME = "liftrand_eef_delta.hdf5"
DEMO_SHA256 = "fc89e2a46624b877cd35ae383df9ad09a84b7881c655bc114812164d6ff45377"
DEMO_PATH = HERE / DEMO_NAME
SIGMA_UNITS = (5.0, 5.0)  # cm, degrees. Keep normalization fixed across runs and tests.


FIRST_EPOCH = 11_750
LATEST_CHECKPOINT = "checkpoint_latest.pt"
PREVIOUS_CHECKPOINT = "checkpoint_previous.pt"
LEGACY_CHECKPOINTS = ("checkpoint.pt", "resume_a.pt", "resume_b.pt")

def build_env(args):
    import h5py
    import robosuite
    from robosuite.wrappers.action_wrapper import wrap_env_action_space

    with h5py.File(args.dataset_path, "r") as f:
        env_config = json.loads(f["data"].attrs["env_args"])
        space = f["data"].attrs["action_space"]
    if isinstance(space, bytes):
        space = space.decode("utf-8")
    if space != "eef_delta":
        raise ValueError(f"B4 expects the reference eef_delta demonstration data, got {space!r}.")
    kwargs = env_config["env_kwargs"]
    kwargs.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
                  camera_heights=256, camera_widths=256)
    if os.environ["MUJOCO_GL"] == "osmesa":
        from lift_osmesa_readback import install
        install()
    env = robosuite.make(env_name=env_config["env_name"], camera_names=["agentview"], **kwargs)
    env = wrap_env_action_space(env, space)
    env.reset()
    return env


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def args_for(cfg):
    return argparse.Namespace(
        seed=cfg.get("seed", 0), policy_class="act", num_episodes=200, action_dim=7, obs_dim=9,
        dataset_path=str(DEMO_PATH), camera_poses_dir=str(POLICY_DIR / "camera_poses"),
        train_poses_file="train_cameras.json", pose_files=["train_cameras.json"],
        use_plucker=True, use_cam_pose=False, default_cam=False, num_side_cam=1, n=3, m=1,
        transform="crop", prob_drop_proprio=1.0, use_fp16=False,
        original=False, backbone="late_imagenet", patch_size=8, dropout=0.1,
        latent_drop_prob=0.0, kl_weight=1.0, chunk_size=30, hidden_dim=512,
        nheads=8, ffn_dim=2048, enc_layers=4, dec_layers=7, pre_norm=True,
        activation="relu", lr=2e-5, weight_decay=1e-4,
        eval_max_steps=cfg["rollout_steps"], eval_save_n_video=0,
    )

def draw_episode_noise(cfg, epoch, demo_id):
    import numpy as np

    # The draw changes between epochs and stays fixed across frames/views for this demo in an epoch.
    rng = np.random.default_rng([cfg["noise_seed"], epoch, demo_id])
    maxima = [cfg["max_translation_cm"], cfg["max_rotation_deg"]]
    if rng.random() < cfg["clean_prob"]:
        sigmas = np.zeros(2)
    elif cfg.get("sigma_distribution", "uniform") == "loguniform":
        sigmas = np.exp(rng.uniform(np.log(cfg["sigma_log_min"]), np.log(maxima)))
    else:
        sigmas = rng.uniform(0, maxima)
    return sigmas, rng.standard_normal(3), rng.standard_normal(3)

def perturb_camera(true_cam_to_world, base_to_world_rotation, sigmas, z_t, z_r):
    import numpy as np
    from scipy.spatial.transform import Rotation

    sigma_t_cm, sigma_r_deg = sigmas
    supplied_pose = np.array(true_cam_to_world, dtype=np.float64, copy=True)
    delta_base_m = z_t * (sigma_t_cm / 100.0)
    rotation_camera_rad = z_r * np.deg2rad(sigma_r_deg)
    supplied_pose[:3, 3] += base_to_world_rotation @ delta_base_m
    supplied_pose[:3, :3] = supplied_pose[:3, :3] @ Rotation.from_rotvec(rotation_camera_rad).as_matrix()
    return supplied_pose

def base_to_world_rotation(env):
    root_body = env.robots[0].robot_model.root_body
    return env.sim.data.get_body_xmat(root_body).reshape(3, 3)

def model_input(data, sigmas):
    import torch

    state = data["qpos"]
    if state.ndim != 2 or state.shape[1] != 7:
        raise ValueError(f"Expected seven robot-state features, got {tuple(state.shape)}.")
    sigmas = torch.as_tensor(sigmas, dtype=state.dtype, device=state.device)
    if sigmas.shape != (state.shape[0], 2):
        raise ValueError(f"Expected one pair of uncertainty values per sample, got {tuple(sigmas.shape)}.")
    normalized = sigmas / state.new_tensor(SIGMA_UNITS)
    return {**data, "qpos": torch.cat([state, normalized], dim=1)}

def make_training_data(cfg, args, env):
    import torch
    from torch.utils.data import DataLoader
    from utils import EpisodicDataset, get_norm_stats

    from colab_b4_rgb_recovery import RGBRecovery

    class NoisyPoseDataset(RGBRecovery, EpisodicDataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.epoch = 0
            self.embed_rays = self.plucker_embedder
            self.plucker_embedder = self.embed_noisy_rays

        def _set_camera_pose(self, cam_to_world):
            super()._set_camera_pose(cam_to_world)
            self.true_pose = cam_to_world

        def embed_noisy_rays(self, intrinsics, cam_to_world):
            supplied_pose = perturb_camera(self.true_pose, base_to_world_rotation(self.env), *self.noise)
            return self.embed_rays(intrinsics, cam_to_world.new_tensor(supplied_pose).unsqueeze(0))

        def __getitem__(self, demo_idx):
            self.noise = draw_episode_noise(cfg, self.epoch, self.demo_indices[demo_idx])
            data = super().__getitem__(demo_idx)
            data["pose_sigmas"] = torch.as_tensor(
                self.noise[0], dtype=data["qpos"].dtype, device=data["qpos"].device
            )
            return data

        def __del__(self):
            # The enclosing train() owns the simulator and closes it in finally.
            pass

    stats = get_norm_stats(args.dataset_path, num_demos=args.num_episodes, policy_class="act")
    dataset = NoisyPoseDataset(
        list(range(args.num_episodes)), stats, args,
        camera_poses_file=args.train_poses_file, transform=args.transform, env=env
    )
    loader = DataLoader(dataset, batch_size=batch_size(cfg), shuffle=True, num_workers=0)
    return loader, {key: value.tolist() for key, value in stats.items()}

def batch_size(cfg):
    return cfg["smoke_batch_size"] if cfg["smoke_test"] else cfg["train_batch_size"]

def checkpoint_signature(cfg):
    signature = {
        **{key: cfg[key] for key in ("smoke_test", "noise_seed", "clean_prob",
                                     "max_translation_cm", "max_rotation_deg")},
        "batch_size": batch_size(cfg),
        "seed": cfg.get("seed", 0), "sigma_units": list(SIGMA_UNITS), "reference_sha": REFERENCE_SHA,
    }
    if cfg.get("sigma_distribution", "uniform") == "loguniform":
        signature.update(sigma_distribution="loguniform", sigma_log_min=cfg["sigma_log_min"])
    if "init_b2_sha256" in cfg:
        signature["init_b2_sha256"] = cfg["init_b2_sha256"]
    return signature

def read_checkpoint(path, cfg):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["signature"] != checkpoint_signature(cfg):
        raise ValueError(f"{path} belongs to a different B4 configuration. Check the saved settings.")
    return checkpoint

def check_rgb(image, stage):
    import torch

    rgb = image[:, :, :3]
    if not torch.isfinite(rgb).all().item():
        raise RuntimeError(f"{stage}: nonfinite RGB.")
    std = rgb.flatten(2).std(dim=2)
    near_white = (rgb >= 0.98).all(dim=2).float().mean(dim=(-1, -2))
    if (std < 0.004).any().item() or (near_white > 0.98).any().item():
        raise RuntimeError(f"{stage}: flat or almost white RGB frame. Check the selected renderer.")


def checkpoint_paths():
    names = (LATEST_CHECKPOINT, PREVIOUS_CHECKPOINT, *LEGACY_CHECKPOINTS)
    paths = (STORAGE / name for name in names)
    return [path for path in paths if path.is_file()]


def latest_checkpoint(cfg):
    fresh_run = cfg.get("start_from_scratch", False)
    paths = checkpoint_paths()
    if fresh_run and not paths:
        return None, None
    minimum_epoch = 1 if fresh_run else FIRST_EPOCH
    best = None
    source = None
    for path in paths:
        try:
            checkpoint = read_checkpoint(path, cfg)
        except (EOFError, OSError, RuntimeError, pickle.UnpicklingError) as error:
            print(f"Could not read {path.name} ({error}); checking other saved copies.", flush=True)
            continue
        epoch = checkpoint["epoch"]
        if epoch < minimum_epoch or checkpoint["updates"] != 3 * epoch or "optimizer" not in checkpoint:
            raise ValueError(f"{path.name} is not a compatible long-run B4 checkpoint at epoch {epoch}.")
        if best is None or epoch > best["epoch"]:
            best, source = checkpoint, path
        del checkpoint
    if best is None:
        if fresh_run:
            raise FileNotFoundError(f"Checkpoint files exist but none is readable in {STORAGE}.")
        raise FileNotFoundError(f"No readable B4 continuation checkpoint in {STORAGE}. Copy the 11,750 epoch Colab checkpoint to checkpoint.pt.")
    return best, source


def copy_checkpoint(source, destination):
    temporary = destination.with_suffix(".part")
    shutil.copyfile(source, temporary)
    if source.stat().st_size != temporary.stat().st_size:
        raise IOError(f"Incomplete checkpoint copy at {temporary}.")
    temporary.replace(destination)


def save_progress(source, cfg, policy, optimizer, stats, epoch, updates):
    import torch

    latest = STORAGE / LATEST_CHECKPOINT
    previous = STORAGE / PREVIOUS_CHECKPOINT
    temporary = latest.with_suffix(".pt.part")
    torch.save({
        "signature": checkpoint_signature(cfg), "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(), "stats": stats, "epoch": epoch, "updates": updates,
    }, temporary)
    snapshot = None
    if epoch in cfg.get("snapshot_epochs", (18_000, 19_000, 20_000)):
        snapshot = STORAGE / f"epoch_{epoch}.pt"
        copy_checkpoint(temporary, snapshot)

    # Preserve the verified resume source before promoting the new checkpoint.
    if source == latest:
        latest.replace(previous)
    elif source is not None and source != previous:
        copy_checkpoint(source, previous)
    temporary.replace(latest)
    destination = latest.name if snapshot is None else f"{latest.name}, {snapshot.name}"
    print(f"Checkpoint saved: epoch {epoch}, update {updates} → {destination}", flush=True)
    return latest


def train(cfg, check_only=False, initialize=None, record_epoch=None):
    import torch
    from models.act import ACTPolicy
    from utils import set_seed

    saved, source = latest_checkpoint(cfg)
    if saved is None:
        start_epoch, updates = 0, 0
    else:
        start_epoch, updates = saved["epoch"], saved["updates"]
        print(f"Loaded {source.name}: epoch {start_epoch}, update {updates}", flush=True)
    if not check_only and start_epoch >= cfg["train_epochs"]:
        print(f"Target {cfg['train_epochs']} already reached. Set TRAIN_EPOCHS higher to continue.", flush=True)
        return

    args = args_for(cfg)
    set_seed(args.seed)
    env = build_env(args)
    try:
        from OpenGL import GL
        loader, stats = make_training_data(cfg, args, env)
        policy = ACTPolicy(args).cuda().train()
        optimizer = policy.configure_optimizers()
        if saved is None:
            if initialize is None:
                print(f"Starting B4 seed {args.seed} from scratch at epoch 0, update 0.", flush=True)
            else:
                initialize(policy, args, loader, stats)
        else:
            policy.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            stats = saved["stats"]
            del saved
            print(f"Resumed B4 at epoch {start_epoch}, update {updates}.", flush=True)
        run_until = start_epoch + 1 if check_only else cfg["train_epochs"]
        started = time.monotonic()
        for epoch in range(start_epoch, run_until):
            epoch_started = time.monotonic()
            set_seed(args.seed + epoch)
            loader.dataset.epoch = epoch
            if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
                env.reset()
            losses = []
            metric_batches = []
            metric_samples = 0
            for batch_number, batch in enumerate(loader, start=1):
                sigmas = batch.pop("pose_sigmas")
                check_rgb(batch["image"], stage=f"{cfg['renderer']} epoch {epoch + 1}, batch {batch_number}")
                optimizer.zero_grad(set_to_none=True)
                terms = policy(model_input(batch, sigmas))
                loss = terms["loss"]
                if not torch.isfinite(loss).item():
                    raise RuntimeError("ACT loss is nonfinite.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                losses.append(loss.item())
                if check_only:
                    allocated = torch.cuda.max_memory_allocated() / 1024**3
                    print(f"ALTAY CHECK PASS: batch {batch_size(cfg)}, loss {loss.item():.4f}, "
                          f"peak allocated GPU memory {allocated:.1f} GiB.", flush=True)
                    return
                if record_epoch is not None:
                    metric_batches.append(torch.stack((
                        terms["l1"].detach(), terms["kl"].detach(),
                        (sigmas == 0).all(dim=1).sum(), sigmas[:, 0].sum(), sigmas[:, 1].sum(),
                    )))
                    metric_samples += sigmas.shape[0]

            done = epoch + 1
            eta = (time.monotonic() - started) / (done - start_epoch) * (run_until - done) / 3600
            mean_loss = sum(losses) / len(losses)
            print(f"epoch {done}: {updates} total updates, mean loss={mean_loss:.4f}, "
                  f"ETA {eta:.2f} h", flush=True)
            if record_epoch is not None:
                l1, kl, clean, sigma_t, sigma_r = torch.stack(metric_batches).sum(dim=0).tolist()
                record_epoch({
                    "epoch": done, "optimizer_updates": updates, "mean_training_loss": mean_loss,
                    "mean_l1": l1 / len(losses), "mean_kl": kl / len(losses),
                    "learning_rate": optimizer.param_groups[0]["lr"], "clean_fraction": clean / metric_samples,
                    "mean_sigma_t_cm": sigma_t / metric_samples, "mean_sigma_r_deg": sigma_r / metric_samples,
                    "epoch_seconds": time.monotonic() - epoch_started,
                })
            if done % cfg["save_every"] == 0 or done == run_until:
                source = save_progress(source, cfg, policy, optimizer, stats, done, updates)
        print(f"TRAIN TARGET REACHED: epoch {run_until}.", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "train"))
    command = parser.parse_args().command
    cfg = json.loads((HERE / "b4_config.json").read_text())
    if cfg["renderer"] not in ("egl", "osmesa"):
        raise ValueError("RENDERER must be egl or osmesa.")
    minimum_target = 1 if cfg.get("start_from_scratch", False) else FIRST_EPOCH + 1
    if not minimum_target <= cfg["train_epochs"] <= 20_000:
        raise ValueError(f"TRAIN_EPOCHS must be between {minimum_target:,} and 20,000.")
    if not DEMO_PATH.is_file() or digest(DEMO_PATH) != DEMO_SHA256:
        raise ValueError(f"Original HDF5 missing or checksum mismatch: {DEMO_PATH}")
    os.environ.update(MUJOCO_EGL_DEVICE_ID="0",
                      MUJOCO_GL=cfg["renderer"], PYOPENGL_PLATFORM=cfg["renderer"])
    sys.path.insert(0, str(HERE.parent / "colab"))
    sys.path.insert(0, str(POLICY_DIR))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The allocated Slurm job cannot see a CUDA GPU.")
    print(f"Altay GPU: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}", flush=True)
    if command == "check":
        train(cfg, check_only=True)
    else:
        with (STORAGE / ".train.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(cfg)


if __name__ == "__main__":
    main()
