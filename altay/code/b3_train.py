"""Train one run on one GPU, with images drawn by parallel CPU processes.   python b3_train.py RUN WORKERS

Each sample is the same as in the reference loader (random frame, camera window of 3, random crop, 200 demos per
epoch in batches of 70/70/60), but its random choices depend only on (epoch, demo). So every run sees the same
frames and cameras, and a resumed run continues exactly where it stopped."""
import json
import os
import sys
import time

import b3_common as c

SAVE_EVERY = 250


class RenderedFrames:
    """Worker side: draws the TRUE camera image; only the pose handed to the ray map is perturbed."""

    def __init__(self, largest, stats):
        import h5py
        import numpy as np
        self.largest, self.env = largest, None
        self.stats = {k: np.asarray(v, dtype=np.float32) for k, v in stats.items()}
        with h5py.File(c.DEMO_PATH, "r") as f:
            self.states = [f[f"data/demo_{i}/states"][()].astype(np.float32) for i in range(200)]
            self.actions = [f[f"data/demo_{i}/actions"][()].astype(np.float32) for i in range(200)]
        self.longest = max(map(len, self.actions))
        poses = json.loads((c.POLICY_DIR / "camera_poses" / "train_cameras.json").read_text())["poses"]
        self.poses = np.array(poses, dtype=np.float64).reshape(-1, 4, 4)

    def draw(self, state, pose):
        from scipy.spatial.transform import Rotation
        import numpy as np
        sim = self.env.sim
        sim.set_state_from_flattened(state)
        cam = sim.model.camera_name2id("agentview")
        sim.model.cam_pos[cam] = pose[:3, 3]
        x, y, z, w = Rotation.from_matrix(pose[:3, :3]).as_quat()
        sim.model.cam_quat[cam] = [w, x, y, z]
        sim.forward()
        image = sim.render(camera_name="agentview", height=256, width=256, depth=False)
        return np.flipud(image).copy()

    def __getitem__(self, key):
        import numpy as np
        epoch, demo = key
        if self.env is None:
            np.random.seed(0)
            self.env = c.build_env()
        rng = np.random.default_rng([0, epoch, demo])
        states, actions = self.states[demo], self.actions[demo]
        start = int(rng.integers(len(actions)))
        pose = self.poses[demo + int(rng.integers(3))]
        size = int(rng.integers(204, 257))
        top, left = int(rng.integers(257 - size)), int(rng.integers(257 - size))

        image = self.draw(states[start], pose)
        if not c.usable(image) or c.render_fault():
            self.env.reset()
            image = self.draw(states[start], pose)

        padded = np.zeros((self.longest, actions.shape[1]), dtype=np.float32)
        rest = actions[start:]
        padded[:len(rest)] = rest
        s_t, s_r, z_t, z_r = c.draw_noise(epoch, demo, self.largest)
        cam = self.env.sim.model.camera_name2id("agentview")
        focal = 256 / (2 * np.tan(self.env.sim.model.cam_fovy[cam] * np.pi / 360))
        return {
            "rgb": image, "pose": c.perturb(pose, s_t, s_r, z_t, z_r).astype(np.float32),
            "crop": np.array([top, left, size]), "focal": np.float32(focal),
            "actions": (padded - self.stats["action_mean"]) / self.stats["action_std"],
            "is_pad": np.arange(self.longest) >= len(rest),
            "qpos": (0 - self.stats["state_mean"]) / self.stats["state_std"],   # joint state is zeroed (paper default)
            "sigma": np.array([s_t, s_r], dtype=np.float32), "blank": not c.usable(image),
        }


class EpochBatches:
    def __init__(self, first, end):
        self.first, self.end = first, end

    def __iter__(self):
        import numpy as np
        for epoch in range(self.first, self.end):
            order = np.random.default_rng([1, epoch]).permutation(200)
            for i in range(0, 200, 70):
                yield [(epoch, int(demo)) for demo in order[i:i + 70]]

    def __len__(self):
        return 3 * (self.end - self.first)


def limit_threads(_):
    import torch
    torch.set_num_threads(1)


def model_input(batch, embedder):
    """Ray maps and crops on the GPU, with the reference functions."""
    import torch
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode
    batch = {k: v.cuda(non_blocking=True) for k, v in batch.items() if k != "crop"} | {"crop": batch["crop"].tolist()}
    n = len(batch["rgb"])
    rgb = batch["rgb"].permute(0, 3, 1, 2).float() / 255.0
    K = torch.zeros(n, 3, 3, device="cuda")
    K[:, 0, 0] = K[:, 1, 1] = batch["focal"]
    K[:, 0, 2] = K[:, 1, 2] = 128
    K[:, 2, 2] = 1
    with torch.no_grad():
        rays = embedder(K, batch["pose"])["plucker"].permute(0, 3, 1, 2)
        both = torch.cat([rgb, rays], dim=1)
        image = torch.stack([
            TF.resize(x[:, t:t + s, l:l + s], [256, 256], interpolation=InterpolationMode.NEAREST)
            for x, (t, l, s) in zip(both, batch["crop"])])
    return {"image": image.unsqueeze(1), "qpos": batch["qpos"].float(), "actions": batch["actions"].float(),
            "is_pad": batch["is_pad"], "cam_extrinsics": torch.zeros(n, 2, 4, 4, device="cuda")}


def save(path, data):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    torch.save(data, part)
    part.replace(path)


def main(run, workers):
    import torch
    from torch.utils.data import DataLoader
    from cam_embedding import PluckerEmbedder
    from models.act import ACTPolicy

    torch.backends.cudnn.allow_tf32 = False     # real fp32, as on the T4
    largest, end = c.RUNS[run], c.END_EPOCH
    source = c.load_weights(c.HERE / "input" / f"B2_seed_0_epoch_{c.START_EPOCH}.pt")
    assert source["variant"] == "B2" and int(source["epoch"]) == c.START_EPOCH
    config, stats = {**source["config"], "lr": c.LR_START}, source["dataset_stats"]
    torch.manual_seed(0)
    policy = ACTPolicy(c.args_from(config)).cuda()
    optimizer = policy.configure_optimizers()
    resume = c.RESUME / f"{run}.pt"
    if resume.exists():
        saved = c.load_weights(resume)
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch = saved["epoch"]
    else:
        policy.load_state_dict(source["model_state_dict"])
        epoch = c.START_EPOCH
    print(f"[{run}] largest sigma {largest}, from epoch {epoch}, GPU {torch.cuda.get_device_name(0)}", flush=True)
    if epoch >= end:
        return
    wb = c.start_wandb(run, {**config, "start_epoch": c.START_EPOCH, "clean_prob": c.CLEAN_PROB, "sigma_max": largest,
                             "noise_ramp_epochs": c.RAMP, "lr_end": c.LR_END, "renderer": c.renderer_env()["MUJOCO_GL"]}, "B3_altay")
    loader = iter(DataLoader(RenderedFrames(largest, stats), batch_sampler=EpochBatches(epoch, end),
                             num_workers=workers, multiprocessing_context="spawn", worker_init_fn=limit_threads,
                             prefetch_factor=2, pin_memory=True, timeout=600))
    embedder = PluckerEmbedder(img_size=256, device="cuda")
    policy.train()
    first, clock = epoch, time.time()
    while epoch < end:
        torch.manual_seed(epoch)
        losses, sigmas, blank = [], [], 0
        for group in optimizer.param_groups:
            group["lr"] = c.learning_rate(epoch)
        for _ in range(3):
            batch = next(loader)
            sigmas.append(batch.pop("sigma"))
            blank += int(batch.pop("blank").sum())
            out = policy(model_input(batch, embedder))
            if not torch.isfinite(out["loss"]):
                raise RuntimeError(f"loss is not finite at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(torch.stack([out["loss"].detach(), out["l1"].detach(), out["kl"].detach()]))
        epoch += 1
        if epoch % 10 == 0 or epoch == first + 1:
            loss, l1, kl = torch.stack(losses).mean(0).tolist()
            speed = (time.time() - clock) / (epoch - first)
            s = torch.cat(sigmas).mean(0).tolist()
            c.log_wandb(wb, {"train_loss": loss, "train_l1": l1, "train_kl": kl, "lr": optimizer.param_groups[0]["lr"],
                             "noise_limit": largest * c.strength(epoch - 1), "mean_sigma_t_cm": s[0],
                             "mean_sigma_r_deg": s[1], "blank_images": blank, "sec_per_epoch": speed}, step=epoch)
            if epoch % 100 == 0 or epoch == first + 1:
                print(f"[{run}] epoch {epoch} loss {loss:.4f} noise limit {largest * c.strength(epoch - 1):.2f} "
                      f"lr {optimizer.param_groups[0]['lr']:.1e} "
                      f"blank {blank} {speed:.2f} s/epoch, {speed * (end - epoch) / 3600:.1f} h left", flush=True)
        if epoch in c.KEEP:
            save(c.WEIGHTS / run / f"{run}_epoch_{epoch}.pt",
                 {"variant": run, "epoch": epoch, "config": config, "dataset_stats": stats, "sigma_max": largest,
                  "model_state_dict": policy.state_dict()})
        if epoch % SAVE_EVERY == 0:
            save(resume, {"epoch": epoch, "model": policy.state_dict(), "optimizer": optimizer.state_dict()})
    if wb is not None:
        wb.finish()
    print(f"[{run}] FINISHED at epoch {epoch}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
    sys.stdout.flush()
    os._exit(0)     # skip the simulators' noisy shutdown
