"""Find the camera pose from the first image and use it to correct the supplied pose.   python pose_finder.py WORKERS

1. A network predicts where 40 fixed points (table top, just above it, robot base) appear in the image, and how sure it is of each.
   They never move, and in simulation the right answer is always known, so every training image is new: new camera, new moment.
2. The pose whose projected points fit best is calculated, starting from the supplied pose. If sigma is known, moving away from the
   supplied pose costs more when sigma is small: sigma = 0 returns the supplied pose unchanged.

Extends Madina's pose correction, which predicts the correction directly and is accurate to about 10-20 pixels."""
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import b3_common as c
import b3_train as b3
import tune_common as t

SEED = int(os.environ.get("FINDER_SEED", 0))
NAME = f"POSE_finder_seed_{SEED}" if SEED else "POSE_finder"
STEPS, BATCH, SAVE, CHECK, WARMUP = 36_000, 64, 6000, 3000, 500
LR_START = 5e-4
SIZE, GRID = 256, 64
POINTS = np.array([(x, y, 0.8) for x in np.linspace(-.3, .3, 5) for y in np.linspace(-.3, .3, 5)]
                  + [(x, y, 1.0) for x in (-.2, 0, .2) for y in (-.2, 0, .2)]
                  + [(-.56, y, z) for y in (-.1, 0, .1) for z in (.95, 1.1)])
WORKSPACE = np.array([(x, y, z) for x in np.linspace(-.2, .2, 5) for y in np.linspace(-.2, .2, 5) for z in (.8, .95)])   # for scoring
INFLATE = (1, 3, 10, 30, 100, 300)      # neighbouring points make the same mistakes, so the network is less sure than it says


# ------------------------------------------------------------------ geometry
def sample_camera(rng):
    """The distribution of the training and test cameras (cam_utils.generate_camera_poses, azimuth range 180)."""
    center = np.array([0.0, 0.0, 0.8])
    azimuth, elevation, distance = rng.uniform(-math.pi / 2, math.pi / 2), rng.uniform(math.radians(30), math.radians(60)), rng.uniform(.7, 1.2)
    position = center + distance * np.array([math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
    forward = center + rng.uniform(-.15, .15, 3) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, np.cross(right, forward), -forward, position
    return pose


def project(points, pose, focal):
    """Pixels (x to the right, y down) of world points; the camera looks along its own -z."""
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    depth = np.maximum(-local[:, 2], .05)
    return np.stack([SIZE / 2 + focal * local[:, 0] / depth, SIZE / 2 - focal * local[:, 1] / depth], axis=1)


def moved(pose, x):
    """x = (cm along the world axes, degrees about the camera axes), as in b3_common.perturb."""
    from scipy.spatial.transform import Rotation
    out = np.array(pose, dtype=np.float64)
    out[:3, 3] += x[:3] / 100
    out[:3, :3] = out[:3, :3] @ Rotation.from_rotvec(np.radians(x[3:])).as_matrix()
    return out


def solve(pixels, spread, supplied, focal, sigma=None, inflate=1.0):
    """The most likely pose. sigma = (cm, degrees) or None if the size of the error is unknown."""
    if sigma is not None and max(sigma) == 0:
        return np.array(supplied, dtype=np.float64)
    weight = 1 / (np.sqrt(2 * inflate) * spread)[:, None]
    prior = np.zeros(6) if sigma is None else 1 / np.maximum(np.repeat(sigma, 3), .01)

    def residual(x):
        return np.concatenate([(weight * (project(POINTS, moved(supplied, x), focal) - pixels)).ravel(), prior * x])

    def cost(r):                # large misses of single points count less (Huber)
        a = np.abs(r[:-6])
        return np.where(a < 2, a ** 2, 4 * a - 4).sum() + (r[-6:] ** 2).sum()
    x, damping = np.zeros(6), 1e-2
    r = residual(x)
    best = cost(r)
    for _ in range(60):
        jacobian = np.stack([(residual(x + step) - residual(x - step)) / 2e-3 for step in 1e-3 * np.eye(6)], axis=1)
        trust = np.concatenate([np.minimum(1, 2 / np.maximum(np.abs(r[:-6]), 1e-9)), np.ones(6)])
        normal, gradient = jacobian.T @ (trust[:, None] * jacobian), jacobian.T @ (trust * r)
        step = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-9), -gradient)
        trial = residual(x + step)
        if cost(trial) < best:
            done = np.abs(step).max() < 1e-4
            x, r, best, damping = x + step, trial, cost(trial), max(damping / 5, 1e-7)
            if done:
                break
        else:
            damping *= 5
            if damping > 1e8:
                break
    return moved(supplied, x)


def errors(pose, truth, focal):
    """(cm, degrees, pixels at the workspace)"""
    cosine = (np.trace(truth[:3, :3].T @ pose[:3, :3]) - 1) / 2
    pixels = np.linalg.norm(project(WORKSPACE, pose, focal) - project(WORKSPACE, truth, focal), axis=1).mean()
    return 100 * np.linalg.norm(pose[:3, 3] - truth[:3, 3]), math.degrees(math.acos(np.clip(cosine, -1, 1))), pixels


# ------------------------------------------------------------------ images
class Views(b3.RenderedFrames):
    """One new picture per key, drawn like the policies' training images. A third shows the start of a demonstration."""

    def __init__(self, demos, seed):
        import h5py
        self.env, self.seed = None, seed
        with h5py.File(c.DEMO_PATH, "r") as f:
            self.states = [f[f"data/demo_{i}/states"][()].astype(np.float32) for i in demos]

    def __getitem__(self, key):
        if self.env is None:
            np.random.seed(0)
            self.env = c.build_env()
        rng = np.random.default_rng([self.seed, key])
        states = self.states[int(rng.integers(len(self.states)))]
        state = states[0 if rng.random() < 1 / 3 else int(rng.integers(len(states)))]
        pose = sample_camera(rng)
        image = self.draw(state, pose)
        if not c.usable(image) or c.render_fault():
            self.env.reset()
            image = self.draw(state, pose)
        cam = self.env.sim.model.camera_name2id("agentview")
        focal = SIZE / (2 * math.tan(math.radians(self.env.sim.model.cam_fovy[cam]) / 2))
        return {"image": image, "pose": pose, "pixels": project(POINTS, pose, focal).astype(np.float32), "focal": focal,
                "blank": not c.usable(image)}


class Keys:
    def __init__(self, first):
        self.first = first

    def __iter__(self):
        for step in range(self.first, STEPS):
            yield range(step * BATCH, (step + 1) * BATCH)

    def __len__(self):
        return STEPS - self.first


# ------------------------------------------------------------------ network
def network(pretrained):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class Finder(nn.Module):
        def __init__(self):
            super().__init__()
            net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.down = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
            self.side = nn.ModuleList([nn.Conv2d(n, 128, 1) for n in (64, 128, 256, 512)])
            self.up = nn.ModuleList([nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU()) for _ in range(4)])
            self.maps = nn.Conv2d(128, len(POINTS), 1)
            self.spread = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, len(POINTS)))
            nn.init.constant_(self.spread[2].bias, 3.0)
            self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("axis", (torch.arange(GRID) + .5) * SIZE / GRID, persistent=False)

        def forward(self, image):
            """uint8 pictures (B, 256, 256, 3) -> pixels (B, 40, 2) and log of the expected miss in pixels (B, 40)"""
            x = self.stem((image.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std)
            levels = []
            for layer in self.down:
                x = layer(x)
                levels.append(x)
            y = self.up[3](self.side[3](levels[3]))
            for i in (2, 1, 0):
                y = self.up[i](self.side[i](levels[i]) + F.interpolate(y, scale_factor=2, mode="nearest"))
            heat = self.maps(y).float().flatten(2).softmax(-1).view(len(x), -1, GRID, GRID)
            pixels = torch.stack([(heat.sum(2) * self.axis).sum(-1), (heat.sum(3) * self.axis).sum(-1)], dim=-1)
            return pixels, self.spread(levels[3].mean((2, 3))).float().clamp(-2, 7)
    return Finder()


class Finder:
    """For rollouts: Finder(path).correct(image, supplied pose, sigma or None)"""

    def __init__(self, path, focal):
        import torch
        data = c.load_weights(path)
        assert np.allclose(data["points"], POINTS)
        self.torch, self.inflate, self.focal = torch, data["inflate"], focal
        self.net = network(pretrained=False).cuda().eval()
        self.net.load_state_dict(data["model"])

    def correct(self, image, supplied, sigma):
        torch = self.torch
        with torch.inference_mode():
            pixels, spread = self.net(torch.from_numpy(np.ascontiguousarray(image))[None].cuda())
        return solve(pixels[0].double().cpu().numpy(), spread[0].double().exp().cpu().numpy(), supplied, self.focal, sigma, self.inflate)


# ------------------------------------------------------------------ check on cameras and demonstrations not used in training
def predict(net, images):
    import torch
    net.eval()
    with torch.inference_mode():
        out = [net(images[i:i + 100].cuda()) for i in range(0, len(images), 100)]
    net.train()
    return (torch.cat([p for p, _ in out]).double().cpu().numpy(), torch.cat([s for _, s in out]).double().exp().cpu().numpy())


def validate(net, held, inflate=None):
    """Median miss after the correction, for errors of 1, 2, 5 and 10 cm + degrees, with and without knowing sigma."""
    pixels, spread = predict(net, held["image"])
    truth, focal, n = held["pose"].numpy(), float(held["focal"][0]), len(held["pose"])
    supplied = {}
    for s in (1, 2, 5, 10):
        rngs = [np.random.default_rng([4321, i]) for i in range(n)]
        supplied[s] = [c.perturb(truth[i], s, s, g.standard_normal(3), g.standard_normal(3)) for i, g in enumerate(rngs)]
    run = lambda s, sigma, k, count=n: np.array([errors(solve(pixels[i], spread[i], supplied[s][i], focal, sigma, k), truth[i], focal) for i in range(count)])
    if inflate is None:
        inflate = min(INFLATE, key=lambda k: sum(run(s, (s, s), k, min(n, 60))[:, 2].mean() / s for s in (1, 2, 5, 10)))
    visible = ((held["pixels"].numpy() > 0) & (held["pixels"].numpy() < SIZE)).all(-1)
    row = {"check/point_miss_pixels": float(np.median(np.linalg.norm(pixels - held["pixels"].numpy(), axis=-1)[visible])), "check/inflate": inflate}
    for s in supplied:
        before = np.median([errors(p, q, focal) for p, q in zip(supplied[s], truth)], axis=0)
        known = np.median(run(s, (s, s), inflate), axis=0)
        for i, unit in enumerate(("cm", "degrees", "pixels")):
            row[f"error_{s}/before_{unit}"], row[f"error_{s}/with_sigma_{unit}"] = float(before[i]), float(known[i])
    blind = run(5, None, 1)
    for i, unit in enumerate(("cm", "degrees", "pixels")):
        row[f"without_sigma/{unit}"] = float(np.median(blind[:, i]))
    return row, inflate


def main(workers):
    import torch
    from torch.utils.data import DataLoader
    if t.finished(NAME):
        print("already finished", flush=True)
        return
    options = dict(num_workers=workers, multiprocessing_context="spawn", worker_init_fn=b3.limit_threads, timeout=600)
    print("drawing the check pictures", flush=True)
    parts = list(DataLoader(Views(range(200, 210), 777), batch_sampler=[range(i, i + 20) for i in range(0, 300, 20)], **{**options, "num_workers": 5}))
    held = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    distinct = (held["image"][1:].float() - held["image"][:-1].float()).abs().mean((1, 2, 3))
    if held["blank"].any() or distinct.min() < 1:
        raise SystemExit("the pictures are blank or identical")
    torch.manual_seed(SEED)
    net = network(pretrained=True).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR_START, weight_decay=1e-4)
    resume, step = Path(os.environ["LOCAL_DIR"]) / f"{NAME}.pt", 0
    if resume.exists():
        saved = c.load_weights(resume)
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step = saved["step"]
    else:
        t.log(NAME, {"config": {"seed": SEED, "steps": STEPS, "batch": BATCH, "lr": LR_START, "points": len(POINTS), "pictures": "new camera and moment every time"}})
    loader = iter(DataLoader(Views(range(200), 77 + 1000 * SEED), batch_sampler=Keys(step), prefetch_factor=4, pin_memory=True, **options)) if step < STEPS else None
    net.train()
    print(f"from step {step}", flush=True)
    sums, blank = [], 0
    while step < STEPS:
        batch = next(loader)
        for group in optimizer.param_groups:
            group["lr"] = LR_START * min(1, (step + 1) / WARMUP) * (0.01 + 0.99 * (1 + math.cos(math.pi * step / STEPS)) / 2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pixels, spread = net(batch["image"].cuda(non_blocking=True))
        target = batch["pixels"].cuda(non_blocking=True)
        miss = (pixels - target.clamp(-SIZE, 2 * SIZE)).abs()
        loss = (miss * torch.exp(-spread)[..., None] + spread[..., None]).mean()        # the network learns its own expected miss
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is not finite at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        inside = ((target > 0) & (target < SIZE)).all(-1)
        sums.append(torch.stack([loss.detach(), miss.detach().norm(dim=-1)[inside].mean()]))
        blank += int(batch["blank"].sum())
        step += 1
        if step % 100 == 0:
            loss, miss = torch.stack(sums).mean(0).tolist()
            t.log(NAME, {"step": step, "train_loss": loss, "train_point_miss_pixels": miss, "lr": optimizer.param_groups[0]["lr"], "blank_images": blank})
            if step % 500 == 0:
                print(f"{time.strftime('%H:%M')} step {step} loss {loss:.3f} miss {miss:.2f} pixels", flush=True)
            sums = []
        if step % CHECK == 0:
            row, inflate = validate(net, held)
            t.log(NAME, {"step": step, **row})
            print(f"{time.strftime('%H:%M')} step {step} " + " ".join(f"{k} {v:.2f}" for k, v in row.items()), flush=True)
            if step % SAVE == 0:
                b3.save(t.weights(NAME, step), {"model": net.state_dict(), "points": POINTS, "inflate": inflate, "step": step, "check": row})
            b3.save(resume, {"model": net.state_dict(), "optimizer": optimizer.state_dict(), "step": step})
    t.log(NAME, {"finished": True})
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
    sys.stdout.flush()
    os._exit(0)
