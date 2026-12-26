"""Shared pieces for the B3 runs on Altay: recipes, pose noise, simulator, renderer choice, W&B."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
POLICY_DIR = HERE / "reference" / "policy_robosuite"
DEMO_PATH = HERE / "input" / "liftrand_eef_delta.hdf5"
WEIGHTS = HERE / "weights"      # <RUN>/<RUN>_epoch_N.pt
RESUME = HERE / "resume"        # <RUN>.pt
RENDERER_FILE = HERE / "renderer.json"
START_EPOCH = 15_000            # every run starts from B2 at 15k
NOISE_SEED = 1234

# Every run is identical except for the largest pose error it trains on:
#   noise: 30% of the episodes are clean. In the others sigma_t (cm) and sigma_r (deg) are drawn separately, log-uniform
#          in [0.1, max] per axis, times a strength that rises linearly from 0 to 1 between 15k and 22.5k;
#   learning rate: starts at B2's 2e-5 and shrinks smoothly (cosine) to 1e-6 at 30k, so training settles at full noise.
CLEAN_PROB, SIGMA_MIN = 0.30, 0.1
RAMP, END_EPOCH, KEEP = 7_500, 30_000, (28_000, 29_000, 30_000)
LR_START, LR_END = 2e-5, 1e-6
RUNS = {                    # largest sigma per axis, in cm and degrees
    "B3_max3": 3.0,         # main candidate
    "B3_max2": 2.0,         # cautious
    "B3_max5": 5.0,         # the team's old limit, to see whether 5 was too much
    "B2_more": 0.0,         # no noise: the fair partner with the same extra training
}


def strength(epoch):
    epoch %= 1_000_000          # other seeds use epoch numbers shifted by millions (last_common.py)
    return min(1.0, max(0.0, (epoch - START_EPOCH) / RAMP))


def learning_rate(epoch):
    done = (epoch - START_EPOCH) / (END_EPOCH - START_EPOCH)
    lr = LR_END + (LR_START - LR_END) * (1 + math.cos(math.pi * done)) / 2
    return lr * min(1.0, (epoch - START_EPOCH + 1) / 100)   # a new AdamW has no history yet: ease in over 100 epochs


def draw_noise(epoch, demo, largest):
    """(sigma_t cm, sigma_r deg, z_t, z_r). Same random numbers in every run; only the size of the error differs."""
    import numpy as np
    rng = np.random.default_rng([NOISE_SEED, epoch, demo])
    clean, u_t, u_r = rng.random(3)
    z_t, z_r = rng.standard_normal(3), rng.standard_normal(3)
    if largest == 0 or clean < CLEAN_PROB:
        return 0.0, 0.0, z_t, z_r
    log_range = math.log(largest / SIGMA_MIN)
    sigma = [strength(epoch) * SIGMA_MIN * math.exp(u * log_range) for u in (u_t, u_r)]
    return sigma[0], sigma[1], z_t, z_r


def perturb(pose, sigma_t_cm, sigma_r_deg, z_t, z_r):
    """t' = t + delta (robot base axes = world axes in Lift), R' = R exp([omega]x) (camera axes)."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    out = np.array(pose, dtype=np.float64, copy=True)
    if sigma_t_cm == 0 and sigma_r_deg == 0:
        return out
    out[:3, 3] += z_t * (sigma_t_cm / 100.0)
    out[:3, :3] = out[:3, :3] @ Rotation.from_rotvec(z_r * math.radians(sigma_r_deg)).as_matrix()
    return out


def load_weights(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def args_from(config, **changes):
    import argparse
    args = argparse.Namespace(**config)
    args.dataset_path = str(DEMO_PATH)
    args.camera_poses_dir = str(POLICY_DIR / "camera_poses")
    args.action_dim, args.use_fp16, args.eval_save_n_video, args.eval_max_steps = 7, False, 0, 150
    for key, value in changes.items():
        setattr(args, key, value)
    return args


# ------------------------------------------------------------------ simulator
def build_env():
    import h5py
    with h5py.File(DEMO_PATH, "r") as f:
        config = json.loads(f["data"].attrs["env_args"])
        space = f["data"].attrs["action_space"]
    space = space.decode() if isinstance(space, bytes) else space
    kwargs = config["env_kwargs"]
    kwargs.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
                  camera_heights=256, camera_widths=256)
    import robosuite
    from robosuite.wrappers.action_wrapper import wrap_env_action_space
    if os.environ["MUJOCO_GL"] == "osmesa":
        from lift_osmesa_readback import install
        install()
    env = robosuite.make(env_name=config["env_name"], camera_names=["agentview"], **kwargs)
    env = wrap_env_action_space(env, space)
    env.reset()
    return env


def usable(rgb):
    return rgb.std() >= 1.0 and (rgb >= 250).all(axis=-1).mean() <= 0.98


def render_fault():
    """The reference code's check for a broken EGL framebuffer (Hasan's patch handles OSMesa itself)."""
    if os.environ["MUJOCO_GL"] != "egl":
        return False
    from OpenGL import GL
    return GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE


# ------------------------------------------------------------------ renderer choice
def renderer_env():
    return json.loads(RENDERER_FILE.read_text())


def choose_renderer():
    """B1/B2 were trained with NVIDIA EGL images, so use EGL if this machine offers it, else OSMesa.
    The choice is stored once, so training and evaluation always use the same renderer."""
    if RENDERER_FILE.exists():
        print("renderer (already chosen):", RENDERER_FILE.read_text(), flush=True)
        return
    vendor = HERE / "nvidia_egl.json"
    vendor.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}))
    egl = {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}
    options = [{**egl, "__EGL_VENDOR_LIBRARY_FILENAMES": str(vendor)}, egl,
               {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa"}]
    code = ("import sys, time; import b3_common as c; env = c.build_env(); import numpy as np\n"
            "r = lambda: env.sim.render(camera_name='agentview', height=256, width=256, depth=False)\n"
            "x = r(); t = time.time(); [r() for _ in range(50)]; dt = (time.time() - t) / 50\n"
            "from OpenGL import GL\n"
            "print('renderer', GL.glGetString(GL.GL_RENDERER), 'ms per image', round(1000 * dt, 2), 'std', x.std())\n"
            "sys.stdout.flush(); import os; os._exit(0 if c.usable(x) else 1)")
    for option in options:
        extra = {"MUJOCO_EGL_DEVICE_ID": "0", "CUDA_VISIBLE_DEVICES": "0"} if option["MUJOCO_GL"] == "egl" else {}
        try:
            done = subprocess.run([sys.executable, "-c", code], cwd=HERE, env={**os.environ, **option, **extra},
                                  capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            print("renderer option timed out:", option, flush=True)
            continue
        print(option, "->", done.returncode, done.stdout[-400:], done.stderr[-600:], flush=True)
        if done.returncode == 0:
            RENDERER_FILE.write_text(json.dumps(option))
            return
    raise SystemExit("No renderer works on this machine.")


# ------------------------------------------------------------------ W&B (never stops a job)
def start_wandb(name, config, group):
    """Online if this machine has internet and `wandb login` was done, else offline for a later `wandb sync`."""
    try:
        import netrc
        import socket
        try:
            logged_in = netrc.netrc().authenticators("api.wandb.ai") is not None
            socket.create_connection(("api.wandb.ai", 443), timeout=8).close()
        except (OSError, netrc.NetrcParseError):
            logged_in = False
        import wandb
        wandb.init(entity="robotic-term-project", project="campose-uncertainty", id=f"altay-{name}", name=name,
                   group=group, config=config, resume="allow", dir=str(HERE), mode="online" if logged_in else "offline")
        print("W&B:", "online" if logged_in else "offline", flush=True)
        return wandb
    except Exception as error:
        print(f"W&B disabled: {error!r}", flush=True)
        return None


def log_wandb(wb, values, step=None):
    if wb is not None:
        try:
            wb.log(values, step=step)
        except Exception as error:
            print(f"W&B warning: {error!r}", flush=True)


sys.path.insert(0, str(POLICY_DIR))
if __name__ == "__main__":
    choose_renderer()
