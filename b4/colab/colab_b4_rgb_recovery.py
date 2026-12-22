"""Recover invalid training images while keeping Lift state, actions, and B4 noise paired."""
from pathlib import Path

import numpy as np


def raw_rgb_is_usable(image):
    rgb = np.asarray(image)
    return (
        rgb.ndim == 3
        and rgb.shape[-1] == 3
        and rgb.dtype == np.uint8
        and rgb.std() >= 0.004 * 255
        and (rgb >= 250).all(axis=-1).mean() <= 0.98
    )


def cropped_rgb_is_usable(image):
    import torch

    rgb = image[:3]
    valid = torch.isfinite(rgb).all() & (rgb.std() >= 0.004) & ((rgb >= 0.98).all(dim=0).float().mean() <= 0.98)
    return valid.item()


class RGBRecovery:
    """Wrap the pinned reference loader for one-camera, Plücker-only conditioning."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.args.default_cam or self.args.num_side_cam != 1 or self.args.use_cam_pose:
            raise ValueError("RGB recovery expects one explicit camera and Plücker-only geometry.")
        self.crop = self.transforms
        self.transforms = self.checked_crop

    def __getitem__(self, demo_idx):
        self.render_demo_idx = demo_idx
        sim = self.env.sim
        original = sim.render
        was_overridden = "render" in vars(sim)

        def render(*args, **kwargs):
            return self.checked_render(sim, original, *args, **kwargs)

        sim.render = render
        try:
            return super().__getitem__(demo_idx)
        finally:
            if was_overridden:
                sim.render = original
            else:
                del sim.render

    def report_recovery(self, message):
        demo = self.demo_indices[self.render_demo_idx]
        print(f"B4 RGB recovery, epoch {self.epoch + 1}, demo {demo}: {message}", flush=True)

    def checked_crop(self, image):
        cropped = self.crop(image)
        if cropped_rgb_is_usable(cropped):
            return cropped
        # The full RGB frame was already checked. Keep its ray map at the same resolution.
        self.report_recovery("blank crop; using the aligned full frame")
        return image

    def checked_render(self, sim, original, *args, **kwargs):
        frame = original(*args, **kwargs)
        if raw_rgb_is_usable(frame):
            return frame

        # Retry the same observation without resetting the demonstration state.
        sim.forward()
        frame = original(*args, **kwargs)
        if raw_rgb_is_usable(frame):
            self.report_recovery("same-camera render recovered")
            return frame

        original_pose = np.array(self.true_pose, copy=True)
        start = self.args.m * self.render_demo_idx
        stop = start + self.args.n
        for index in range(start, stop):
            pose = np.asarray(self.camera_poses[index])
            if np.array_equal(pose, original_pose):
                continue
            # The B4 loader records this pose for the ray map as well as the renderer.
            self._set_camera_pose(pose)
            sim.forward()
            frame = original(*args, **kwargs)
            if raw_rgb_is_usable(frame):
                self.report_recovery(f"blank camera; using assigned camera {index} with its aligned ray map")
                return frame

        demo = self.demo_indices[self.render_demo_idx]
        diagnostic = Path(__file__).with_name("b4_bad_rgb.png")
        if isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.shape[-1] == 3:
            from PIL import Image
            Image.fromarray(np.flipud(frame)).save(diagnostic)
        raise RuntimeError(
            f"Epoch {self.epoch + 1}, demo {demo}: all assigned cameras in [{start}, {stop}) "
            f"produced unusable RGB. Diagnostic frame: {diagnostic}."
        )


def patch_runner(path):
    """Enable the helper in the copy of the runner already written in Colab."""
    source = path.read_text()
    original = "    class NoisyPoseDataset(EpisodicDataset):"
    patched = (
        "    from colab_b4_rgb_recovery import RGBRecovery\n\n"
        "    class NoisyPoseDataset(RGBRecovery, EpisodicDataset):"
    )
    if patched in source:
        return
    if source.count(original) != 1:
        raise RuntimeError(f"Could not locate the existing B4 dataset in {path}.")
    updated = source.replace(original, patched, 1)
    compile(updated, str(path), "exec")
    temporary = path.with_suffix(".patch")
    temporary.write_text(updated)
    temporary.replace(path)


if __name__ == "__main__":
    runner = Path(__file__).with_name("campose_b4.py")
    patch_runner(runner)
    print(f"RGB recovery active in {runner}.")
