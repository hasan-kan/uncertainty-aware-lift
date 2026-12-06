#@title B2-A · Temiz kamera pozuyla eğitim
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

B2_SEED = 0
B2_TRAIN_DEMOS = 200
B2_BATCH_SIZE = 8
B2_UPDATES = 1500
B2_MAX_STEPS = 150
B2_TEST_PAIRS = [
    {"scene_seed": 10000 + camera, "camera_index": camera}
    for camera in range(50, 60)
]

if "RUN_DIR" not in globals() or "worker_path" not in globals():
    raise RuntimeError("Bu hücreyi tamamlanan Lift pilotunun açık Colab oturumuna ekle.")
if not 1 <= B2_BATCH_SIZE <= B2_TRAIN_DEMOS or B2_UPDATES < 1 or B2_MAX_STEPS < 1:
    raise ValueError("B2 batch, gösterim veya adım sayıları geçersiz.")
if len(B2_TEST_PAIRS) < 2:
    raise ValueError("En az iki farklı test çifti seç.")

pilot_config = json.loads(CONFIG_PATH.read_text())
pilot_data = json.loads((RUN_DIR / "data.json").read_text())
pilot_render = json.loads((RUN_DIR / "render.json").read_text())
if not pilot_render["passed"] or pilot_render["backend"] != child_env["MUJOCO_GL"]:
    raise RuntimeError("Bu oturum için geçen bir RGB kontrolü bulunamadı.")
if pilot_render["backend"] == "osmesa" and (
    not (RUN_DIR / "lift_osmesa_readback.py").is_file()
    or "from lift_osmesa_readback import install" not in worker_path.read_text()
):
    raise RuntimeError("3. adımı yeniden çalıştırdıysan OSMesa yama hücresini de çalıştır.")
if not PYTHON.is_file() or not Path(pilot_data["path"]).is_file():
    raise RuntimeError("Pilot Python ortamı veya Lift verisi bu oturumda bulunamadı.")
if B2_TRAIN_DEMOS + 10 > pilot_data["demos"]:
    raise ValueError("Eğitim gösterimlerine ek olarak loader için 10 gösterim ayrılıyor.")

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
B2_DIR = RUN_DIR / "b2" / f"seed{B2_SEED}_{stamp}"
B2_DIR.mkdir(parents=True, exist_ok=False)
B2_CONFIG_PATH = B2_DIR / "config.json"
b2_config = {
    **pilot_config,
    "dataset_path": pilot_data["path"],
    "seed": B2_SEED,
    "train_demos": B2_TRAIN_DEMOS,
    "batch_size": B2_BATCH_SIZE,
    "train_steps": B2_UPDATES,
    "rollout_max_steps": B2_MAX_STEPS,
    "test_pairs": B2_TEST_PAIRS,
}
B2_CONFIG_PATH.write_text(json.dumps(b2_config, indent=2), encoding="utf-8")
B2_WORKER = RUN_DIR / "b2_worker.py"
B2_WORKER.write_text(r"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pilot_worker as pilot


def test_poses(args, pairs):
    directory = Path(args.camera_poses_dir)
    train = np.asarray(json.loads((directory / args.train_poses_file).read_text())["poses"])
    test = np.asarray(json.loads((directory / args.test_poses_file).read_text())["poses"])
    train_end = args.m * (args.num_episodes - 1) + args.n
    if train_end > len(train):
        raise ValueError("Eğitim için yeterli kamera pozu yok.")

    # Upstream indexes the pose list by episode seed. A mapping allows
    # independent scene seeds and camera indices without changing the evaluator.
    poses = {}
    selected = []
    for pair in pairs:
        seed, index = pair["scene_seed"], pair["camera_index"]
        if not (0 <= seed < 2**32 and 0 <= index < len(test)):
            raise ValueError(f"Geçersiz sahne-kamera çifti: {pair}")
        pose = test[index]
        if seed in poses or any(np.allclose(pose, other, atol=1e-6, rtol=0) for other in selected):
            raise ValueError("Test sahne tohumları ve kamera pozları farklı olmalı.")
        if np.any(np.all(np.isclose(train[:train_end], pose, atol=1e-6, rtol=0), axis=(1, 2))):
            raise ValueError(f"Test kamerası {index} eğitimdeki bir pozla çakışıyor.")
        poses[seed] = pose
        selected.append(pose)
    return poses


def run_test(config, args, env, poses, output):
    import torch
    from eval import Evaluator
    from models.act import ACTPolicy
    from PIL import Image

    checkpoint_path = output / "act_pilot.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["updates"] != config["train_steps"] or checkpoint["args"] != vars(args):
        raise ValueError("Checkpoint bu B2 eğitim ayarlarıyla eşleşmiyor.")
    train = json.loads((output / "train.json").read_text())
    policy = ACTPolicy(args).cuda()
    policy.load_state_dict(checkpoint["model"], strict=True)
    policy.eval()

    class CheckedEvaluator(Evaluator):
        def _render_cam_image(self, camera_pose):
            rgb = super()._render_cam_image(camera_pose)
            if self.frame_count == 0:
                state = np.asarray(self.env.sim.get_state().flatten(), dtype="<f8")
                self.initial_state_sha256 = hashlib.sha256(state.tobytes()).hexdigest()
            check = pilot.inspect_rgb(rgb)
            if check["flags"]:
                file = output / f"bad_rgb_seed_{self.scene_seed}_{self.frame_count:03d}.png"
                Image.fromarray(rgb).save(file)
                raise ValueError(f"Şüpheli test RGB: {check['flags']}. Kare: {file}")
            self.frame_count += 1
            return rgb

    evaluator = CheckedEvaluator(env, checkpoint["norm_stats"], args.dataset_path, args)
    evaluator.camera_poses_by_name["b2_test"] = poses
    report_path = output / "b2_report.json"
    report = {
        "status": "running",
        "variant": "B2",
        "train_seed": args.seed,
        "train_demos": args.num_episodes,
        "batch_size": args.batch_size,
        "updates": checkpoint["updates"],
        "backend": config["render_backend"],
        "rollout_max_steps": args.eval_max_steps,
        "checkpoint": checkpoint_path.name,
        "train_seconds": train["total_seconds_with_checkpoint"],
        "torch_peak_gib": train["torch_peak_gib"],
        "test_pairs": config["test_pairs"],
        "episodes": [],
    }
    pilot.save_json(report_path, report)
    state_digests = set()
    for index, pair in enumerate(config["test_pairs"]):
        seed = pair["scene_seed"]
        random.seed(seed)
        evaluator.scene_seed = seed
        evaluator.frame_count = 0
        # Save the first episode's video, while checking all policy input images.
        evaluator.eval_save_n_video = seed + 1 if index == 0 else 0
        prefix = f"rollout_seed_{seed}"
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            metrics, success, steps = evaluator.evaluate(
                policy=policy, save_path=str(output), video_prefix=prefix,
                pose_name="b2_test", episode_num=seed,
            )
        torch.cuda.synchronize()
        rewards = metrics["max_rewards"]
        if steps < 1 or len(rewards) != steps or not np.isfinite(rewards).all():
            raise ValueError(f"Seed {seed}: geçerli rollout kaydı oluşmadı.")
        digest = evaluator.initial_state_sha256
        if digest in state_digests:
            raise ValueError(f"Seed {seed}: tekrar eden başlangıç durumu.")
        state_digests.add(digest)

        video = None
        if index == 0:
            path = output / f"{prefix}_b2_test_success_{bool(success)}.mp4"
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError("İlk test videosu oluşturulamadı.")
            video = path.name
        result = {
            **pair,
            "initial_state_sha256": digest,
            "steps": steps,
            "rgb_frames_checked": evaluator.frame_count,
            "task_success": bool(success),
            "max_reward": float(max(rewards)),
            "seconds": round(time.perf_counter() - started, 2),
            "video": video,
        }
        report["episodes"].append(result)
        pilot.save_json(report_path, report)
        print(json.dumps(result), flush=True)

    successes = sum(row["task_success"] for row in report["episodes"])
    total = len(report["episodes"])
    report.update(status="complete", success_count=successes, total_rollouts=total,
                  success_rate=successes / total)
    pilot.save_json(report_path, report)
    print(f"B2 test tamamlandı: {successes}/{total} ({100 * successes/total:.1f}%).", flush=True)


def main():
    from utils import set_seed

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "test"))
    parser.add_argument("config", type=Path)
    options = parser.parse_args()
    output = options.config.parent
    config = json.loads(options.config.read_text())
    pilot.require_render_pass(config, Path(pilot.__file__).parent)
    set_seed(config["seed"])
    args = pilot.act_args(config, config["dataset_path"])
    poses = test_poses(args, config["test_pairs"])
    env = pilot.build_environment(args.dataset_path)
    try:
        if options.stage == "train":
            pilot.train_act(args, env, config, output)
        else:
            run_test(config, args, env, poses, output)
    finally:
        env.close()


if __name__ == "__main__":
    main()
""", encoding="utf-8")


def run_b2(stage):
    result_path = B2_DIR / ("train.json" if stage == "train" else "b2_report.json")
    log_path = B2_DIR / f"{stage}.log"
    result_path.unlink(missing_ok=True)
    with log_path.open("w", encoding="utf-8") as log, subprocess.Popen(
        [str(PYTHON), str(B2_WORKER), stage, str(B2_CONFIG_PATH)],
        cwd=POLICY_DIR, env=child_env, text=True, bufsize=1,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as process:
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if stage == "train" and line.startswith('{"step":'):
                    step = json.loads(line)["step"]
                    if step != 1 and step != b2_config["train_steps"] and step % 50:
                        continue
                print(line, end="", flush=True)
            status = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if status != 0:
        raise RuntimeError(f"B2 {stage} durdu ({status}). Log: {log_path}")
    return json.loads(result_path.read_text())


print("B2 çıktı klasörü", B2_DIR, flush=True)
b2_training = run_b2("train")
print("Eğitim tamamlandı.", len(b2_training["steps"]), "güncelleme")
print("Checkpoint", B2_DIR / "act_pilot.pt")
