"""Train B1 or B2 from scratch with another seed, on one GPU.   python seeds_train.py B2_seed_1 WORKERS

Same recipe as seed 0 on Kaggle: 20,000 epochs, constant learning rate 2e-5, batches of 70/70/60, fp32, joint state
zeroed, exact poses. The images are drawn by parallel processes, as in b3_train.py, whose loader is reused.
The seed changes the starting weights and every random choice (frames, cameras, crops, order, dropout).
Every 1000 epochs training pauses for a success check on 100 scenes without pose error (seeds_eval.py curve)."""
import csv
import os
import subprocess
import sys
import time

import b3_common as c
import b3_train as b3

END, KEEP, SAVE_EVERY, CHECK_EVERY = 20_000, (18_000, 19_000, 20_000), 250, 1000
LR = 2e-5


class SeedBatches:
    """Epoch numbers are shifted by a million per seed, so the shared loader makes different random choices."""

    def __init__(self, shift, first):
        self.shift, self.first = shift, first

    def __iter__(self):
        import numpy as np
        for epoch in range(self.first, END):
            order = np.random.default_rng([1, self.shift + epoch]).permutation(200)
            for i in range(0, 200, 70):
                yield [(self.shift + epoch, int(demo)) for demo in order[i:i + 70]]

    def __len__(self):
        return 3 * (END - self.first)


def success_check(run, epoch, weights, wb):
    """The last three checkpoints are kept and get the full test after training instead."""
    if epoch in KEEP or epoch == 0:
        return
    path = c.HERE / "weights_check" / f"{run}.pt"
    try:
        b3.save(path, {**weights, "epoch": epoch})
        subprocess.run([sys.executable, "-u", str(c.HERE / "seeds_eval.py"), "curve", run, str(epoch), "12"],
                       check=True, timeout=1800)
        with open(c.HERE / "eval_curve" / run / "curve.csv", newline="") as f:
            rate = {int(r["epoch"]): float(r["success"]) for r in csv.DictReader(f)}[epoch]
        c.log_wandb(wb, {"success_100_new_scenes": rate}, step=epoch)
        print(f"[{run}] epoch {epoch}: success {rate:.0%} on 100 new scenes", flush=True)
    except Exception as error:      # a failed check must not stop the training
        print(f"[{run}] success check failed at epoch {epoch}: {error!r}", flush=True)
    finally:
        path.unlink(missing_ok=True)


def main(run, workers):
    import torch
    from torch.utils.data import DataLoader
    from cam_embedding import PluckerEmbedder
    from models.act import ACTPolicy

    variant, seed = run.split("_seed_")
    final = c.WEIGHTS / run / f"{run}_epoch_{END}.pt"
    if final.exists():
        print(f"[{run}] already finished", flush=True)
        return
    torch.backends.cudnn.allow_tf32 = False
    source = c.load_weights(c.HERE / "input" / f"{variant}_seed_0_epoch_20000.pt")      # only its settings are used
    assert source["variant"] == variant
    config, stats = {**source["config"], "seed": int(seed), "name": run}, source["dataset_stats"]
    del source
    use_map = bool(config["use_plucker"])
    assert config["lr"] == LR and use_map == (variant == "B2"), config
    shift = int(seed) * 1_000_000
    torch.manual_seed(int(seed))
    policy = ACTPolicy(c.args_from(config)).cuda()
    optimizer = policy.configure_optimizers()
    resume, epoch = c.RESUME / f"{run}.pt", 0
    if resume.exists():
        saved = c.load_weights(resume)
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch = saved["epoch"]
    print(f"[{run}] ray map {use_map}, from epoch {epoch}, GPU {torch.cuda.get_device_name(0)}", flush=True)
    wb = c.start_wandb(run, {**config, "renderer": c.renderer_env()["MUJOCO_GL"], "machine": "altay"}, variant)
    loader = iter(DataLoader(b3.RenderedFrames(0.0, stats), batch_sampler=SeedBatches(shift, epoch), num_workers=workers,
                             multiprocessing_context="spawn", worker_init_fn=b3.limit_threads, prefetch_factor=2,
                             pin_memory=True, timeout=600))
    embedder = PluckerEmbedder(img_size=256, device="cuda")
    snapshot = lambda: {"variant": variant, "seed": int(seed), "epoch": epoch, "config": config, "dataset_stats": stats,
                        "model_state_dict": policy.state_dict()}
    policy.train()
    first, clock = epoch, time.time()
    while epoch < END:
        torch.manual_seed(shift + epoch)
        losses, blank = [], 0
        for _ in range(3):
            batch = next(loader)
            batch.pop("sigma")
            blank += int(batch.pop("blank").sum())
            data = b3.model_input(batch, embedder)
            if not use_map:
                data["image"][:, :, 3:] = 0       # as in the reference loader without camera conditioning
            out = policy(data)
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
            c.log_wandb(wb, {"train_loss": loss, "train_l1": l1, "train_kl": kl, "lr": LR, "blank_images": blank,
                             "sec_per_epoch": speed}, step=epoch)
            if epoch % 100 == 0 or epoch == first + 1:
                print(f"[{run}] epoch {epoch} loss {loss:.4f} blank {blank} {speed:.2f} s/epoch, "
                      f"{speed * (END - epoch) / 3600:.1f} h left", flush=True)
        if epoch in KEEP:
            b3.save(c.WEIGHTS / run / f"{run}_epoch_{epoch}.pt", snapshot())
        if epoch % SAVE_EVERY == 0 and epoch < END:
            b3.save(resume, {"epoch": epoch, "model": policy.state_dict(), "optimizer": optimizer.state_dict()})
        if epoch % CHECK_EVERY == 0:
            success_check(run, epoch, snapshot(), wb)
    resume.unlink(missing_ok=True)      # finished: the three final checkpoints are kept, the 0.8 GB resume file is not
    if wb is not None:
        wb.finish()
    print(f"[{run}] FINISHED at epoch {epoch}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
    sys.stdout.flush()
    os._exit(0)
