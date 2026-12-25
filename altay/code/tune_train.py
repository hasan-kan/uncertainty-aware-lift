"""Train one tuning run on one GPU.   python tune_train.py RUN WORKERS

EVERY checkpoint (each 1000 epochs) is saved and kept, and tested right away. A restarted job continues from the last save."""
import csv
import errno
import os
import subprocess
import sys
import time

import b3_common as c
import b3_train as b3
import tune_common as t


def save(path, data):
    """A full disk must not kill the run: wait for the login machine to free space."""
    for _ in range(240):
        try:
            return b3.save(path, data)
        except (OSError, RuntimeError) as error:
            if getattr(error, "errno", None) not in (errno.ENOSPC, errno.EDQUOT) and "writ" not in str(error):
                raise
            print(f"cannot save {path.name}: {error!r}, trying again in 60 s", flush=True)
            path.with_suffix(".part").unlink(missing_ok=True)
            time.sleep(60)
    raise SystemExit(f"no space for {path}")


def rows(run, mode):
    path = t.folder(run, mode) / f"{mode}.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {int(r["epoch"]): float(r["mean"]) for r in csv.DictReader(f)}


def test(run, epoch, mode="check"):
    if epoch in rows(run, mode):
        return
    path = t.weights(run, epoch)
    if not path.exists():           # it was moved to W&B to free space: ask the login machine to bring it back
        with open(t.LIVE / "need.txt", "a") as f:
            f.write(f"{path.relative_to(c.HERE)}\n")
        for _ in range(120):
            if path.exists():
                break
            time.sleep(60)
    done = subprocess.run([sys.executable, "-u", str(c.HERE / "tune_eval.py"), mode, run, str(epoch), "15"])
    if done.returncode:
        print(f"[{run}] {mode} failed at epoch {epoch}; it is repeated at the end", flush=True)


def finish(run):
    """Repeat failed tests, then test the best epoch and its two neighbours on the 300 scenes that were not used to choose them."""
    for epoch in t.test_epochs(run):
        test(run, epoch)
    found = {epoch: mean for epoch, mean in rows(run, "check").items() if epoch > t.START}
    if any(epoch not in rows(run, "check") for epoch in t.test_epochs(run)):
        raise SystemExit("some tests are missing")

    window = lambda epoch: (epoch - t.EVERY, epoch, epoch + t.EVERY)
    best = max((x for x in found if all(y in found for y in window(x))), key=lambda x: sum(found[y] for y in window(x)))
    print(f"[{run}] chosen epochs {window(best)}", flush=True)
    for epoch in window(best):
        test(run, epoch, "confirm")
    last = rows(run, "confirm")
    if any(epoch not in last for epoch in window(best)):
        raise SystemExit("the final test is missing")
    for mode in t.TOLD if run.startswith("B4") else ():
        test(run, best, mode)
        if best not in rows(run, mode):
            raise SystemExit(f"the test {mode} is missing")
    print(f"[{run}] FINAL average of the three epochs on the other 300 scenes: {100 * sum(last[x] for x in window(best)) / 3:.1f}%", flush=True)
    t.log(run, {"finished": True})


def main(run, workers):
    import torch
    from torch.utils.data import DataLoader
    from cam_embedding import PluckerEmbedder

    torch.backends.cudnn.allow_tf32 = False
    largest = t.RUNS[run][0]
    source = c.load_weights(t.weights(run, t.START))
    assert source["variant"] == "B2" and int(source["epoch"]) == t.START
    config, stats = {**source["config"], "lr": t.LR}, source["dataset_stats"]
    torch.manual_seed(0)
    policy = t.policy_class(run)(c.args_from(config)).cuda()
    optimizer = policy.configure_optimizers()
    resume = c.RESUME / f"{run}.pt"
    if resume.exists():
        saved = c.load_weights(resume)
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch = saved["epoch"]
    else:
        missing, extra = policy.load_state_dict(source["model_state_dict"], strict=False)
        assert not extra and all(k.startswith(("film.", "token.")) for k in missing) and bool(missing) == run.startswith("B4"), missing
        epoch = t.START
        t.log(run, {"config": {"start": "B2 seed 0 at 15k", "end_epoch": t.END, "learning_rate": t.RUNS[run][1], "lr": t.LR,
                               "largest_error_cm_and_deg": largest, "clean_prob": c.CLEAN_PROB, "noise_ramp_epochs": c.RAMP,
                               "test": "100 scenes x 5 error levels every 1000 epochs"}})
    del source
    print(f"[{run}] largest error {largest}, {t.RUNS[run][1]} learning rate, from epoch {epoch}", flush=True)
    for tested in t.test_epochs(run):
        if tested <= epoch:
            test(run, tested)
    loader = None
    if epoch < t.END:
        loader = iter(DataLoader(b3.RenderedFrames(largest, stats), batch_sampler=b3.EpochBatches(epoch, t.END),
                                 num_workers=workers, multiprocessing_context="spawn", worker_init_fn=b3.limit_threads,
                                 prefetch_factor=2, pin_memory=True, timeout=600))
    embedder = PluckerEmbedder(img_size=256, device="cuda")
    policy.train()
    while epoch < t.END:
        torch.manual_seed(epoch)
        losses, blank, lr = [], 0, t.learning_rate(run, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        for _ in range(3):
            batch = next(loader)
            sigma = batch.pop("sigma")
            blank += int(batch.pop("blank").sum())
            out = policy({**b3.model_input(batch, embedder), "sigma": sigma})     # B3 ignores sigma
            if not torch.isfinite(out["loss"]):
                raise RuntimeError(f"loss is not finite at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(torch.stack([out["loss"].detach(), out["l1"].detach()]))
        epoch += 1
        if epoch % 10 == 0:
            loss, l1 = torch.stack(losses).mean(0).tolist()
            t.log(run, {"epoch": epoch, "train_loss": loss, "train_l1": l1, "lr": lr, "blank_images": blank,
                        "noise_limit": largest * c.strength(epoch - 1)})
            if epoch % 100 == 0:
                print(f"[{run}] {time.strftime('%H:%M')} epoch {epoch} loss {loss:.4f} lr {lr:.1e} blank {blank}", flush=True)
        if epoch % t.EVERY == 0:
            save(t.weights(run, epoch), {"variant": run, "epoch": epoch, "config": config, "dataset_stats": stats,
                                         "sigma_max": largest, "model_state_dict": policy.state_dict()})
        if epoch % 250 == 0:
            save(resume, {"epoch": epoch, "model": policy.state_dict(), "optimizer": optimizer.state_dict()})
        if epoch % t.EVERY == 0:
            test(run, epoch)
    finish(run)
    print(f"[{run}] FINISHED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
    sys.stdout.flush()
    os._exit(0)
