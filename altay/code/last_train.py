"""Train one run of the last job on one GPU.   python last_train.py RUN WORKERS      (recipes: last_common.py)

Every checkpoint is saved and kept. A restarted job continues from the last save."""
import os
import subprocess
import sys
import time

import b3_common as c
import b3_train as b3
import last_common as l
import tune_common as t
from tune_train import save


class Batches:
    def __init__(self, run, first, end):
        self.run, self.first, self.end = run, first, end

    def __iter__(self):
        import numpy as np
        for epoch in range(self.first, self.end):
            key = l.loader_epoch(self.run, epoch)
            order = np.random.default_rng([1, key]).permutation(200)
            for i in range(0, 200, 70):
                yield [(key, int(demo)) for demo in order[i:i + 70]]

    def __len__(self):
        return 3 * (self.end - self.first)


def test(run, epoch):
    if subprocess.run([sys.executable, "-u", str(c.HERE / "last_eval.py"), "peak", run, str(epoch), os.environ.get("TEST_WORKERS", "15")]).returncode:
        print(f"[{run}] test failed at epoch {epoch}; it is repeated at the end", flush=True)


def main(run, workers):
    import torch
    from torch.utils.data import DataLoader
    from cam_embedding import PluckerEmbedder

    if t.finished(run):
        print(f"[{run}] already finished", flush=True)
        return
    torch.backends.cudnn.allow_tf32 = False
    (kind, seed), (begin, end), every = l.split(run), l.ENDS[l.split(run)[0]], l.SAVE_EVERY[l.split(run)[0]]
    fine_tune, resume = kind.endswith("ft_altay"), c.RESUME / f"{run}.pt"
    source = c.load_weights(l.start_file(run))
    if kind == "B3_max5":
        assert (source["variant"], source["seed"], source["epoch"]) == (f"B2_rerun_seed_{seed}", seed, 15_000)
    else:
        assert (source["variant"], int(source["epoch"])) == ("B2", 20_000) and (kind == "B2_rerun" or int(source["seed"]) == seed)
    config = {**source["config"], "seed": seed, "name": run, "lr": l.LR, "obs_dim": 9 if kind == "B4ft_altay" else 7}
    stats, largest = source["dataset_stats"], 0.0 if kind == "B2_rerun" else l.LARGEST
    assert source["config"]["use_plucker"] and source["config"]["lr"] == l.LR
    torch.manual_seed(seed)
    policy = l.policy_class(run)(c.args_from(config)).cuda()
    optimizer = policy.configure_optimizers()
    if resume.exists():
        saved = c.load_weights(resume)
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch = saved["epoch"]
        del saved
    else:
        epoch = begin
        if kind != "B2_rerun":
            from sigma_input import widen
            state = source["model_state_dict"]
            policy.load_state_dict(widen(state) if kind == "B4ft_altay" else state)
        t.log(run, {"config": {"start": "scratch" if kind == "B2_rerun" else str(l.start_file(run).name), "end_epoch": end, "seed": seed, "lr": l.LR,
                               "largest_error_cm_and_deg": largest, "clean_prob": c.CLEAN_PROB if largest else 1.0, "saved_every": every}})
    del source
    print(f"[{run}] from epoch {epoch} to {end}, largest error {largest}, GPU {torch.cuda.get_device_name(0)}", flush=True)
    loader = None
    if epoch < end:
        loader = iter(DataLoader(b3.RenderedFrames(largest, stats), batch_sampler=Batches(run, epoch, end), num_workers=workers,
                                 multiprocessing_context="spawn", worker_init_fn=b3.limit_threads, prefetch_factor=2,
                                 pin_memory=True, timeout=600))
    embedder = PluckerEmbedder(img_size=256, device="cuda")
    policy.train()
    while epoch < end:
        torch.manual_seed(l.loader_epoch(run, epoch))
        losses, sigmas, blank, lr = [], [], 0, l.learning_rate(run, epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        for _ in range(3):
            batch = next(loader)
            sigma = batch.pop("sigma")
            blank += int(batch.pop("blank").sum())
            out = policy({**b3.model_input(batch, embedder), "sigma": sigma})       # only B4 reads sigma
            if not torch.isfinite(out["loss"]):
                raise RuntimeError(f"loss is not finite at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(torch.stack([out["loss"].detach(), out["l1"].detach()]))
            sigmas.append(sigma)
        epoch += 1
        if epoch % 10 == 0:
            loss, l1 = torch.stack(losses).mean(0).tolist()
            s = torch.cat(sigmas)
            t.log(run, {"epoch": epoch, "train_loss": loss, "train_l1": l1, "lr": lr, "blank_images": blank, "mean_sigma_t_cm": s[:, 0].mean().item(),
                        "mean_sigma_r_deg": s[:, 1].mean().item(), "clean_share": (s == 0).all(1).float().mean().item()})
            if epoch % 100 == 0:
                print(f"[{run}] {time.strftime('%H:%M')} epoch {epoch} loss {loss:.4f} lr {lr:.1e} blank {blank} sigma {s.mean(0).tolist()}", flush=True)
        if epoch % every == 0:
            save(l.weights(run, epoch), {"variant": run, "seed": seed, "epoch": epoch, "config": config, "dataset_stats": stats,
                                         "sigma_max": largest, "model_state_dict": policy.state_dict()})
        if epoch % 250 == 0:
            save(resume, {"epoch": epoch, "model": policy.state_dict(), "optimizer": optimizer.state_dict()})
        if fine_tune and epoch in l.TESTED:
            test(run, epoch)
    if fine_tune:
        import last_eval
        for epoch in l.TESTED:
            if epoch not in last_eval.peak_rows(run):
                test(run, epoch)
        if set(l.TESTED) - set(last_eval.peak_rows(run)):
            raise SystemExit("some tests are missing")
    t.log(run, {"finished": True})
    print(f"[{run}] FINISHED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
    sys.stdout.flush()
    os._exit(0)
