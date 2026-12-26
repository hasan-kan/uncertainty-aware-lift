"""Runs on Altay's LOGIN machine, because the computing machines have no internet. It only copies data.

python wandb_live.py metrics      sends the current runs' results to W&B while they run
python wandb_live.py models       uploads every checkpoint to W&B, checks the copy, and frees disk space when needed
python wandb_live.py get PATH     brings one uploaded file back from W&B into live/restore/"""
import base64
import hashlib
import json
import os
import subprocess
import sys
import time

import last_common as l
import tune_common as t
import b3_common as c

WHERE = dict(entity="robotic-term-project", project="campose-uncertainty")
os.environ.update(WANDB_CACHE_DIR="/tmp/wandb-cache-" + os.environ["USER"], WANDB_DATA_DIR="/tmp/wandb-data-" + os.environ["USER"],
                  WANDB_SILENT="true")
import wandb  # noqa: E402

UPLOADED, ON_PC = t.LIVE / "uploaded.txt", t.LIVE / "on_pc.txt"     # lines: md5 path
FREE_ABOVE_GB = 14.0            # of the project's 25 GB
WITHOUT_PC_ABOVE_GB = 20.5      # above this, one verified copy on W&B is enough to free space here


def metrics():
    open_runs, finished = {}, set()
    while len(finished) < len(l.LOGS):
        for run in l.LOGS:
            source, mark = t.LIVE / f"{run}.jsonl", t.LIVE / f"{run}.sent"
            if run in finished or not source.exists():
                continue
            with open(source) as f:
                lines = [x for x in f.readlines() if x.endswith("\n")]
            if run not in open_runs:
                wb = wandb.init(**WHERE, id=f"altay-{run}", name=run, group="last_training", resume="allow", dir="/tmp",
                                config=json.loads(lines[0]).get("config", {}), reinit="create_new")
                axis = "epoch" if run in l.RUNS else "error_level"
                wb.define_metric(axis)
                wb.define_metric("*", step_metric=axis)
                open_runs[run] = wb
                print("W&B live:", run, wb.url, flush=True)
            sent = int(mark.read_text()) if mark.exists() else 0
            for line in lines[sent:]:
                row = json.loads(line)
                if {"epoch", "step", "error_level"} & row.keys():
                    open_runs[run].log(row)
                if row.get("finished"):
                    finished.add(run)
            mark.write_text(str(len(lines)))
            if run in finished:
                open_runs[run].finish()
        time.sleep(10)
    print("all runs finished", flush=True)


def listed(path):
    return dict(reversed(x.split(" ", 1)) for x in path.read_text().splitlines()) if path.exists() else {}


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def tested(name):
    """Is this file no longer needed by a job?"""
    run = name.split("/")[1].removesuffix(".pt")
    if run in l.RUNS:
        if t.finished(run):
            return not run.startswith("B2_rerun") or name.startswith("resume/") or not name.endswith("_15000.pt") or t.finished(run.replace("B2_rerun", "B3_max5"))
        epoch = None if name.startswith("resume/") else int(name.rsplit("_", 1)[1][:-3])
        if epoch is None or run.startswith("B2_rerun") and epoch == 15_000 or run.startswith("B3_max5") and epoch in l.MAX5_EPOCHS:
            return False
        if "ft_altay" in run and epoch in l.TESTED:
            curve = c.HERE / "eval_last_peak" / run / "peak.csv"
            return curve.exists() and any(x.startswith(f"{epoch},") for x in curve.read_text().splitlines())
        return True
    if run in t.RUNS:               # tested once; the final tests ask for it again through need.txt
        curve = t.OUT / run / "check.csv"
        epoch = name.rsplit("_", 1)[1][:-3] if name.startswith("weights/") else None
        return t.finished(run) if epoch is None else curve.exists() and any(x.startswith(f"{epoch},") for x in curve.read_text().splitlines())
    if name in t.NEEDED:
        return all(t.finished(f"B4_{x}") for x in t.COMBOS["mixes"])
    if run == "POSE_finder":
        return all(t.finished(f"B4_{x}") for x in t.COMBOS["corrected"])
    if run == "B4_blend":
        return all(t.finished(f"B4_contest_{x}") for x in t.CONTEST)
    if "_seed_" in run:
        return (c.HERE / "eval_seeds" / "summary.csv").exists()
    return True


def models():
    wb = wandb.init(**WHERE, id="altay-model-uploads", name="model_uploads", job_type="upload", resume="allow", dir="/tmp")
    active = lambda: not all(t.finished(r) for r in l.LOGS)
    idle, rounds = 0, 0
    while idle < 6:
        done, busy = listed(UPLOADED), False
        files = sorted(c.WEIGHTS.glob("*/*.pt"), key=lambda p: (p.parent.name not in l.RUNS, "_seed_" not in p.name, p.name))
        for path in [*files, *sorted(c.RESUME.glob("*.pt"))]:
            name = str(path.relative_to(c.HERE))
            if name in done:
                continue
            if path.parent == c.RESUME and not tested(name):     # still being rewritten by its run
                continue
            try:
                digest = md5(path)
                label = path.stem.rsplit("_epoch_", 1)
                kind = ("model", f"{label[0]}-weights", [f"epoch_{label[1]}"]) if len(label) == 2 else \
                    ("model", f"{path.stem}-weights", []) if name.startswith("weights/") else ("checkpoint", f"{path.stem}-resume", [])
                artifact = wandb.Artifact(kind[1], type=kind[0], metadata={"file": name, "md5": digest})
                artifact.add_file(str(path), name=path.name, skip_cache=True, policy="immutable")
                wb.log_artifact(artifact, aliases=["latest", *kind[2]]).wait()
                copy = wandb.Api().artifact(f"{WHERE['entity']}/{WHERE['project']}/{artifact.name}")
                if base64.b64decode(copy.manifest.entries[path.name].digest).hex() != digest:
                    raise RuntimeError("checksum on W&B differs")
                with open(UPLOADED, "a") as f:
                    f.write(f"{digest} {name}\n")
                print(time.strftime("%H:%M"), "uploaded", name, flush=True)
                busy = True
            except Exception as error:      # keep the file and try again in the next round
                print(time.strftime("%H:%M"), "upload failed", name, repr(error), flush=True)
        needed = set((t.LIVE / "need.txt").read_text().split()) if (t.LIVE / "need.txt").exists() else set()
        for name in needed:
            if not (c.HERE / name).exists() and name in done:
                try:
                    get(name)
                    (t.LIVE / "restore" / name.split("/")[-1]).replace(c.HERE / name)
                    print("brought back", name, flush=True)
                except Exception as error:
                    print("could not bring back", name, repr(error), flush=True)
        done, on_pc = listed(UPLOADED), listed(ON_PC)
        used = lambda: int(subprocess.run(["du", "-s", "--block-size=1", str(c.HERE)], capture_output=True, text=True).stdout.split()[0]) / 1e9
        rounds += 1
        size = used() if rounds % 10 == 1 else 0        # measuring the folder takes a while, so every 10 minutes
        for name in done:
            path = c.HERE / name
            if size <= FREE_ABOVE_GB:
                break
            if not path.exists() or name in needed:
                continue
            if not tested(name):
                continue
            if on_pc.get(name) == done[name] or size > WITHOUT_PC_ABOVE_GB:
                size -= path.stat().st_size / 1e9
                path.unlink()
                print(time.strftime("%H:%M"), f"freed {name} (copy checked), now {size:.1f} GB", flush=True)
        idle = 0 if busy or active() else idle + 1
        time.sleep(60)
    wb.finish()


def get(name):
    """One file back from W&B, checksum verified."""
    digest, stem = listed(UPLOADED)[name], name.split("/")[-1].removesuffix(".pt")
    label = stem.rsplit("_epoch_", 1)
    which = f"{label[0]}-weights:epoch_{label[1]}" if len(label) == 2 else f"{stem}-{'weights' if name.startswith('weights/') else 'resume'}:latest"
    folder = t.LIVE / "restore"
    wandb.Api().artifact(f"{WHERE['entity']}/{WHERE['project']}/{which}").download(root=str(folder), skip_cache=True)
    assert md5(folder / f"{stem}.pt") == digest


if __name__ == "__main__":
    t.LIVE.mkdir(exist_ok=True)
    {"metrics": metrics, "models": models, "get": get}[sys.argv[1]](*sys.argv[2:])
