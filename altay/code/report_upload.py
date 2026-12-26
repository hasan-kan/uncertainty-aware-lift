"""Login machine, after the last job: sends the final test to W&B, so the whole team can use it.   python report_upload.py

Run "final_test": every table, success against the size of the error, and one artifact with all files of eval_report (raw attempts, poses, pictures).
Runs "POSE_finder_seed_1" and "_2": the training curves. The models themselves are uploaded by wandb_live.py."""
import csv
import json
import os

import report_test as r
import tune_common as t

os.environ.update(WANDB_SILENT="true", WANDB_CACHE_DIR="/tmp/wandb-cache-" + os.environ["USER"], WANDB_DATA_DIR="/tmp/wandb-data-" + os.environ["USER"])
import wandb  # noqa: E402

WHERE = dict(entity="robotic-term-project", project="campose-uncertainty", dir="/tmp")
TABLES = ("success", "success_by_epoch", "differences", "where_attempts_fail", "pose_finder_accuracy", "sigma_from_estimate")

settings = json.loads((r.OUT / "settings.json").read_text())
settings.pop("packages")
run = wandb.init(**WHERE, id="altay-final_test", name="final_test", group="final_test", job_type="eval", resume="allow", config=settings)
for name in TABLES:
    with open(r.OUT / f"{name}.csv", newline="") as f:
        head, *lines = csv.reader(f)
    run.log({name: wandb.Table(columns=head, data=lines)})
    if name == "success":
        for row in dict.fromkeys(x[0] for x in lines):
            for x in lines:
                if x[0] == row and x[2].startswith("average"):
                    run.summary[f"{row}/{x[2]}"] = float(x[3])
data = wandb.Artifact("final-test-results", type="results", description="Final test: 9 rows, 3 seeds, 3 epochs, 300 new scenes. all_attempts.csv has one line per attempt.")
for path in sorted(r.OUT.rglob("*")):
    if path.is_file() and not path.name.startswith(("part_", "poses_")):        # these are merged in all_attempts.csv and all_poses.csv
        data.add_file(str(path), name=str(path.relative_to(r.OUT)))
run.log_artifact(data).wait()
run.finish()
for seed in (1, 2):
    name = f"POSE_finder_seed_{seed}"
    lines = [json.loads(x) for x in (t.LIVE / f"{name}.jsonl").read_text().splitlines()]
    run = wandb.init(**WHERE, id=f"altay-{name}", name=name, group="final_test", resume="allow", config=lines[0].get("config", {}))
    run.define_metric("step")
    run.define_metric("*", step_metric="step")
    for line in lines:
        if "step" in line:
            run.log(line)
    run.finish()
print("ALL ON W&B")
