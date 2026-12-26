# B3, B4 and pose correction on UHeM Altay (Fuat)

Training and evaluation of B1, B2, B3 and B4 on the A100 nodes, plus a pose finder that corrects the camera pose for B2.

> **For the report, use [`final_test/`](final_test): all final numbers, figures, answers to the research questions and limits.**
> The rest of this page describes the earlier development tests. Their scenes are different, so do not mix the numbers.

| Folder | Content |
|---|---|
| [`final_test/`](final_test) | **Final test of B1 to B4 and the pose finder, three seeds, 300 new scenes** |
| [`code/`](code) | Training, evaluation, Slurm jobs and graph scripts |
| [`results/`](results) | One row per rollout (`rollouts.csv`) and summary tables |
| [`graphs/`](graphs) | Figures made from `results/` |

Model weights are not in git. They are on W&B: `robotic-term-project/campose-uncertainty`.

## Earlier results on development scenes

Lift success in %, with position and rotation error together (cm and degrees, standard deviation per axis). Every scene has a new object position and a camera not used in training.

| Model | Scenes | 0 | 1 | 2 | 5 | 10 | Average |
|---|---|---|---|---|---|---|---|
| B2, 3 seeds, 20k | 400 | 55 | 52 | 42 | 21 | 9 | 36 |
| **B2 + pose finder**, σ known, same 3 seeds | 400 | **55** | **56** | **56** | **53** | **54** | **55** |
| B2 + pose finder, σ unknown, same 3 seeds | 400 | 53 | 53 | 53 | 54 | 53 | 53 |
| B2, seed 0, 20k | 300 | 56 | 55 | 42 | 21 | 9 | 36 |
| `B3_max3_shrink`, 20k–22k | 300 | 49 | 47 | 44 | 34 | 20 | 39 |
| `B3_max5_shrink`, 19k–21k | 300 | 46 | 47 | 44 | 37 | 25 | 40 |
| `B4_max5_sigma`, 18k–20k | 300 | 48 | 47 | 44 | 33 | 21 | 39 |

- The pose finder adds 18.8 points on average over B2 (95% range 16.2 to 21.5, resampling scenes).
- Noise training (B3) helps at large errors and costs success at small ones. The noise limits and learning rates tested end up nearly equal.
- σ inside the network adds +0.5 over the same B3 at the same epochs (−1.2 to +2.1), so no gain is shown.

**Limits:** in this table, B3, B4 and the pose finder have one training seed (three in the final test). The pose finder was trained on about 2.3 million simulated images with exact camera poses, and its only fixed references are the robot and the table height (the visible table sheet and the floor move at random). These are development scenes, not a final test.

## Models

| Name | Start | Noise in training |
|---|---|---|
| `B3_max2`, `B3_max3`, `B3_max5` | B2 at 15k, to 30k | up to 2, 3 or 5 cm and degrees, 30% clean episodes, growing slowly |
| `*_shrink`, `*_const` | B2 at 15k, to 26k or 27k | same, with a shrinking or constant learning rate; every checkpoint kept |
| `B2_more`, `B2_more_const` | B2 at 15k | none (control for longer training) |
| `B4_max5_sigma` | B2 at 15k, to 26k | as `B3_max5_shrink`, plus σ scaling and shifting the ray-map features |
| `B3_max5_seed_1`, `_2` | B2 seed 1 or 2 at 15k, to 23k | as `B3_max5_shrink` |
| `B3ft_altay_seed_0`, `_1`, `_2` | B2 of that seed at 20k, 5k more epochs | log-uniform 0.1 to 5 cm and degrees at once, 30% clean. **B3 of the final test** (1k to 3k) |
| `B4ft_altay_seed_0`, `_1`, `_2` | the same | the same, plus σ as two extra inputs. **B4 of the final test** (1k to 3k) |

## Code

| Files | Purpose |
|---|---|
| `setup_env.sh`, `job_env.sh`, `b3_common.py` | Environment, renderer, noise model, shared settings |
| `seeds_*.py`, `seeds_*.slurm` | B1 and B2, seeds 1 and 2 |
| `b3_train.py`, `b3_eval.py`, `train.slurm`, `eval.slurm`, `submit.sh` | First B3 runs and the 400-scene evaluation |
| `tune_*.py`, `tune.slurm`, `train_next.slurm` | B3 and B4 runs with every checkpoint tested |
| `sigma_act.py` | B4: σ inside the network |
| `pose_finder.py` | Finds 40 fixed points in the first image and solves for the camera pose |
| `combo_eval.py` | B2 with corrected pose, and blends of B2 and B3 |
| `contest.py`, `contest.slurm`, `graph_contest.py` | Comparison of the B4 versions on 400 scenes |
| `last_*.py`, `last*.slurm`, `sigma_input.py`, `submit_last*.sh` | Last training runs: B3 and B4 with three seeds |
| `report_*`, `report.slurm`, `stage_report.sh`, `graph_report.py` | Final test, its tables, upload and figures |
| `wandb_live.py`, `wandb_upload.sh`, `live.sh`, `watch_and_download.sh` | Live results, uploads and checked downloads |
| `graph_*.py`, `pose_accuracy.py` | Figures and analysis from `results/` |

## Running

On Altay, copy the content of `code/` into one folder and put the demo file and the B1/B2 weights in its `input/` folder. Change the account (`#SBATCH -A`) to your own.

```bash
bash setup_env.sh
sbatch train_next.slurm
```

`tune_common.py` lists the runs of the latest job. The `*_const` runs and `B3_max2_shrink` came from an earlier version of that list, started with `tune.slurm`.

The figures need only `numpy` and `matplotlib`:

```bash
python code/graph_comparisons.py
python code/graph_results.py
```

## Results

| Folder | Test |
|---|---|
| `eval_dev` | B1, B2 and the first B3 runs, 400 scenes, last three checkpoints, 11 error conditions |
| `eval_seeds`, `eval_curve` | B1 and B2 seeds 1 and 2: final test, and success during training |
| `eval_tune` | Every checkpoint on scenes 0–99 (`check.csv`), chosen epochs on scenes 100–399 (`confirm.csv`) |
| `eval_contest` | Comparison of the B4 versions, 400 other scenes |
| `eval_last_peak` | `B3ft_altay` and `B4ft_altay` at 1k to 5k, 200 scenes |
| `eval_last_b3` | `B3ft_altay` against `B3_max5`, three seeds, 400 scenes |
| `eval_b4` | Pose finder and blends; `poses.csv` has the pose error before and after correction |

`graphs/3_*` and `graphs/4_*` compare with the published numbers of the regressor and B4ft. Those were tested on other scenes, so compare each model only with the B2 line in its own panel.
