# B4 · Randomized Lift · seed 0

B4 trains ACT on perturbed Plücker maps and adds the two per-axis pose-noise standard deviations to the robot-state input. The seed-0 run uses a batch size of 70, FP32, translation and rotation scale limits of 5 cm and 5°, and a 25% clean-episode probability. The two uncertainty features are appended after the proprioception mask used for B1 and B2.

## Kaggle

Import [the Kaggle notebook](notebooks/B4_seed_0_kaggle.ipynb), select a T4 GPU runtime, and attach the original `liftrand_eef_delta.hdf5` dataset. The default smoke test runs three optimizer updates and one diagnostic rollout. For longer runs, set `SMOKE_TEST = False` and use `TRAIN_EPOCHS` as the cumulative target. Attach the output of the preceding version to resume from its checkpoint.

## Colab

Import [the Colab continuation notebook](notebooks/B4_seed_0_colab_resume.ipynb) and connect to a GPU. Place the input `checkpoint.pt` and the original demonstration file in `My Drive/campose_b4/`. The notebook embeds the [RGB recovery helper](colab/colab_b4_rgb_recovery.py) and [OSMesa readback fix](colab/lift_osmesa_readback.py). Run the setup cells and look for `COLAB CHECK PASS` before starting training. After a runtime disconnect, rerun setup and keep the desired cumulative target in `TRAIN_EPOCHS`. The runner restores the newest readable checkpoint.

## UHeM Altay

Transfer the `b4/` directory with its structure intact. From `b4/altay/`, stage `liftrand_eef_delta.hdf5` and the **11,750-epoch Colab checkpoint** as `checkpoint.pt`. The package uses both helpers from the adjacent `colab/` directory. The setup step fetches the pinned CamPose source, the Python environment, and ResNet weights.

```bash
bash prepare_altay.sh
```

After `ALTAY SETUP READY`, submit the short GPU test. It loads the model and optimizer and runs one update at batch size 70.

```bash
sbatch b4_check.slurm
```

Look for `Resumed B4 at epoch 11750, update 35250` and `ALTAY CHECK PASS` in `b4-check-<job-id>.log`. After the test passes, submit the training job from the same directory.

```bash
sbatch b4_train.slurm
```

Both scripts request one A100 in `a100q` for project `ul0001`. Adjust the account to your UHeM project when running under a different allocation. Submit one training job per run directory.

The training job has a 30-hour limit and a cumulative goal of 20,000 epochs in `b4_config.json`. Every 250 epochs, the runner writes the newest training state to `checkpoint_latest.pt` and keeps the preceding state in `checkpoint_previous.pt`. Evaluation snapshots use their epoch in the filename, such as `epoch_20000.pt`. After an interruption, resubmit the training job to resume from the latest readable checkpoint. The runner also reads the earlier `resume_a.pt` and `resume_b.pt` files. Read progress in `b4-train-<job-id>.log`.

### Fresh seed-0 run and H200 continuation

Place `campose_b4.py` and `prepare_altay_seed0_fresh.sh` in a new run directory. Run the setup script there with the path to a prepared B4 seed-1 run. It reuses the environment and training assets and retains the 18k, 19k, and 20k snapshots. Run the A100 pilot and training jobs from the new directory.

```bash
bash prepare_altay_seed0_fresh.sh "$HOME/b4-altay-seed1"
sbatch b4_check.slurm
```

For an H200 continuation, prepare another run directory the same way, copy `b4_h200.slurm` into it, and submit it with the path to the A100 seed-0 run. The H200 job copies the latest available resume checkpoint at startup and writes subsequent checkpoints in its own directory.

```bash
sbatch b4_h200.slurm "$HOME/b4-altay-seed0-fresh"
```

### Evaluation

In a prepared B4ft directory with `epoch_3000.pt` and the B4ft configuration as `b4_config.json`, submit `sbatch b4_eval.slurm --epochs 3000 --map-controls --output-dir b4ft_eval_3000` to include wrong-camera and zero-map controls in the noise test.

For a clean, paired comparison, copy `b4_seed_compare.py` and `b4_seed_compare.slurm` into a prepared B4 Altay directory and submit the following job from there. Use `--seed1-dir` in place of `--repeat-seed0-dir` to compare different seeds. The job verifies the same initial simulator state and RGB frame across all six checkpoints on each of 100 held-out camera views. It writes `clean_summary.csv` and `clean_rollouts.csv` under `b4_seed_clean_comparison-<job-id>/`.

```bash
sbatch b4_seed_compare.slurm --seed0-dir "$HOME/b4-altay" \
  --repeat-seed0-dir "$HOME/b4-altay-seed0-h200"
```

## Outputs

Keep checkpoints, demonstration data, environments, and raw logs in the run storage. The single diagnostic rollout checks that the model receives the uncertainty inputs. The held-out rollout suite measures task success.
