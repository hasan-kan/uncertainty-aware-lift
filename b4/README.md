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

The training job has a 30-hour limit and a cumulative goal of 20,000 epochs in `b4_config.json`. The runner saves every 250 epochs to alternating `resume_a.pt` and `resume_b.pt` files, and keeps separate checkpoints at 18,000, 19,000, and 20,000 for evaluation. After an interruption, resubmit the training job to resume from the latest readable checkpoint. Read progress in `b4-train-<job-id>.log`.

## Outputs

Keep checkpoints, demonstration data, environments, and raw logs in the run storage. The single diagnostic rollout checks that the model receives the uncertainty inputs. The held-out rollout suite measures task success.
