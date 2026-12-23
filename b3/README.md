# B3 · pose-noise augmentation (Madina)

B3 trains ACT with Plücker conditioning while the pose used for the ray map is perturbed. RGB is always rendered from the true camera. Everything else matches B2: data, model, batch 70, lr 2e-5, fp32, proprio dropped, 20k epochs.

## Where the code lives

The code runs from the fork https://github.com/madinansar/CamPoseOpensource, branch `b3-pose-noise`. That branch is the original CamPose code (commit `e064710`) plus the B3 changes. The notebooks clone it, so the fork is the source of truth. The links below go to the fork.

| File | What it does |
|---|---|
| [`pose_noise.py`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/policy_robosuite/pose_noise.py) | Noise model: t' = t + R_wb·δ (base axes), R' = R·exp([ω]×) (camera axes). Clean with probability p_clean, otherwise draws σ_t and σ_r. One draw per (episode, view), re-drawn each epoch. Keyed RNG, so the global RNG is never touched. |
| [`utils.py`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/policy_robosuite/utils.py), [`train.py`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/policy_robosuite/train.py) | Changes to `utils.py` and `train.py`. Loader hook: only the ray map gets the noisy pose. `--pose_noise*` flags. Exact resume (RNG state saved in checkpoints). Per-epoch re-draw. |
| [`tests/test_pose_noise.py`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/policy_robosuite/tests/test_pose_noise.py) | 17 CPU unit tests. Zero noise gives a bit-identical ray map. Magnitudes, units, axes, keying. The uniform option reproduces the original sampler draw for draw. |
| [`tools/map_reliance.py`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/policy_robosuite/tools/map_reliance.py) | Does a checkpoint use its ray map? Measures the paired rise in action error on held-out frames when the ray-map pose is wrong. No rollouts. |
| [`tools/check_pose_noise.py`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/policy_robosuite/tools/check_pose_noise.py), [`gpu_profile.py`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/policy_robosuite/gpu_profile.py) | Loader/ray-map visual check; GPU check (T4 runs fp32). |

## Runs and results

| Run | Noise on noisy episodes | Clean episodes | Result (held-out cameras) |
|---|---|---|---|
| B3 seed 0 ([train](b3_seed0_train_done.ipynb), [eval](b3_seed0_20k_eval.ipynb)) | σ_t ~ U[0, 5] cm, σ_r ~ U[0, 5]° | 25% | **~36% under every noise level** (35–39%) |
| B4 seed 0 (Hasan, same noise) | same | 25% | ~31–38%, also flat |
| B2 (reference) | none | 100% | ~58% clean, falls to ~29.5% at σ_r = 5°, ~15% at 10° |
| B1 (reference) | no camera input | n/a | ~28% |
| **B3log seed 0 (training now)** ([notebook](b3log_seed0_train.ipynb)) | **log σ ~ U[log 0.1, log 5]** for both, cm and ° | **30%** | pending |

B2 and B1 values are approximate, read from the team's noise-test figure.

### Why the first B3 (and B4) came out flat

σ is a per-axis standard deviation, so the actual error is about 1.6σ. With σ_r uniform up to 5°, the median actual rotation error was 3.4°. B2's own curve shows the ray map is already badly degraded at σ_r = 2°. About 43% of the training samples had a strongly wrong map (actual error > 3.2° or > 8 cm), and only about 34% had a clean or nearly clean one. The policy learned to ignore the ray map: it ends up slightly above B1 at every noise level. B4 was trained on the same distribution and also stayed flat, even though its eval feeds the matching σ.

### What B3log changes

Same 0–5 cm / 0–5° range, but σ is drawn log-uniformly: most errors are small and a thin tail reaches 5. That gives:

| Training samples by actual error | Clean | Small (< 1.6° and < 3.2 cm) | Moderate | Strongly wrong (> 3.2° or > 8 cm) |
|---|---|---|---|---|
| Uniform σ, p_clean 0.25 (first B3/B4) | 25% | 9% | 23% | 43% |
| **Log-uniform σ, p_clean 0.3 (B3log)** | 30% | 34% | 19% | 17% |

The median actual rotation error drops from 3.4° to 1.0°. Flags: `--pose_noise_sigma_dist loguniform --pose_noise_sigma_log_min 0.1 --pose_noise_p_clean 0.3 --pose_noise_sigma_t_max_cm 5 --pose_noise_sigma_r_max_deg 5`.

**For B4:** the proposal says both augmented variants use the same distribution. To compare B3log with B4, B4 needs the same rule: p_clean 0.3, and σ = exp(U[log 0.1, log 5]) for σ_t (cm) and σ_r (deg). This is a change from the proposal's uniform σ, justified by the flat B3/B4 results above. Team decision.

## Notebooks (Colab; Runtime → Run all)

| Notebook | What it does |
|---|---|
| [`b3log_seed0_train.ipynb`](b3log_seed0_train.ipynb) | Trains `B3log_seed_0` to 20k epochs (about 9.5 h on an L4). Resumes after a disconnect. Weight snapshots every 1000 epochs. **At epoch 3000 it runs the map-reliance check by itself** (background, training continues) and prints whether B3log uses its map more than the first B3 did at the same epoch. |
| [`b3_noise_eval.ipynb`](https://colab.research.google.com/github/madinansar/CamPoseOpensource/blob/b3-pose-noise/colab/b3_noise_eval.ipynb) (fork) | The team's noise test (11 conditions, 100 held-out cameras, 18k/19k/20k), plus `wrong_cam` (ray map from another camera) and `zero_map`. Any variant via `VARIANTS`. |
| [`map_reliance_check.ipynb`](https://colab.research.google.com/github/madinansar/CamPoseOpensource/blob/b3-pose-noise/colab/map_reliance_check.ipynb) (fork) | Runs the map-reliance check separately, for any runs at the same epoch. |
| [`b3_loader_check_and_pilot_done.ipynb`](b3_loader_check_and_pilot_done.ipynb) | Earlier loader check and pilot (2 cm / 5°, 10k epochs, bf16; not used for results). |

Outputs go to `MyDrive/campose/team_setup/<run>/` on the runner's Google Drive.
