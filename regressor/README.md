# Pose-error regressor (RQ4) · Madina

A small network that estimates **how wrong the supplied camera pose is**, from what the camera sees. It does not
drive the robot. It has two outputs:

| Head | Predicts | Used for |
|---|---|---|
| magnitude (RQ4, proposal) | ê_t (cm), ê_r (deg): size of the pose error | σ̂ = a·ê, the σ input for **B4-estimated** |
| offset (extension) | δ̂ (cm), ω̂ (deg): the error itself | a corrected pose for **B2** ("B2 + correction") |

**Input:** one RGB frame rendered from the true camera, plus the Plücker ray map built from the supplied (possibly
wrong) pose, the same pair the policies see. A wrong pose makes the ray map disagree with the image; the network
learns to read that disagreement.

## Code and notebook

- Code: [`policy_robosuite/pose_regressor.py`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/policy_robosuite/pose_regressor.py)
  in the fork (branch `b3-pose-noise`), with 42 CPU unit tests in `policy_robosuite/tests/`.
  `PoseCorrector(path).estimate(frames, supplied_c2w)` returns the corrected pose and σ̂ for one episode.
- Notebook: [`pose_regressor_colab.ipynb`](pose_regressor_colab.ipynb) (Colab, L4), saved with the outputs of
  the run reported here (render check, training progress, results table, diagnostic and frame grids): renders the
  frames, trains, reports and runs the diagnostic below. Raw logs: `results/train.log`, `results/diagnose/diagnose.log`. Kaggle is not used: its OpenGL returned garbage frames, so the earlier
  Kaggle runs learned from the poses alone and are discarded.
- Trained weights (55 MB, not in git): `campose/team_setup/pose_regressor/regressor_early/pose_regressor.pt` on
  Madina's Drive; ask for access.

## Training setup

- Model: early fusion, one ImageNet ResNet-18 on the 9-channel stack (RGB + 6 Plücker channels, the B2 input layout),
  two linear heads.
- Data: 20,000 frames from demos 0–199, each rendered from a fresh camera drawn from the `train_cameras.json`
  distribution (2 timesteps per camera). A new pose error is drawn for every sample at every step.
- Training noise: log-uniform σ in [0.1, 10] cm / deg, 20% clean; same error model as B3/B4 (translation in
  robot-base axes, rotation in camera axes).
- Loss: SmoothL1 on magnitudes + SmoothL1 on offsets + 0.02 × reprojection error after correction (pixels).
- 20,000 steps, batch 64, AdamW, lr 3e-4 with cosine decay. Best validation step: 18,000.
- Validation: demos 200–209, 300 episodes × 3 frames, other fresh cameras (never the rollout `test_cameras.json`).
  One shared error per episode; predictions averaged over its 3 frames.

## Results

All numbers are on the validation set ([`results/regressor_report.csv`](results/regressor_report.csv)).
"σ per axis" conditions use the team noise test's convention (actual error ≈ 1.6σ).

### 1. Error size (RQ4): how accurately it predicts how wrong the pose is

Mean absolute error of ê vs a constant guess (the median error of the training noise):

| Condition | Rotation: ê_r error | constant guess | Translation: ê_t error | constant guess |
|---|---|---|---|---|
| B4's training noise (uniform 0–5, 25% clean) | **1.16°** | 2.66° | 2.26 cm | 2.63 cm |
| Regressor's training noise | **0.90°** | 2.29° | 2.50 cm | 2.74 cm |
| rot σ = 2° | 1.24° | 2.39° | | |
| rot σ = 5° | 2.05° | 7.14° | | |
| rot σ = 10° | 2.97° | 14.12° | | |
| trans σ = 5 cm | | | 6.26 cm | 7.09 cm |
| trans σ = 10 cm | | | 10.97 cm | 15.62 cm |

Rank correlation (Spearman) between ê and the true error size, on B4's noise: **0.86 for rotation**, 0.57 for translation.

**Answer to RQ4 (estimation part):** yes for rotation: the error size is clearly predictable from image + supplied
pose. Translation size is only weakly predictable.

### 2. σ̂ for B4-estimated

σ̂ = a·ê, with a fitted on B4's noise (out-of-fold RMSE in the same units as σ):

| | a | RMSE of σ̂ | constant guess | best possible (true error size known) |
|---|---|---|---|---|
| rotation (deg) | 0.532 | **1.38** | 1.65 | ≈ 0.97 |
| translation (cm) | 0.849 | 1.81 | 1.65 | ≈ 0.97 |

Rotation σ̂ recovers about 40% of what is achievable; translation σ̂ is no better than a constant. Note: σ is the
spread of the error distribution, not the error of one episode, so even a perfect error estimate gives σ only up
to RMSE ≈ 0.97. B4 ignores its σ input (see `b4/results/b4_seed0_ablation.png`), so B4-estimated is expected to
equal B4-given.

### 3. Pose correction (extension): error before → after correction (median)

| Supplied error | Rotation | Translation |
|---|---|---|
| clean | 0° → 0.03° | 0 → 0.05 cm |
| rot σ = 1° | 1.52° → 1.11° | |
| rot σ = 2° | 3.09° → 2.02° | |
| rot σ = 5° | 7.43° → **3.32°** | |
| rot σ = 10° | 14.29° → **4.69°** | |
| trans σ = 2 cm | | 3.16 → 3.10 cm |
| trans σ = 5 cm | | 7.78 → 7.59 cm |
| trans σ = 10 cm | | 16.35 → 14.73 cm |

Rotation errors are cut by 55–67% at 5–10°; exact poses are left alone; translation is barely corrected (a camera
shift moves the image much less than a camera turn).

### 4. Does it really use the image? (diagnostic, [`results/diagnose/`](results/diagnose/))

The same supplied poses, fed with the true frames, frames from another camera ("shuffled") and black frames:

| rot σ = 5° | real frames | shuffled | black |
|---|---|---|---|
| rotation error after correction | **3.32°** | 6.82° | 8.28° |

With the wrong image the correction fails, so the network compares image and ray map rather than relying on a
prior over camera poses. Rendering check: frames are real, distinct images
([`diagnose_train_frames.png`](results/diagnose/diagnose_train_frames.png); NVIDIA L4, EGL).

## Status

- Estimation (RQ4) and correction: done, results above.
- **B2 + correction** in rollouts: evaluation notebook
  [`colab/b2_correction_eval.ipynb`](https://github.com/madinansar/CamPoseOpensource/blob/b3-pose-noise/colab/b2_correction_eval.ipynb)
  (fork); results to be added.
- **B4-estimated**: needs `pose_regressor.pt` + `PoseCorrector` in the B4 eval (σ̂ = `sigma_hat` from `estimate()`).
