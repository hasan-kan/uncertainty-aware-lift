# Final test: all results for the report

Finished on 26 December 2026. This page can be read without knowing the rest of the folder.

**In one sentence:** a wrong camera pose breaks B2, training with wrong poses (B3) helps only when the error is large, telling the policy the size of the error (B4) adds nothing, and correcting the pose from the first image works best.

## How it was tested

- **Task:** randomized Lift in RoboSuite, 150 steps per attempt. The image is always correct. Only the camera pose given to the policy is wrong, and it stays the same for the whole attempt.
- **What is random in every scene:** the cube, the camera, the white table sheet (moved up to 20 cm and turned) and the floor (moved and turned). The robot and the table height stay the same.
- **Success:** the centre of the cube is more than 4 cm above the table top (the paper's own rule).
- **Scenes:** 300 new scenes with 300 new cameras, never used for training or for any choice. Every model sees the same scenes, cameras and error directions.
- **Average:** 3 training seeds x 3 checkpoints x 300 scenes = **2,700 attempts per number**, 102,600 in total. No attempt is missing. (The reference paper: 3 seeds x 10 checkpoints x 50 = 1,500.)
- **Checkpoints:** B1 and B2 at epochs 18k, 19k and 20k. B3 and B4 at 1k, 2k and 3k epochs of extra training after B2 (20k). Chosen before this test, on other scenes.
- **Pose errors** are standard deviations (σ) per axis, position and rotation at the same time. 2 cm per axis is about 3 cm in total. For rotation, 5 cm + 10° is beyond the training range of B3 and B4 (up to 5 cm and 5°).

## Main table

Lift success in %, mean ± standard deviation over the three training seeds.

| Model | 0 cm, 0° | 0.5 cm, 1° | 1 cm, 2° | 2 cm, 5° | 5 cm, 10° | Average |
|---|---|---|---|---|---|---|
| B1: image only | 29.1 ± 3.5 | same | same | same | same | 29.1 ± 3.5 |
| B2: image + ray map | 60.9 ± 0.6 | 55.3 ± 1.8 | 43.6 ± 2.8 | 23.0 ± 2.3 | 10.8 ± 0.5 | 38.7 ± 1.3 |
| B3: B2 trained further with wrong poses | 47.7 ± 1.4 | 47.9 ± 2.0 | 46.5 ± 1.9 | 43.6 ± 1.4 | 38.5 ± 1.6 | 44.8 ± 1.5 |
| B4: as B3, told the true σ | 47.5 ± 1.6 | 47.7 ± 1.9 | 46.9 ± 2.1 | 44.1 ± 1.4 | 37.9 ± 1.5 | 44.8 ± 1.4 |
| B4: told σ estimated from the image | 47.0 ± 1.9 | 47.7 ± 1.8 | 47.0 ± 2.1 | 43.9 ± 0.9 | 38.1 ± 1.8 | 44.7 ± 1.5 |
| B4: told half of the true σ | (as true σ) | 47.7 ± 1.8 | 46.9 ± 2.2 | 44.1 ± 1.2 | 38.2 ± 1.5 | 44.9 ± 1.3 |
| B4: told double the true σ | (as true σ) | 47.7 ± 2.0 | 47.1 ± 2.1 | 43.8 ± 1.2 | 38.3 ± 1.6 | 44.9 ± 1.3 |
| **B2 + pose finder** | 56.4 ± 0.4 | 57.6 ± 0.6 | 57.6 ± 0.6 | 57.6 ± 0.6 | 57.6 ± 0.7 | 57.4 ± 0.4 |
| **B2 + pose finder, told σ** | (as B2) | 60.1 ± 1.7 | 58.8 ± 0.8 | 58.0 ± 0.5 | 58.1 ± 0.8 | 59.2 ± 0.6 |

B1 never sees the pose, so one test counts for all columns. Every seed, the 95% ranges and the average of the first four columns are in `results/success.csv`; single checkpoints are in `results/success_by_epoch.csv`.

**Check against the paper (ACT, Table I):** B1 29.1 (paper 33.6), B2 without error 60.9 (paper 60.6).

![Success against pose error](figures/1_success_by_pose_error.png)

## Differences on the same scenes

Percentage points, with the 95% range in brackets. If the range includes 0, no difference is shown.

| Difference | 0 cm, 0° | 0.5 cm, 1° | 1 cm, 2° | 2 cm, 5° | 5 cm, 10° | Average |
|---|---|---|---|---|---|---|
| B2 − B1 | 31.8 (27.6 to 36.0) | 26.2 (21.8 to 30.6) | 14.4 (9.5 to 19.4) | −6.1 (−10.9 to −1.1) | −18.3 (−22.7 to −13.8) | 9.6 (5.8 to 13.5) |
| B3 − B2 | −13.2 (−16.4 to −10.0) | −7.4 (−11.1 to −3.7) | 3.0 (−1.8 to 7.7) | 20.5 (15.9 to 25.1) | 27.7 (23.2 to 32.3) | 6.1 (2.9 to 9.2) |
| B3 − B1 | 18.6 (15.0 to 22.3) | 18.8 (15.2 to 22.5) | 17.4 (13.8 to 21.0) | 14.4 (10.7 to 18.3) | 9.4 (5.3 to 13.4) | 15.7 (12.4 to 19.2) |
| B4 (true σ) − B3 | −0.2 (−1.5 to 1.1) | −0.2 (−1.6 to 1.1) | 0.4 (−1.0 to 1.8) | 0.6 (−0.6 to 1.8) | −0.6 (−1.9 to 0.8) | 0.0 (−0.9 to 0.9) |
| B4 (estimated σ) − B4 (true σ) | −0.5 (−0.9 to −0.1) | 0.0 (−0.3 to 0.3) | 0.1 (−0.3 to 0.4) | −0.2 (−0.7 to 0.3) | 0.2 (−0.2 to 0.7) | −0.1 (−0.3 to 0.1) |
| Pose finder − B2 | −4.5 (−7.0 to −2.0) | 2.3 (−1.0 to 5.7) | 14.0 (9.4 to 18.6) | 34.5 (29.5 to 39.4) | 46.8 (41.9 to 51.7) | 18.6 (15.4 to 21.9) |
| Pose finder − B3 | 8.7 (5.6 to 12.0) | 9.7 (6.5 to 13.0) | 11.1 (7.9 to 14.4) | 14.0 (10.5 to 17.7) | 19.1 (15.1 to 23.2) | 12.5 (9.5 to 15.7) |

More pairs and the value of every seed: `results/differences.csv`. That table has 84 comparisons, so a few small "clear" ones can be luck.

## Answers to the four research questions

**1. How does a pose error affect B2, and when is it worse than B1?**
Success falls from 60.9 to 43.6 at 1 cm + 2° and to 23.0 at 2 cm + 5°. There it is 6.1 points **below** B1 (1.1 to 10.9). So a pose that is wrong by about 3 cm and 8° in total is worse than no pose.

**2. Does training with wrong poses help?**
Only for large errors: +20.5 points at 2 cm + 5° and +27.7 at 5 cm + 10°. It costs 13.2 points with an exact pose and 7.4 at 0.5 cm + 1°. At 1 cm + 2° no difference is shown. B3 is better than B1 at every error.

**3. Does telling the policy the size of the error (σ) help?**
No. B4 minus B3 is 0.0 on average (−0.9 to 0.9), and no error size shows a difference. Told half or double the true σ, B4 scores the same. It hardly uses this input.

![B4 minus B3](figures/3_b4_minus_b3.png)

**4. Can the error be estimated from the image, and does that help?**
- **Size of the error:** the pose finder estimates rotation well (mean error 1.4° against 5.7° for a constant guess). For position it is no better than a constant guess over all conditions (2.7 cm against 2.4 cm), only for the largest two errors.
- **B4 with the estimated σ** scores like B4 with the true σ (−0.1, range −0.3 to 0.1). This does not prove that the estimate is good, because B4 does not react to σ.
- **Correcting the pose is what helps.** B2 + pose finder stays at 56 to 58 at every error: +18.6 points over B2 on average (15.4 to 21.9) and +12.5 over B3 (9.5 to 15.7). Without any error it costs 4.5 points, because the corrected pose is about 2 cm off. If σ is known, it can keep a good pose, and this loss disappears.

![Accuracy of the pose finder](figures/4_pose_finder_accuracy.png)

| Pose error | Unit | Given error (median) | Left after correction (median) | Error of the estimated size (mean absolute) | Same for a constant guess | Pearson | Spearman |
|---|---|---|---|---|---|---|---|
| 0.5 cm, 1° | cm | 0.77 | 2.31 | 3.0 | 0.38 | 0.07 | 0.09 |
| 1 cm, 2° | cm | 1.55 | 2.31 | 2.67 | 1.13 | 0.1 | 0.2 |
| 2 cm, 5° | cm | 3.09 | 2.31 | 2.36 | 2.71 | 0.19 | 0.44 |
| 5 cm, 10° | cm | 7.73 | 2.31 | 2.0 | 7.46 | 0.47 | 0.8 |
| all five | cm | 1.42 | 2.31 | 2.74 | 2.43 | 0.35 | 0.58 |
| 0.5 cm, 1° | ° | 1.55 | 1.02 | 1.36 | 1.17 | 0.06 | 0.52 |
| 1 cm, 2° | ° | 3.1 | 1.02 | 1.28 | 2.84 | 0.2 | 0.74 |
| 2 cm, 5° | ° | 7.75 | 1.02 | 1.21 | 7.86 | 0.54 | 0.91 |
| 5 cm, 10° | ° | 15.51 | 1.02 | 1.14 | 16.22 | 0.83 | 0.96 |
| all five | ° | 3.05 | 1.02 | 1.39 | 5.72 | 0.78 | 0.91 |

*Median and mean over 300 scenes x 3 pose finder seeds. The constant guess is the median error under the training noise.*

**From estimated size to σ** (σ = a x estimated size; 400 development scenes, error measured on scenes not used for fitting):

| Unit | Factor a (three seeds) | Error of σ with a | Divided by 1.6 instead | Constant σ |
|---|---|---|---|---|
| cm | 0.098, 0.111, 0.096 | 1.49, 1.48, 1.49 | 4.15, 3.79, 4.18 | 1.33 |
| ° | 0.172, 0.166, 0.168 | 1.44, 1.46, 1.44 | 2.68, 2.74, 2.70 | 1.29 |

The fitted factor is much better than dividing by 1.6, but a constant σ is better still. The reason: a few images with a very wrong estimate dominate. The worst 5% of the images make up 63 to 70% of the sum of squares. (We looked at this after the test.)

## Why attempts fail

| Model | Pose error | Gripper within 3 cm of the cube | Lifted |
|---|---|---|---|
| B1 | any | 35.9 | 29.1 |
| B2 | none | 68.4 | 60.9 |
| B2 | 2 cm, 5° | 27.1 | 23.0 |
| B3 | 2 cm, 5° | 49.5 | 43.6 |
| B2 + pose finder | 2 cm, 5° | 64.7 | 57.6 |

In %. Most failures happen before the grasp: the gripper does not reach the cube. Once it is there, most attempts succeed.

![Example scene](figures/5_example_scene.png)

## What changed since the proposal (the report should say this)

| Proposal | What we did |
|---|---|
| 10k epochs, two seeds, 50 scenes | B1 and B2: 20k epochs; three seeds; 300 scenes |
| B3 and B4 trained from scratch like B2 | B3 and B4 start from B2 at 20k and train up to 3k epochs more. So they had more training than B2 |
| Noise evenly between 0 and 2 cm / 0 and 5°, 25% clean | Mostly small noise from 0.1 to 5 cm and 0.1 to 5° (log-uniform), 30% clean. The same for B3 and B4 |
| All models get the joint state | The joint state is set to zero in training and testing, as in the paper's code |
| A regressor that outputs two error sizes | The final test uses a pose finder: it finds 40 points with a fixed place relative to the robot in the first image and computes the camera pose from them. Error size = distance to the given pose. Madina's regressor is in [`regressor/`](../../regressor) and was tested on other scenes |
| – | B2 + pose finder is an extra model |

**Two choices to mention:**
- **B3:** two versions tied on development scenes (42.4 and 41.5; difference 1.0, −0.7 to 2.6). Our rule fixed before would have taken the other one, which was better without error. We use this one because it has exactly the same training as B4 except for σ. Data: [`results/eval_last_b3`](../results/eval_last_b3).
- **Epochs of B3 and B4:** both were best at the first saved checkpoint (1k), so an even earlier one could be better. Data: [`results/eval_last_peak`](../results/eval_last_peak).

## Limits

- One task, one type of policy, simulation only, artificial errors that are equal in all directions.
- **The pose finder has advantages the other models do not have:** about 2.3 million extra simulated images with exact camera poses. It learned one robot and one table height. The visible table sheet and the floor move at random, so its only fixed references are the robot itself and the table height. If the robot is not in the image, it cannot work well. It also depends on the look of the images: with another renderer its error was much larger (median 14 cm instead of 2 cm on 10 scenes). Do not claim that it works on a real robot.
- The 95% ranges resample scenes. They do not cover the luck of training; for that, use the standard deviation over the three seeds.
- "No difference between B3 and B4" holds for this way of giving σ (two extra input numbers). In development tests, another design with one seed showed no clear gain either.

## Files

| File in `results/` | Content |
|---|---|
| `success.csv` | Main table: mean, standard deviation, every seed, 95% range |
| `success_by_epoch.csv` | The same for every single checkpoint |
| `differences.csv` | Differences between models on the same scenes |
| `where_attempts_fail.csv` | How far the attempts got |
| `pose_finder_accuracy.csv`, `sigma_from_estimate.csv`, `calibration_seed_*` | Accuracy of the pose finder and the fitted factors |
| `all_attempts.csv` | One line per attempt (102,600) |
| `all_poses.csv` | Pose error before and after correction, estimated size and σ given to B4 |
| `settings.json`, `cameras.json` | Seeds, versions, checksums of all models, the 300 cameras |
| `examples/` | Pictures of the four attempts in figure 5; `results.csv` lists all 104 filmed attempts |

- **Figures:** `figures/` as PNG and PDF. Make them again with `python code/graph_report.py` (from `altay/`).
- **Code:** `code/report_test.py` (test and tables), `code/pose_finder.py`, `code/last_train.py` (B3 and B4), `code/report.slurm`.
- **W&B:** project `robotic-term-project/campose-uncertainty`, run `final_test`. Its artifact `final-test-results` has everything, also the pictures of all 104 filmed attempts. All model weights are on W&B too.
- **Names there:** B3 = `B3ft_altay_seed_0/1/2`, B4 = `B4ft_altay_seed_0/1/2`, pose finder = `POSE_finder`, `POSE_finder_seed_1`, `POSE_finder_seed_2` (step 36,000).
