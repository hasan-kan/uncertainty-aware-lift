# Uncertainty-Aware Camera Conditioning for Robust Manipulation under Camera-Pose Errors

YZV406E Robotics term project, Istanbul Technical University, Fall 2026–27<br>
Mehmet Fuat Karakaya · Madina Alzhanova · Hasan Kan

**[Presentation (online)](https://fuatkarakaya.github.io/camera-pose-presentation/)** · [Report (PDF)](report/Report.pdf) · [Video](https://youtu.be/uCkqy4_T3BQ) · [Slides (PDF)](presentation/Presentation.pdf) · [Full results](altay/final_test/README.md)

## Problem

A camera-conditioned robot policy is told where its camera is. If that pose is slightly wrong, the robot sees the cube clearly but reaches beside it. We measure this on a simulated cube-lifting task and compare three ways to handle it.

| Policy | Idea |
|---|---|
| **B1** | Image only, no camera pose |
| **B2** | Image and ray map built from the camera pose ([reference method](https://github.com/ripl/CamPoseOpensource)) |
| **B3** | *Tolerate:* B2 trained further with wrong poses |
| **B4** | *Tell:* like B3, but also given the error size σ |
| **B2 + pose finder** | *Correct:* the pose is fixed from the first image, B2 is unchanged |

## Main result

**Correcting the pose works best.** Lift success in %, by camera error per axis (σ):

| Policy | 0 cm, 0° | 0.5 cm, 1° | 1 cm, 2° | 2 cm, 5° | 5 cm, 10° | Average |
|---|---|---|---|---|---|---|
| B1 | 29.1 | 29.1 | 29.1 | 29.1 | 29.1 | 29.1 |
| B2 | **60.9** | 55.3 | 43.6 | 23.0 | 10.8 | 38.7 |
| B3 | 47.7 | 47.9 | 46.5 | 43.6 | 38.5 | 44.8 |
| B4 (true σ) | 47.5 | 47.7 | 46.9 | 44.1 | 37.9 | 44.8 |
| **B2 + pose finder** | 56.4 | **57.6** | **57.6** | **57.6** | **57.6** | **57.4** |

![Lift success against camera-pose error](altay/final_test/figures/1_success_by_pose_error.png)

| Research question | Answer |
|---|---|
| **1.** When is a wrong pose worse than no pose? | Between 1 cm, 2° and 2 cm, 5°. At 2 cm, 5°, B2 does worse than B1, which has no camera pose at all. |
| **2.** Does training with wrong poses help? | Only for large errors. B3 gains 20.5 points over B2 at 2 cm, 5° but loses 13 points when the pose is exact. |
| **3.** Does knowing the error size σ help? | No. B4 performs the same as B3. |
| **4.** Can the image be used to correct the pose? | Yes. The pose finder keeps success near 57% at every error, but costs 4.5 points when the pose is already exact. |

Each number averages 2,700 trials: 300 new scenes, 3 training seeds and 3 checkpoints per seed. B1 and B2 are tested at 18k, 19k and 20k epochs, B3 and B4 after 1k, 2k and 3k more epochs of training.

## Repository

| Folder | Content |
|---|---|
| [`altay/`](altay) | Pose finder, final B3 and B4 training, and the final test (code, data, figures) |
| [`b3/`](b3) | B3 development: noise training and evaluation notebooks |
| [`b4/`](b4) | B4 development: σ input, training and ray-map tests |
| [`regressor/`](regressor) | First pose estimator (direct regression) |
| [`notebooks/`](notebooks) | B1 and B2 training, early pilots and noise tests |
| [`report/`](report) | Final report as PDF |
| [`presentation/`](presentation) | Slides as PDF and as HTML for offline use ([online version](https://fuatkarakaya.github.io/camera-pose-presentation/)) |

## Running

**Redraw the final figures** from the saved results (no GPU needed):

```bash
pip install numpy matplotlib pillow
python altay/code/graph_report.py
```

**Train and test:** the final experiments ran on the UHeM Altay cluster (Linux, NVIDIA GPUs, Slurm). `altay/code/setup_env.sh` installs the environment and the pinned reference code. See [`altay/README.md`](altay/README.md) for the required input files and job scripts.

**Notebooks:** [`notebooks/B1_1.ipynb`](notebooks/B1_1.ipynb) trains B1 and B2 on Kaggle. The B3 and regressor notebooks use code from our [CamPose fork](https://github.com/madinansar/CamPoseOpensource/tree/b3-pose-noise) (branch `b3-pose-noise`).

**Model weights** are not in this repository. They are on Weights & Biases (`robotic-term-project/campose-uncertainty`).

## Limits

- Simulation only, with one task (randomized Lift in robosuite) and one policy type (ACT).
- The pose finder learned one robot, one table height and one rendering style, from about 2.3 million extra simulated images. We do not claim that it works on a real robot.
- The pose is corrected once per trial, so a camera that moves during a trial was not tested.

## Team

| Member | Main work |
|---|---|
| Mehmet Fuat Karakaya | B1 and B2 baselines, pose finder, final B3 and B4 training, final test |
| Madina Alzhanova | Pose-noise model and B3, direct regressor |
| Hasan Kan | σ input and B4, ray-map tests, first pilot and training infrastructure |

## Reference

This project builds on the code, demonstrations and settings of:

> T. Jiang, J. Ji, X. Tan, J. Fang, A. Bhattad, V. Guizilini, and M. R. Walter, "Do You Know Where Your Camera Is? View-Invariant Policy Learning with Camera Conditioning," IEEE ICRA, 2026. [arXiv:2510.02268](https://arxiv.org/abs/2510.02268) · [Code](https://github.com/ripl/CamPoseOpensource) (commit `e0647105`)
