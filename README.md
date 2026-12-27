# Uncertainty-Aware Camera Conditioning for Robust Manipulation under Camera-Pose Errors

YZV406E Robotics term project, Istanbul Technical University, Fall 2026–27
Mehmet Fuat Karakaya · Madina Alzhanova · Hasan Kan

[Video](https://youtu.be/uCkqy4_T3BQ) · [Slides](presentation/Presentation.pdf) · [Full results](altay/final_test/README.md)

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

- At 2 cm, 5°, B2 does worse than B1, which has no camera pose at all.
- B3 is robust to large errors but loses 13 points when the pose is exact.
- Knowing σ does not help: B4 performs the same as B3.
- The pose finder costs 4.5 points when the pose is already exact.

Each number averages 2,700 trials: 300 new scenes, 3 training seeds and 3 checkpoints per seed. All tests are in simulation, with one task and one policy type (ACT).

## Repository

| Folder | Content |
|---|---|
| [`altay/`](altay) | Pose finder, final B3 and B4 training, and the final test (code, data, figures) |
| [`b3/`](b3) | B3 development: noise training and evaluation notebooks |
| [`b4/`](b4) | B4 development: σ input, training and ray-map tests |
| [`regressor/`](regressor) | First pose estimator (direct regression) |
| [`notebooks/`](notebooks), [`colab/`](colab) | B1 and B2 training, early pilots and noise tests |
| [`ieee-report-source/`](ieee-report-source) | LaTeX source of the report (`main_v3.tex`) |
| [`presentation/`](presentation) | Slides as PDF and offline HTML |

## Running

The final experiments ran on the UHeM Altay cluster (Linux, NVIDIA GPUs, Slurm). `altay/code/setup_env.sh` installs the environment and the pinned reference code. See [`altay/README.md`](altay/README.md) for the required input files and job scripts.

The B3 and regressor notebooks use code from our [CamPose fork](https://github.com/madinansar/CamPoseOpensource/tree/b3-pose-noise) (branch `b3-pose-noise`). Model weights are not included; they are on Weights & Biases (`robotic-term-project/campose-uncertainty`).
