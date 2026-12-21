# B3, first runs: σ_t ≤ 2 cm, 10k epochs, seeds 0/1/2

Notebook: [`b3_2cm_10k_pilot_and_train.ipynb`](b3_2cm_10k_pilot_and_train.ipynb) (Colab, A100), with its outputs:
unit tests, the loader check (ray-map images), a 300-epoch pilot with a resume test, and the launch of the three full runs.
Per-check numbers: [`b3_2cm_10k_evals.csv`](b3_2cm_10k_evals.csv). Taken from each run's `train_log.txt`
(checkpoints and logs are on Drive in `campose/checkpoints/b3_seed_{0,1,2}`, not in this repo).

## Setup

| | these 2 cm runs | team setup (B2, B4, `B3_seed_0` 5 cm run) |
|---|---|---|
| pose noise | p_clean 0.25, σ_t ~ U[0, **2 cm**], σ_r ~ U[0, 5°] | p_clean 0.25, σ_t ~ U[0, **5 cm**], σ_r ~ U[0, 5°] |
| epochs | **10,001** | 20,001 |
| precision | **bf16** (train.py default on A100) | fp32 |
| MuJoCo | **3.3.0** | 3.3.7 |
| GPU | A100, **3 seeds in parallel** on one GPU | one run per GPU (L4 / T4) |
| checks | train **and** held-out test cameras, 10 episodes every 1000 epochs, **50 at 10k** | train cameras only, 10 episodes |
| same | ACT + Plücker, batch 70, lr 2e-5, proprio dropped, chunk 30, 150 eval steps, same demos | |

Because of these differences (mainly bf16, MuJoCo version and epochs), these runs are not directly comparable to B2;
the 5 cm `B3_seed_0` run uses the team setup.

## Results (success / episodes)

### Training cameras

| epoch | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 1000 | 0/10 | 3/10 | 3/10 |
| 2000 | 3/10 | 3/10 | 6/10 |
| 3000 | 5/10 | 3/10 | 5/10 |
| 4000 | 4/10 | 2/10 | 4/10 |
| 5000 | 2/10 | 3/10 | 3/10 |
| 6000 | 2/10 | 3/10 | 5/10 |
| 7000 | 4/10 | 6/10 | 3/10 |
| 8000 | 6/10 | 4/10 | 4/10 |
| 9000 | 5/10 | 3/10 | 5/10 |
| 10000 | 25/50 | 21/50 | 24/50 |

Pooled 1k–9k (270 episodes): **99/270 = 37%**. At 10k (150 episodes): **70/150 = 47%**.

### Held-out test cameras

| epoch | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 1000 | 4/10 | 0/10 | 2/10 |
| 2000 | 4/10 | 4/10 | 4/10 |
| 3000 | 2/10 | 4/10 | 4/10 |
| 4000 | 4/10 | 4/10 | 2/10 |
| 5000 | 4/10 | 4/10 | 4/10 |
| 6000 | 5/10 | 4/10 | 3/10 |
| 7000 | 4/10 | 3/10 | 4/10 |
| 8000 | 6/10 | 3/10 | 6/10 |
| 9000 | 3/10 | 4/10 | 3/10 |
| 10000 | 23/50 | 20/50 | 25/50 |

Pooled 1k–9k (270 episodes): **98/270 = 36%**. At 10k (150 episodes): **68/150 = 45%**.

A single 10-episode check is about ±30 points (95%); the pooled and 50-episode numbers are the ones to read.
For comparison, the 5 cm team-setup run (`B3_seed_0`, seed 0, training cameras) pooled 25/90 = 28% over 1k–9k.
