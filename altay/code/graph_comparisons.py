"""Comparison graphs (25 December).   python graph_comparisons.py"""

import collections
import csv
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(Path(__file__).resolve().parents[1])     # altay/

R = "results/"
L = (0, 1, 2, 5, 10)
rng = np.random.default_rng(0)


def load(files):
    d = collections.defaultdict(dict)
    for p in files:
        for r in csv.DictReader(open(p, newline="")):
            if r["sigma_t_cm"] != r["sigma_r_deg"]:
                continue
            try:
                k = (int(r["scene"]) - 100000, int(float(r["sigma_t_cm"])))
            except ValueError:
                continue
            d[r["model"], int(r["epoch"])][k] = int(r["success"])
    return d


tu = load([p for p in glob.glob(R + "eval_tune/*/rollouts.csv") if "told" not in p])
dev = load([R + "eval_dev/rollouts.csv"])
tab = lambda d, m, sc: np.array([[d[m][k, s] for s in L] for k in sc], float)


def ci(x):
    x = 100 * (x.mean(1) if x.ndim > 1 else x)
    b = x[rng.integers(len(x), size=(5000, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


t = lambda c: f"{c[0]:+.1f} [{c[1]:+.1f}, {c[2]:+.1f}]"
A, B = range(100), range(100, 400)
PICK = {"B3_max2_const": 21, "B3_max5_const": 22, "B3_max2_shrink": 25, "B3_max3_shrink": 21, "B3_max5_shrink": 20}

INK, SOFT, GRID, BLUE, OR, GR = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#b9b7ae"
plt.rcParams.update(
    {
        "font.family": "Segoe UI",
        "font.size": 11.5,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "figure.facecolor": "#fff",
    }
)


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def head(f, a, b):
    f.text(0.02, 0.94, a, fontsize=16, weight="bold")
    f.text(0.02, 0.885, b, fontsize=11, color=SOFT)


# 1 best per error
N = {
    "B2": "B2 (no error training)",
    "B3_max2_const": "max2 constant",
    "B3_max2_shrink": "max2 shrinking",
    "B3_max3_shrink": "max3 shrinking",
    "B3_max5_const": "max5 constant",
    "B3_max5_shrink": "max5 shrinking",
}
X = {"B2": tab(dev, ("B2", 20000), B), **{m: tab(tu, (m, e * 1000), B) for m, e in PICK.items()}}
f, axs = plt.subplots(1, 5, figsize=(14, 5), sharey=True)
names = list(N)[::-1]
for i, ax in enumerate(axs):
    best = max(names, key=lambda m: X[m][:, i].mean())
    for y, m in enumerate(names):
        v, lo, hi = ci(X[m][:, i])
        ax.barh(y, v, height=0.6, color=BLUE if m == best else GR)
        ax.plot([lo, hi], [y, y], color=INK, lw=1.2)
        ax.text(hi + 1.5, y, f"{v:.0f}", va="center", weight="bold" if m == best else "normal")
    clean(ax)
    ax.set(xlim=(0, 72), xticks=[0, 20, 40, 60], title=["No error", "1 cm + 1°", "2 cm + 2°", "5 cm + 5°", "10 cm + 10°"][i])
    ax.title.set_color(INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
axs[0].set_yticks(range(6), [N[m] for m in names])
axs[0].tick_params(axis="y", labelcolor=INK)
axs[2].set_xlabel("Successful lifts (%)")
head(
    f,
    "B2 wins at small errors, B3 at large ones",
    "Same 300 scenes, chosen epoch, one training seed. Blue: highest score. Black lines: 95% range; where they overlap a lot, the winner is not certain.",
)
f.subplots_adjust(left=0.155, right=0.985, top=0.78, bottom=0.12, wspace=0.1)
f.savefig("graphs/1_best_model_per_error.png", dpi=150)


# generic pair of lines
def lines(ax, x, a, b, la, lb, title, dy=(0, 0)):
    ax.plot(x, a, color=GR, lw=2.4, marker="o", ms=8, mec="#fff", mew=1.5)
    ax.plot(x, b, color=BLUE, lw=2.4, marker="o", ms=8, mec="#fff", mew=1.5)
    for v, c, n, d in ((a, SOFT, la, dy[0]), (b, INK, lb, dy[1])):
        ax.text(len(x) - 1 + 0.15, v[-1] + d, f"{n}\n{v[-1]:.0f}%", va="center", color=c, fontsize=11)
    clean(ax)
    ax.set(ylim=(0, 70), xlim=(-0.15, len(x) - 1 + 1.35), title=title)
    ax.set_xticks(range(len(x)), x)
    ax.title.set_color(INK)
    ax.grid(axis="y", color=GRID, lw=0.8)


lv = ["0", "1", "2", "5", "10"]
# 2 shrink vs const
f, axs = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
for ax, n in zip(axs, "25"):
    y = [100 * np.mean([tab(tu, (f"B3_max{n}_{k}", e * 1000), A) for e in range(21, 27)], 0).mean(0) for k in ("const", "shrink")]
    print(n, y)
    up = 2.6 if y[1][-1] >= y[0][-1] else -2.6
    lines(ax, lv, *y, "Constant", "Shrinking", f"Max error {n} in training", (-up - 1, up + 1))
    ax.set_xlabel("Camera error (cm and degrees together)")
axs[0].set_ylabel("Successful lifts (%)")
head(
    f,
    "Shrinking and constant learning rates score the same",
    "Average of epochs 21k–26k, same 100 scenes, one training seed. Max 3 has no constant-rate version.",
)
f.subplots_adjust(left=0.07, right=0.98, top=0.79, bottom=0.13, wspace=0.06)
f.savefig("graphs/2_shrinking_vs_constant.png", dpi=150)


# 3, 4
def three(rows, la, lb, lb2, title, sub, file, dys):
    f, axs = plt.subplots(1, 3, figsize=(14, 5.2), sharey=True)
    for ax, (t0, xl, a, b), n, d in zip(axs, rows, (lb, lb, lb2), dys):
        lines(ax, lv, a, b, la, n, t0, d)
        ax.set_xlabel(xl)
    axs[0].set_ylabel("Successful lifts (%)")
    head(f, title, sub)
    f.subplots_adjust(left=0.055, right=0.985, top=0.77, bottom=0.13, wspace=0.06)
    f.savefig("graphs/" + file, dpi=150)


b4 = load(glob.glob(R + "eval_b4/rollouts.csv"))
se = load([R + "eval_seeds/rollouts.csv"])
Q = range(400)
b2m = 100 * np.mean([tab(dev, ("B2", 20000), Q)] + [tab(se, (f"B2_seed_{s}", 20000), Q) for s in (1, 2)], 0).mean(0)
co = 100 * np.mean([tab(b4, (f"{n}_corrected_with_sigma", 0), Q) for n in ("B2", "B2_seed_1", "B2_seed_2")], 0).mean(0)
print(b2m, co)
three(
    [
        ("Madina: rotation error only", "Degrees", [62, 56, 48, 31, 20], [63, 56, 52, 40, 38]),
        ("Madina: position error only", "cm", [62, 61, 59, 47, 24], [63, 62, 56, 43, 30]),
        ("New: both errors together (harder)", "cm and degrees", b2m, co),
    ],
    "B2",
    "B2 +\nMadina's",
    "B2 +\nnew finder",
    "The new pose finder keeps B2 at full strength; Madina’s helps with rotation",
    "Madina: 100 old scenes, 1 B2 seed (each point about ±10). New: 400 other scenes, 3 B2 seeds, size of the error known.",
    "3_pose_finder_comparison.png",
    [(0, 0), (-3, 5), (0, 0)],
)
o = 100 * np.mean([tab(tu, ("B4_max5_sigma", e), B) for e in (18000, 19000, 20000)], 0).mean(0)
b = 100 * X["B2"].mean(0)
print(o, b)
three(
    [
        ("Hasan: rotation error only", "Degrees", [58.3, 54, 45, 29.7, 15.3], [43, 40, 39, 37, 35]),
        ("Hasan: position error only", "cm", [58.3, 59, 56.7, 45.3, 24], [43, 40, 42, 45, 45]),
        ("New: both errors together (harder)", "cm and degrees", b, o),
    ],
    "B2",
    "Hasan's\nB4ft",
    "New B4",
    "Hasan’s B4 and the new B4 were tested differently, so there is no clear winner",
    "Compare each blue line with the grey B2 line in the same panel. Hasan: 100 old scenes (blue points about ±10). New: 300 other scenes.",
    "4_b4_comparison.png",
    [(0, 0)] * 3,
)
