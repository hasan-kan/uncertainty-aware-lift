"""Graphs of job 605536. Everything on the same 300 scenes and training seed 0.   python graph_results.py"""

import collections, csv, glob, os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, OUT, L, SCENES = "results/", Path("graphs"), (0, 1, 2, 5, 10), range(100, 400)
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"


def load(pattern, skip="told"):
    d = collections.defaultdict(dict)
    for p in glob.glob(R + pattern):
        if skip in p:
            continue
        for r in csv.DictReader(open(p, newline="")):
            if r["sigma_t_cm"] == r["sigma_r_deg"]:
                d[r["model"], int(r["epoch"])][int(r["scene"]) - 100000, int(float(r["sigma_t_cm"]))] = int(r["success"])
    return d


dev, tune, b4 = load("eval_dev/rollouts.csv"), load("eval_tune/*/rollouts.csv"), load("eval_b4/rollouts.csv")
tab = lambda d, m, *ep: 100 * np.mean([[[d[m, e][k, s] for s in L] for k in SCENES] for e in ep], axis=0)
b1 = np.repeat(100 * np.array([[dev["B1", 20000][k, 0]] for k in SCENES], float), 5, axis=1)  # B1 never sees the pose
b2, max5 = tab(dev, "B2", 20000), tab(tune, "B3_max5_const", 22000)
switch = b2.copy()
switch[:, 3:] = max5[:, 3:]
rows = {
    "B2 + pose finder": tab(b4, "B2_corrected_with_sigma", 0),
    "Switch between B2 and B3": switch,
    "B3, noise up to 5": tab(tune, "B3_max5_shrink", 19000, 20000, 21000),
    "B3, noise up to 3": tab(tune, "B3_max3_shrink", 20000, 21000, 22000),
    "B4, σ inside the network": tab(tune, "B4_max5_sigma", 18000, 19000, 20000),
    "B2, exact pose in training": b2,
    "B1, no camera pose": b1,
}
rng = np.random.default_rng(0)
pick = rng.integers(300, size=(5000, 300))


def ci(x):
    return np.percentile(x[pick].mean(1), [2.5, 97.5], axis=0)


for k, x in rows.items():
    print(f"{k.replace("σ", "sigma"):28s}", x.mean(0).round(1), "average", x.mean().round(1), ci(x.mean(1)).round(1))

plt.rcParams.update(
    {
        "font.family": "Segoe UI",
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
    }
)


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def head(fig, title, sub):
    fig.text(0.03, 0.945, title, fontsize=17, weight="bold")
    fig.text(0.03, 0.895, sub, fontsize=11.5, color=SOFT)


OUT.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(10.5, 6.2), facecolor="#ffffff")
ax.set_facecolor("#ffffff")
clean(ax)
show = [("B2 + pose finder", "#257de0", 0), ("B3, noise up to 5", "#f47230", 0), ("B2, exact pose in training", "#00b894", 0)]
for name, color, dy in show:
    y = rows[name].mean(0)
    lo, hi = ci(rows[name])
    ax.fill_between(range(5), lo, hi, color=color, alpha=0.13, lw=0)
    ax.plot(range(5), y, color=color, lw=2.4, marker="o", ms=8, mec="#ffffff", mew=2)
    ax.text(4.12, y[-1] + dy, f"{name}\n{y[-1]:.0f}%", va="center", fontsize=12)
ax.axhline(b1.mean(), color="#898781", lw=1.6, ls=(0, (4, 3)), xmax=0.985)
ax.text(0.0, b1.mean() - 1.2, f"B1, no camera pose: {b1.mean():.0f}%", va="top", fontsize=11.5, color=SOFT)
ax.set(
    ylim=(0, 70),
    xlim=(-0.15, 4.05),
    xticks=range(5),
    xticklabels=["0", "1", "2", "5", "10"],
    ylabel="Successful lifts (%)",
    xlabel="Error in the camera pose given to the robot (cm and degrees, together, per axis)",
)
ax.grid(axis="y", color=GRID, lw=0.8)
head(
    fig,
    "Only the pose finder stays good when the camera pose is wrong",
    "300 scenes with new cameras, training seed 0. Shaded: 95% range.",
)
fig.subplots_adjust(left=0.075, right=0.79, top=0.85, bottom=0.12)
fig.savefig(OUT / "success_by_pose_error.png", dpi=170)

fig, ax = plt.subplots(figsize=(10.5, 5.6), facecolor="#ffffff")
ax.set_facecolor("#ffffff")
clean(ax)
order = sorted(rows, key=lambda k: rows[k].mean())
for i, k in enumerate(order):
    m = rows[k].mean()
    lo, hi = ci(rows[k].mean(1))
    ax.barh(i, m, height=0.58, color="#257de0" if k == "B2 + pose finder" else "#b9b7ae")
    ax.plot([lo, hi], [i, i], color=INK, lw=1.4)
    ax.text(hi + 1, i, f"{m:.0f}%", va="center", fontsize=13, weight="bold")
ax.set(
    yticks=range(len(order)),
    yticklabels=order,
    xlim=(0, 70),
    xlabel="Successful lifts (%), average over pose errors 0, 1, 2, 5 and 10",
)
ax.tick_params(axis="y", labelcolor=INK)
ax.grid(axis="x", color=GRID, lw=0.8)
head(fig, "Average success: the B3 and B4 versions are nearly equal", "Same 300 scenes, training seed 0. Black lines: 95% range.")
fig.subplots_adjust(left=0.27, right=0.97, top=0.84, bottom=0.13)
fig.savefig(OUT / "average_success.png", dpi=170)
