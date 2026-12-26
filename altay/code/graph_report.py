"""Figures of the final test, only from final_test/results/. Needs numpy, matplotlib and pillow.   python code/graph_report.py"""
import csv, io, sys, zipfile
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1] / "final_test"
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, SOFT, GRID, GREY = "#191919", "#666666", "#e7e7e7", "#898781"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
XT = ["0 cm\n0°", "0.5 cm\n1°", "1 cm\n2°", "2 cm\n5°", "5 cm\n10°"]
FOOT = "Average of three checkpoints x three training seeds. B1, B2: epochs 18k, 19k, 20k. B3, B4: 1k, 2k, 3k of extra training after B2."
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 12, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})

EPOCHS = {"B1": (18000, 19000, 20000), "B2": (18000, 19000, 20000), "B3": (1000, 2000, 3000), "B4": (1000, 2000, 3000)}
data = {}
with open(R / "all_attempts.csv", newline="") as f:
    for r in csv.DictReader(f):
        data[r["row"], int(r["seed"]), int(r["epoch"]), int(r["error"]), int(r["scene"]) - 500_000] = 100 * int(r["success"])


def table(row):         # scenes x errors x seeds x epochs, in %
    x = np.empty((300, 5, 3, 3))
    for i in range(5):
        source, e = {"B1": ("B1", 0)}.get(row, (row, i))
        if i == 0 and row.startswith("B4_told"): source = "B4_given"
        if i == 0 and row == "B2_pose_finder_told_sigma": source = "B2"
        for s in range(3):
            for j, epoch in enumerate(EPOCHS[row[:2]]):
                x[:, i, s, j] = [data[source, s, epoch, e, k] for k in range(300)]
    return x


T = {r: table(r) for r in ("B1", "B2", "B3", "B4_given", "B4_told_half", "B4_told_double", "B4_estimated", "B2_pose_finder", "B2_pose_finder_told_sigma")}
draws = np.random.default_rng(0).integers(300, size=(10_000, 300))
def ci(v): return np.percentile(v[draws].mean(1), [2.5, 97.5], axis=0)          # resamples scenes
def clean(ax):
    ax.set_facecolor("#ffffff"); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
def head(fig, title, sub, foot=FOOT):
    fig.text(.03, .945, title, fontsize=17, weight="bold"); fig.text(.03, .895, sub, fontsize=11.5, color=SOFT); fig.text(.03, .022, foot, fontsize=9.5, color=SOFT)
def store(fig, name): fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="#ffffff"); fig.savefig(OUT / f"{name}.pdf", facecolor="#ffffff"); plt.close(fig)


# 1 ---- success against the size of the error
fig, ax = plt.subplots(figsize=(10.8, 6.6)); clean(ax)
for row, label, color, style, dy in (("B2_pose_finder", "B2 + pose finder", BLUE, "-", 0), ("B3", "B3, trained with wrong poses", ORANGE, "-", 2.6),
                                     ("B4_given", "B4, also told the error size", VIOLET, (0, (3, 2)), -2.6), ("B2", "B2, trained with exact poses", AQUA, "-", 0)):
    v = T[row].mean((2, 3)); m = v.mean(0); lo, hi = ci(v)
    if row != "B4_given": ax.fill_between(range(5), lo, hi, color=color, alpha=.12, lw=0)
    ax.plot(range(5), m, color=color, lw=2.2, ls=style, marker="o", ms=8, mec="#ffffff", mew=1.6)
    ax.text(4.12, m[-1] + dy, f"{label}: {m[-1]:.0f}%", va="center", fontsize=11.5)
b1 = T["B1"].mean()
ax.axhline(b1, color=GREY, lw=1.6, ls=(0, (4, 3)), xmax=.985); ax.text(4.12, b1, f"B1, no camera pose: {b1:.0f}%", va="center", fontsize=11.5)
for x, row, dy in ((0, "B2", 2.6), (0, "B3", -4.2), (3, "B2", -4.4), (3, "B3", 2.4), (3, "B2_pose_finder", 2.4), (0, "B2_pose_finder", -4.2)):
    ax.text(x, T[row][:, x].mean() + dy, f"{T[row][:, x].mean():.0f}", ha="center", fontsize=11)
ax.set(ylim=(0, 72), xlim=(-.15, 4.05), xticks=range(5), xticklabels=XT, ylabel="Successful lifts (%)", xlabel="Error in the camera pose given to the robot (standard deviation per axis)")
ax.grid(axis="y", color=GRID, lw=.8)
head(fig, "Wrong camera poses break B2; correcting the pose works best", "Randomized Lift, 300 new scenes and cameras, 2,700 attempts per point. Shaded: 95% range over scenes (B4: as B3).")
fig.subplots_adjust(left=.07, right=.735, top=.85, bottom=.165); store(fig, "1_success_by_pose_error")

# 2 ---- average, with every seed
rows = [("B2 + pose finder, told σ", "B2_pose_finder_told_sigma"), ("B2 + pose finder", "B2_pose_finder"), ("B4, told the true σ", "B4_given"), ("B3", "B3"), ("B2", "B2"), ("B1", "B1")][::-1]
fig, ax = plt.subplots(figsize=(10.8, 5.6)); clean(ax)
for i, (label, row) in enumerate(rows):
    v = T[row].mean((1, 2, 3)); lo, hi = ci(v); m = v.mean()
    ax.barh(i, m, height=.5, color=BLUE if "pose_finder" in row else "#c9c7be")
    ax.plot([lo, hi], [i, i], color=INK, lw=1.3)
    ax.plot(T[row].mean((0, 1, 3)), [i + .36] * 3, ls="", marker="o", ms=6, mfc="#ffffff", mec=SOFT, mew=1.2, label="one training seed" if i == 0 else None)
    ax.text(hi + 1, i, f"{m:.0f}%", va="center", fontsize=13, weight="bold")
ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], xlim=(0, 72), ylim=(-.5, len(rows) - .3), xlabel="Successful lifts (%), average over the five error sizes")
ax.tick_params(axis="y", labelcolor=INK); ax.grid(axis="x", color=GRID, lw=.8); ax.legend(frameon=False, loc="lower right", fontsize=11)
head(fig, "Average success: B3 and B4 are equal, the pose finder is ahead", "13,500 attempts per bar (B1: 2,700). Black lines: 95% range over scenes. σ is the size of the error.")
fig.subplots_adjust(left=.23, right=.97, top=.84, bottom=.17); store(fig, "2_average_success")

# 3 ---- does sigma help?
fig, axes = plt.subplots(1, 4, figsize=(11.2, 4.9), sharey=True)
for ax, (label, row) in zip(axes, (("the true σ", "B4_given"), ("σ estimated\nfrom the image", "B4_estimated"), ("half of the true σ", "B4_told_half"), ("double the true σ", "B4_told_double"))):
    clean(ax); d = (T[row] - T["B3"]).mean((2, 3)); lo, hi = ci(d)
    ax.axhline(0, color=GREY, lw=1.2); ax.vlines(range(5), lo, hi, color=VIOLET, lw=2); ax.plot(range(5), d.mean(0), ls="", marker="o", ms=8, color=VIOLET, mec="#ffffff", mew=1.4)
    ax.set_title(f"B4 told {label}", fontsize=11.5, color=INK, loc="left")
    ax.set(xticks=range(5), xticklabels=["0", "0.5\n1°", "1\n2°", "2\n5°", "5\n10°"], ylim=(-10, 10), yticks=(-10, -5, 0, 5, 10), yticklabels=["−10", "−5", "0", "+5", "+10"]); ax.grid(axis="y", color=GRID, lw=.8)
axes[0].set_ylabel("B4 minus B3 (percentage points)"); fig.text(.52, .085, "Pose error (cm and degrees, per axis)", ha="center", color=SOFT)
head(fig, "Telling the policy the size of the error makes no clear difference", "Difference in success on the same scenes and wrong poses. Lines: 95% range over scenes. Every average is within 1 point of B3.", "Average of three checkpoints (1k, 2k, 3k) x three training seeds, for both B3 and B4.")
fig.subplots_adjust(left=.07, right=.985, top=.77, bottom=.22, wspace=.1); store(fig, "3_b4_minus_b3")

# 4 ---- the pose finder's accuracy
P = [r for r in csv.DictReader(open(R / "all_poses.csv", newline="")) if r["row"] == "B2_pose_finder" and r["epoch"] == "18000"]
fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.4))
for ax, unit, name, top in zip(axes, ("cm", "deg"), ("Position error (cm)", "Rotation error (degrees)"), (9, 18)):
    clean(ax)
    for key, label, color, dy in (("true", "given pose", GREY, 0), ("left", "after correction", BLUE, 0)):
        v = [np.array([float(r[f"{key}_{unit}"]) for r in P if int(r["error"]) == e]) for e in range(5)]
        m = [np.median(x) for x in v]; ax.plot(range(5), m, color=color, lw=2.2, marker="o", ms=8, mec="#ffffff", mew=1.6, clip_on=False, zorder=3)
        ax.text(4.12, m[-1], f"{label}:\n{m[-1]:.1f}{'°' if unit == 'deg' else ' cm'}", va="center", fontsize=11)
    ax.set(xticks=range(5), xticklabels=XT, ylim=(0, top), xlim=(-.15, 4.05)); ax.set_title(name, loc="left", fontsize=12.5, color=INK); ax.grid(axis="y", color=GRID, lw=.8)
fig.text(.5, .07, "Error in the camera pose given to the robot (standard deviation per axis)", ha="center", color=SOFT)
head(fig, "The pose finder leaves about 2 cm and 1°, whatever pose it is given", "Median over 300 new scenes x three pose finder seeds. It finds the camera from the first image alone.", "Pose finder after 36,000 training steps (last checkpoint). With no error at all, the correction makes the pose slightly worse.")
fig.subplots_adjust(left=.05, right=.88, top=.79, bottom=.2, wspace=.42); store(fig, "4_pose_finder_accuracy")

# 5 ---- one scene as pictures
def frame(name, i):
    z = zipfile.ZipFile(R / "examples" / f"{name}.zip"); return Image.open(io.BytesIO(z.read(sorted(z.namelist())[i])))
strips = [("B2, exact pose", "B2_error_0_scene_0"), ("B2, wrong pose", "B2_error_3_scene_0"), ("B3, same wrong pose", "B3_error_3_scene_0"), ("B2 + pose finder,\nsame wrong pose", "B2_pose_finder_error_3_scene_0")]
won = {r["name"]: r for r in csv.DictReader(open(R / "examples" / "results.csv", newline=""))}
at = [0, 10, 20, 30, 40, 50]
fig, axes = plt.subplots(len(strips), len(at), figsize=(11.2, 7.75))
for line, (label, name) in zip(axes, strips):
    for ax, i in zip(line, at):
        ax.imshow(frame(name, i)); ax.set(xticks=[], yticks=[]); [s.set_visible(False) for s in ax.spines.values()]
        if line is axes[0]: ax.set_title(f"step {3 * i}", fontsize=11, color=SOFT)
    ok = won[name]["success"] == "1"
    line[0].set_ylabel(f"{label}\n{'lifted at step ' + won[name]['first_success_step'] if ok else 'failed'}", rotation=0, ha="right", va="center", fontsize=11.5, color=INK, labelpad=12)
head(fig, "One example scene: a pose error of 2 cm + 5° makes B2 miss the cube", "First of the 300 test scenes. The robot sees the same image; only the camera pose it is told is wrong.", "Training seed 0, middle checkpoint (B2: 19k, B3: 2k). One example, not a statistic.")
fig.subplots_adjust(left=.2, right=.985, top=.83, bottom=.06, wspace=.03, hspace=.03); store(fig, "5_example_scene")
print("figures in", OUT)
