"""What runs next (seed 0). Training: B3 with a limit of 3 and of 5, B4 with sigma inside the network, and the pose finder.
Tests without training: combinations of B2 and B3.

The B3 recipe is the one of the first Altay runs (b3_common.py): B2 at 15k, slowly growing noise, shrinking learning rate.
Those runs kept only 28k-30k, so their better, earlier epochs were lost. Here every checkpoint is kept and tested."""
import json

import b3_common as c

START, END, EVERY = c.START_EPOCH, 26_000, 1000
LR = 2e-5                           # B2's own rate
RUNS = {                            # largest pose error (cm and degrees), learning rate
    "B3_max3_shrink": (3.0, "shrinking"),
    "B3_max5_shrink": (5.0, "shrinking"),
    "B4_max5_sigma": (5.0, "shrinking"),    # exactly B3_max5_shrink, plus sigma inside the network (sigma_act.py)
}   # finished on 24 December (to 27k): B3_max2_const, B3_max5_const, B2_more_const, B3_max2_shrink
LEVELS = (0, 1, 2, 5, 10)           # cm and degrees together
FIRST, OTHER = range(0, 100), range(100, 400)       # scenes for the tests during training / for the chosen epochs
SCENES = {"check": FIRST, "confirm": OTHER, "confirm_told_zero": OTHER}
TOLD = {"confirm_told_zero": 0.0}      # B4 with a wrong sigma: the proof that it uses sigma
LIVE = c.HERE / "live"
OUT = c.HERE / "eval_tune"
GROUP = "B3_tune"

# ---- combinations (combo_eval.py), 400 scenes x 5 levels each
FILES = {
    "B2": "input/B2_seed_0_epoch_20000.pt",
    "B2_18k": "input/B2_seed_0_epoch_18000.pt", "B2_19k": "input/B2_seed_0_epoch_19000.pt",
    "B2_seed_1": "input/B2_seed_1_epoch_20000.pt", "B2_seed_2": "input/B2_seed_2_epoch_20000.pt",
    "max5_22": "weights/B3_max5_const/B3_max5_const_epoch_22000.pt",
}
PARTNERS = {"max5": "max5_22"}       # the B3 that is combined with B2 at 20k
SHARES = (25, 50, 75)                                   # percent of B3
_pair = lambda p, s: {"B2": 1 - s / 100, PARTNERS[p]: s / 100}
COMBOS = {
    "mixes": {
        **{f"weights_{p}_{s}": ("weights", _pair(p, s)) for p in PARTNERS for s in SHARES},
    },
    "corrected": {      # B2 unchanged; the pose finder corrects the pose first
        "B2_corrected_with_sigma": ("corrected with sigma", {"B2": 1.0}),
        "B2_corrected_without_sigma": ("corrected without sigma", {"B2": 1.0}),
        **{f"{m}_corrected_{how}_sigma": (f"corrected {how} sigma", {m: 1.0}) for m in ("B2_seed_1", "B2_seed_2") for how in ("with", "without")},
        **{f"{m}_corrected_with_sigma": ("corrected with sigma", {m: 1.0}) for m in ("B2_18k", "B2_19k")},
    },
}
LOGS = [*RUNS, "POSE_finder", *(f"B4_{name}" for group in COMBOS.values() for name in group)]     # shown live on W&B
CONTEST = ["B2", "B2_pose_finder", "hasan_B4ft", "hasan_B4ft_told_zero", *(f"our_B4_{k}k{told}" for k in (18, 19, 20) for told in ("", "_told_zero")),
           "blend"]      # contest.py
LOGS += [f"B4_contest_{name}" for name in CONTEST]
NEEDED = [f for f in FILES.values() if f.startswith("weights/")]


def learning_rate(run, epoch):
    if RUNS[run][1] == "shrinking":
        return c.learning_rate(epoch)
    return LR * min(1.0, (epoch - START + 1) / 100)     # same short warm-up as the shrinking schedule


def policy_class(run):
    if run.startswith("B4"):
        from sigma_act import SigmaACT
        return SigmaACT
    from models.act import ACTPolicy
    return ACTPolicy


def weights(run, epoch):
    if epoch == START:
        return c.HERE / "input" / f"B2_seed_0_epoch_{START}.pt"
    return c.WEIGHTS / run / f"{run}_epoch_{epoch}.pt"


def folder(run, mode):
    return OUT / (f"{run}_{mode}" if mode in TOLD else run)


def test_epochs(run):
    """Every checkpoint."""
    return list(range(START + EVERY, END + 1, EVERY))


def finished(name):
    path = LIVE / f"{name}.jsonl"
    return path.exists() and '"finished"' in path.read_text()[-60:]


def log(run, row):
    """One JSON line per entry; wandb_live.py on the login machine sends it to W&B."""
    LIVE.mkdir(exist_ok=True)
    with open(LIVE / f"{run}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
