"""The last training job. Every checkpoint is kept: on Altay until it is safely on W&B and the PC, then there.

B2_rerun_seed_1/2    B2 from scratch to 15k again, same recipe as before (the first time these epochs were not saved)
B3_max5_seed_1/2     our B3 (= B3_max5_shrink), starting from those reruns at 15k, to 23k
B3ft_altay_seed_S    Madina's B3ft recipe:  B2 (20k, seed S), log-uniform noise 0.1-5 at full strength, 30% clean, rate 2e-5
B4ft_altay_seed_S    Hasan's B4ft recipe:   the same, plus the size of the error as two extra inputs
                     B3ft and B4ft of one seed see exactly the same pictures, noise and order, so that input is the only difference."""
import b3_common as c

SAVE_EVERY = {"B2_rerun": 1000, "B3_max5": 1000, "B3ft_altay": 1000, "B4ft_altay": 1000}
ENDS = {"B2_rerun": (0, 15_000), "B3_max5": (15_000, 23_000), "B3ft_altay": (0, 5_000), "B4ft_altay": (0, 5_000)}
RUNS = [f"{kind}_seed_{s}" for kind in ("B2_rerun", "B3_max5") for s in (1, 2)] + \
       [f"{kind}_seed_{s}" for kind in ("B3ft_altay", "B4ft_altay") for s in (0, 1, 2)]
LARGEST = 5.0
LR = 2e-5
FULL_NOISE = 100_000        # the loader's epoch number for fine-tuning; past the end of the noise ramp (b3_common.strength)

# ---- where is the peak? (during fine-tuning)
TESTED = (1000, 2000, 3000, 4000, 5000)
LEVELS = (0, 1, 2, 5)       # cm and degrees together
PEAK_SCENES = range(200)    # of the 400 development scenes
# ---- B3ft against our B3 (at the end), on the 400 scenes of the B4 test
FINAL_LEVELS = (0, 1, 2, 3, 5)
MAX5_EPOCHS = (19_000, 20_000, 21_000)      # chosen earlier with seed 0
COMPARE = "LAST_B3_comparison"
LOGS = [*RUNS, COMPARE]


def split(run):
    kind, seed = run.split("_seed_")
    return kind, int(seed)


def weights(run, epoch):
    if run == "B3_max5_seed_0":
        run = "B3_max5_shrink"
    return c.WEIGHTS / run / f"{run}_epoch_{epoch}.pt"


def start_file(run):
    kind, seed = split(run)
    if kind == "B2_rerun":
        return c.HERE / "input" / "B2_seed_0_epoch_20000.pt"        # only its settings are used
    if kind == "B3_max5":
        return weights(f"B2_rerun_seed_{seed}", 15_000)
    return c.HERE / "input" / f"B2_seed_{seed}_epoch_20000.pt"


def loader_epoch(run, epoch):
    """The shared loader draws every random choice from this number: another million per seed."""
    kind, seed = split(run)
    return seed * 1_000_000 + epoch + (FULL_NOISE if kind.endswith("ft_altay") else 0)


def learning_rate(run, epoch):
    return c.learning_rate(epoch) if split(run)[0] == "B3_max5" else LR


def policy_class(run):
    if run.startswith("B4"):
        from sigma_input import InputSigmaACT
        return InputSigmaACT
    from models.act import ACTPolicy
    return ACTPolicy
