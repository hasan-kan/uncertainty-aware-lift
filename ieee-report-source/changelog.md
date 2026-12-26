# Changelog: `main.tex` → `main_madina.tex`

Main changes from the first draft of our report to the current version.

**Results from the final test are unchanged.** Every method, noise level and success rate in the main table is the same. What changed is the wording, the structure, and which details we show.

## Please check

- [ ] **Possible faulty trials (Fuat).** Scenes 24–47 with a correct pose (0 cm, 0°) score far lower than expected:

  | Method | Seed | Checkpoint | Lifted | Comparison on the same scenes |
  |---|---|---|---|---|
  | B2 + pose finder | 0 | 18k | 0/24 | 16/24 at 0.5 cm, 1° (same corrected pose) |
  | B2 + pose finder | 1 | 18k | 0/24 | 14/24 at 0.5 cm, 1° (same corrected pose) |
  | B4, estimated σ | 2 | 1k | 1/24 | 16/24 for B4 with true σ |

  The cause is unknown, and the numbers in the report are not corrected. If a rerun confirms the fault, the finder's cost with a correct pose would be about 3.3 points instead of 4.5. A comment in the RQ4 section of the .tex lists the values and figures to update.
- [ ] **GPUs.** The text now names A100 and H200, taken from our Slurm scripts. Confirm this and add the VRAM (red TODO).
- [ ] **"11 s per epoch" on Kaggle.** This is new in the text and has no source in the repo.

## Corrected or softened claims

| Topic | Draft | Now |
|---|---|---|
| Why estimating σ fails (RQ4) | One measured error leaves σ ambiguous | Knowing the true error size would predict σ well (0.6 cm, 0.8°). The estimate fails because a few images get a very wrong pose |
| Longer training of B3 (RQ2, future work) | Named as a confound, with a longer B2 run left for future work | Reports the longer B2 run we already have: 22.8% against 35.8% for B2 (one seed, development scenes). Extra training is unlikely to explain B3's gain, but may explain part of its loss with correct poses |
| "σ does not help" (RQ3) | Limited to one way of giving σ | Adds a second B4 design, which showed no clear gain either (+0.5 points, −1.2 to 2.1) |

## Structure

- **B1–B4 and the pose finder are defined in the introduction**, before the research questions. The main findings follow directly after.
- **Methodology follows one idea:** make the policy *tolerate* a wrong pose (B3, B4), or *fix* the pose first (pose finder).
- **The direct regressor is presented as the first attempt** that led to the pose finder.
- **Experiments are reorganized** into environment and dataset, baselines, metrics, training setup, checkpoint choice, earlier tests, and changes from the proposal.
- **RQ1–RQ3 each open with a finding and include a takeaway.** RQ4 gives one short verdict per approach.
- **Contributions are bullet lists** with a short title per person.

## Added

- A plain definition of camera conditioning.
- The failed first B3 (uniform noise, about 36% at every level) and why we changed to log-uniform noise.
- A list of changes from the proposal.
- A table with the most important differences and their 95% ranges.
- A note that B3 and B4 both scored highest at the first saved checkpoint (1k), so shorter fine-tuning might work better.
- The Colab GPU used for the regressor, and a link to the repository on the title page.

## Simplified

- **Abstract:** only the main results remain.
- **Problem definition:** less notation. The success probability formula is now a sentence.
- **Pose finder:** the equation has only the main term, and every symbol and the Huber cost are explained.
- **Ray map:** same equation, with an explanation of what the two parts mean.
- **95% ranges:** mostly moved from the text to the new table.
- **B3 schedule choice:** shortened, but still says that we overrode our planned tie-break.

## Removed

- **ACT and training internals:** layer sizes, loss details, crop sizes, batch composition, software versions, random seeds.
- **Two tables:** B4 outcome changes per σ input (now "about 1% of trials") and σ prediction errors (now in the text).
- **Smaller results:** B4 − B3 per seed, B3 and B4 success per checkpoint, and exact trial counts.
- **Seed deviations** in the "B2 + finder, true σ known" row.
- **References:** domain randomization, and the four that pointed to our own repository.
