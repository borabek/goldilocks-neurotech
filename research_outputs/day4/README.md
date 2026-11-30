# Day 4 (30 November 2026): a guard, a viewer, a cold read, and the test that changed the paper

Everything here is exploratory except the PSG channel test in the last section, which was
pre-registered before its data was opened and which contradicted three of its four predictions.
The guard was designed after every external result was known, so its numbers describe how it would
have behaved, not how well it predicts anything new.

## A label-free shift guard (`src/shift_check.py`)

The paper's practical message is that a headband score says little about a new recorder. The obvious
follow-up is whether a model can notice, without any labels, that a recording does not look like its
training data, and refuse to report a sleep-time figure. `src/shift_check.py` reads the v2 feature file
for a recording and computes three things:

- recording length, flagged above 14.4 hours (the same rule as the sleep-window detector);
- the gain estimate behind the label-free calibration (the 75th percentile of per-epoch log SD,
  against the median of the training nights), flagged outside the range seen in training;
- the median share of 16-30 Hz power, flagged below the training minimum.

The envelope comes from the 59 BOAS fitting nights only and is stored in
`results/shift_guard/envelope.json`. v2 depends on amplitude features, so its figure is withheld when
the amplitude check fires; the CNN normalises amplitude away but leans on beta, so its figure is
withheld when the beta check fires. A long recording is not withheld, only sent through the
sleep-window detector first.

## What it would have done (`analysis/shift_guard_eval.py`, `results/shift_guard/shift_guard_eval.json`)

A large error is more than 60 minutes of sleep-time error; a good figure is 30 minutes or less.

| Dataset | Recordings flagged | v2: large errors stopped | v2: good figures withheld | CNN: large errors stopped |
| --- | --- | --- | --- | --- |
| BOAS test | 0 of 20 | 0 of 4 | 0 of 13 | 0 of 1 |
| Sleep-EDF | 20 of 20 (all long) | 0 of 12 | 0 of 5 | 0 of 20 |
| DOD-H | 24 of 25 | 7 of 8 | 7 of 7 | 0 of 3 |
| HMC | 3 of 25 | 1 of 6 | 1 of 14 | 0 of 2 |

Three honest readings:

1. On the headband's own test people it stays silent, which is the minimum requirement.
2. On DOD-H it catches nearly every bad v2 figure, but only because it withholds nearly everything,
   including all seven good ones. The amplitude check is a device detector there, not an error
   detector. That is still the right behaviour for a product (a new recorder should be recalibrated
   before figures are shown), but it is not evidence that the guard can tell good nights from bad.
3. It does nothing for the CNN. The beta check fires twice in 95 external recordings and never on a
   night with a large CNN error. Whatever breaks the CNN on new recorders is not visible in these
   summary statistics.

So the guard is worth keeping as a cheap first line for v2 and as a length check for everyone, but the
CNN needs something else, and its own confidence is not it either: the day 3 risk-coverage curves show
its most confident Sleep-EDF epochs are mostly wrong. That stays an open problem.

This differs from the gate described in the paper's risk-coverage section, which withholds when the
gain estimate is far from one rather than outside the training range, and which does not look at
length or beta. The paper's numbers are for that simpler gate and are unchanged. Five unit tests on
synthetic features are in `tests/test_shift_check.py`.

## Viewer v4 (`src/make_viewer.py`, `results/viewer/index.html`)

One HTML file, no network needed apart from fonts, with all data embedded. For every test recording on
all four datasets it shows the expert hypnogram, the v2, CNN and YASA outputs on scored epochs, and the
guard's verdict with its reasons. Below that are the main table, the ranking chart, the five-seed panel
and the pre-registered verdicts, all read from the result files. `index.html#dodh` opens a dataset
directly. Regenerate with `python src/make_viewer.py`.

Looking through it turned up one thing worth stating plainly: on many BOAS test nights the headband's
quality check keeps only part of the night (26% of epochs for sub-1, mostly the first two hours). Every
metric in the paper is computed on scored epochs, as the methods say, but the viewer makes the size of
that restriction visible in a way the tables do not.

## Cold read of the paper

I read `paper/main.pdf` as a reviewer would, without the code open, and listed what a sceptical reader
would push on. The changes made:

- The abstract now leads with the eight-model taus and gives the 19-model test with its caveats and
  p-values, instead of presenting the wider test as the main result.
- YASA's advantage is described as a training-data effect (it was trained on many PSG cohorts), not as
  evidence about architecture.
- Two sentences that explained the CNN's failure by a single mechanism were softened to what the band
  occlusion actually shows.
- The human inter-scorer figure is now clearly marked as a reference point from the literature, not
  something measured here.

`scripts/verify_claims.py` passes on the revised paper.

## The same nights on the PSG amplifier (`analysis/boas_psg_channels.py`)

Reading the paired-PSG proposal in `roadmap/` made it obvious that part of that study needs no lab
and no money. BOAS recorded a full PSG at the same time as the headband and publishes both, and the
expert scoring in `sub-*_task-Sleep_acq-psg_events.tsv` is already this project's reference. So the
frozen models can be run on the PSG channels of the same 20 test people with the people, the nights,
the epoch grid and the labels all held fixed. Only the amplifier (Micromed instead of Bitbrain), the
electrodes (gel cup instead of dry forehead) and their position change.

Pre-registered first, pushed before any PSG signal was read (`PREREGISTRATION.md`, last addendum).
Every file was checked against the SHA-256 in the pinned OpenNeuro commit's annex pointer before use.

| Model | Headband kappa | PSG frontal (F3, F4 vs M1) | Paired change |
| --- | --- | --- | --- |
| v2 | 0.661 | 0.651 | -0.010 [-0.080, 0.047], p 0.82 |
| CNN | 0.728 | 0.740 | +0.012 [-0.021, 0.043], p 0.45 |
| YASA | 0.532 | 0.604 | **+0.072 [0.028, 0.122]** |

Three of the four pre-registered predictions were contradicted. The headband models do not notice the
device change at all. YASA, trained on clinical PSG, improves on it, which is both expected and a
check that the PSG input is being read correctly.

Two secondary results:

- **Placement costs more than hardware.** Moving to central channels (C3, C4) costs the CNN -0.123
  [-0.177, -0.069] and v2 -0.043 [-0.086, -0.002]. Real, but a fraction of the external gaps.
- **The guard does not fire on a genuine device change.** The amplitude check fired on 1 of 20 frontal
  PSG recordings, against 24 of 25 on DOD-H. So it is not detecting "a new recorder"; it is detecting
  something specific to DOD-H.

A fairness check: the headband's quality rule keeps fewer epochs than the PSG's on some nights, so the
comparison was repeated on the 17,711 epochs both inputs score. Same answer (v2 -0.017, CNN +0.011).

### What this does to the paper

The pre-registration said that if the drop were small, the people, the scorers and the scoring rules
carry most of the DOD-H and HMC gap, the paper's emphasis on the device is too strong, and the
Discussion gets rewritten. That is what happened:

- The title changed from "Held-out people are not a new device" to "The recorder is not what breaks
  it", because the old one asserts the thing this test contradicts.
- A new Results section reports the test and its failed predictions.
- The Discussion now says plainly that "device shift" was my own framing until this test, and that the
  external collapse belongs to what else changes with the dataset. It also says the study cannot
  apportion the blame between population, scorers and rules, because its datasets change all of them
  together, and names the two experiments that would (one dataset rescored by another laboratory's
  scorers; one device used in two populations).
- Limitations notes what this test does not show: one laboratory, one night per person, labels scored
  on the PSG signals themselves, and 20 people, which rules out a DOD-H-sized drop but not a small one.

The honest summary is that the paper's practical rule survives and its explanation did not. A score on
held-out people still fails to predict a new dataset. The reason is not the hardware.

## One-command check from a clean clone (`scripts/clean_clone_check.sh`)

`sh scripts/clean_clone_check.sh` clones the repository fresh from GitHub, installs the pinned
`requirements.txt` into a new virtual environment, and runs the tests, the claim checker, the v2
reproduction from the frozen weights and the paper's main table, comparing every regenerated value
with the committed one. Run on commit `a27d4b7`: 30 tests pass, 588 figures checked with none
unsupported, all file hashes match, and `benchmark.json` reproduces with 0 of 902 values differing.

Re-running does change six result files, and that is worth being precise about rather than hiding:
every difference is at the last digit of a double (largest 2.2e-16), which is what floating-point
arithmetic does on a different machine. The script prints the count and says what size of change is
acceptable, so anyone checking the repository sees the same thing I did.

The check deliberately leaves out the CNN scripts and the external re-scoring, because they need the
EEG caches and the JAX environment in `requirements_live.txt`. CI covers those on every push.
