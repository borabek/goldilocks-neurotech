# Day 4 (30 November 2026): a guard, a viewer, and a cold read of the paper

Everything here is exploratory. The guard was designed after every external result was known, so its
numbers describe how it would have behaved, not how well it predicts anything new.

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
