# Arm C — REM sleep behaviour disorder on the CAP Sleep Database

Pre-registered 11 December 2026, before any CAP file was downloaded. Run 20 December 2026.

## The result in one line

The gate closed. The frozen headband models cannot stage these recordings at all, so the arm makes
no statement about REM sleep behaviour disorder, about Parkinson's disease, or about any clinical
use. That was the outcome the gate was written to produce, and it was written to be hard to argue
with after the fact.

## The gate

Fixed before the data: mean per-person REM recall at or above 0.60 **and** kappa at or above 0.50,
on the healthy sleepers, for at least one frozen headband model. On the nine controls:

| model | kappa | REM recall |
|---|---|---|
| v2 | 0.304 [0.196, 0.416] | 0.550 [0.316, 0.774] |
| v2 + q75 gain | 0.347 [0.293, 0.403] | 0.166 [0.008, 0.385] |
| frozen CNN | 0.108 [0.076, 0.155] | 0.117 [0.049, 0.223] |
| YASA (not a headband model, not gated) | 0.704 [0.642, 0.774] | 0.886 [0.771, 0.966] |

No headband model clears either threshold, let alone both.

## What is worth keeping anyway

**The data is fine; the models are not.** YASA stages the same nine recordings at kappa 0.704. A
reader could have concluded that these recordings are simply unscoreable. They are not.

**v2 scores better on CAP than on DOD-H**, by +0.192 [0.078, 0.311], p = 0.0008. This contradicts
the arm's own first prediction. An Italian clinical recording scored under
Rechtschaffen and Kales rules is easier for the feature model than a five-scorer research dataset. Only the CNN fell as predicted, by −0.188 [−0.260, −0.112]. Whatever orders these datasets
by difficulty, it is not how current their scoring rules are.

## Verdicts

| prediction | verdict |
|---|---|
| C1, both headband models worse on CAP than DOD-H | contradicted for v2, supported for the CNN |
| C2, REM recall below 0.40 for both, both groups | supported for the CNN, not for v2 |
| C3, staging worse in the RBD group | computed as registered, **uninterpretable** |
| C4, amplitude rule fires more on CAP than DOD-H | split: 90% of CAP clears the majority, but DOD-H is 96% |
| C5, YASA loses less ground than both | not supported — only the CNN loses ground |
| C6, confusion matrices per group | descriptive, in the result files |

C3 is uninterpretable twice over: the gate closed, and the groups are **37 years apart** in mean age
(controls 33, 7 women and 2 men; RBD 71, 3 women and 18 men). The plan allowed ten years, so the
difference is one of age and disorder together. Until 23 December this page said the database gave no ages. That was wrong: the annotation headers hold none, but the database publishes them for
every record in `gender-age.xlsx`. It is reported for completeness only:
v2 −0.141 [−0.264, −0.018], YASA −0.254 [−0.364, −0.145].

## Departures

The first two were logged before scoring, the third was found after it.

- **`rbd10` and `rbd11` are one recording.** Byte-identical signals over 6,435,000 samples;
  only the annotations differ, agreeing on 0.983 of 858 epochs (15 epochs differ). Both appear in
  the database's own RECORDS file. `rbd11` was dropped, by name order, before any scoring. Counting
  them as two people would have narrowed every bootstrap interval using the RBD group.
  See `results/rbd_arm/duplicate_check.json`.
- **Seven of sixteen healthy sleepers carry no frontal bipolar derivation** and are excluded by the
  rule fixed before the data (`n6`, `n7`, `n9`, `n12`, `n13`, `n14`, `n15`). They record referential
  montages instead. The exclusion falls entirely on the control group, so the gate rests on nine
  people rather than sixteen. No threshold was moved to accommodate that.
- **`report()` did not evaluate C1, C2, C4 and C5**, though the plan states them. Found after the
  arm had run. They were computed afterwards by `analysis/rbd_arm_remaining.py` from the arm's own
  saved per-record output, with the same bootstrap and the same seed, applying the thresholds as
  written. No threshold, direction or comparison was chosen after seeing the data.

## Environment

`results/rbd_arm/environment.json` records the package versions this arm ran on. It is the first
arm in the project to do so; the earlier arms recorded none, which is a gap in their reproducibility
rather than a problem with this one. The frozen v2 model was pickled under scikit-learn 0.24.2 and
is loaded under 1.9.1, which scikit-learn warns can change behaviour — that applies to every arm
equally and is noted here because it was noticed here.

## Files

- `results/rbd_arm/summary.json` — the gate, per-group metrics with person-level bootstrap intervals, C3
- `results/rbd_arm/remaining_predictions.json` — C1, C2, C4, C5
- `results/rbd_arm/c6_confusion.json` — C6
- `results/rbd_arm/demographics.json` — age and sex of the scored records
- `results/rbd_arm/duplicate_check.json`, `results/rbd_arm/environment.json`
- `results/rbd_arm/<record>.json` — per record
- `analysis/rbd_arm.py` (pre-registered), `analysis/rbd_arm_remaining.py`, `analysis/rbd_arm_c6.py` and
  `analysis/rbd_arm_ages.py` (after the fact)
- `scripts/fetch_cap.py` — fetch and compact
