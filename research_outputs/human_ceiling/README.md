# The human ceiling in both cohorts

Run 16 December 2026. Descriptive, not pre-registered: no threshold was set and no prediction was
tested. Result file `results/human_ceiling/human_ceiling.json`, code `analysis/human_ceiling.py`.

## Why

The paper quotes a human ceiling for DOD-H: each of the five scorers against the consensus of the
other four. It then measures the patient cohort's models without a ceiling of their own, so the
population result was being read against a line drawn in healthy sleepers. Both are now computed
from the same pinned scorer files with the same rule.

| Cohort | Nights | Per scorer | Mean over nights |
| --- | --- | --- | --- |
| DOD-H, healthy | 25 | 0.690 to 0.789 | 0.757 [0.718, 0.790] |
| DOD-O, apnoea | 55 | 0.694 to 0.744 | 0.708 [0.675, 0.737] |

The DOD-H range reproduces the figure already in the paper exactly, which is the check that the
method is the same one.

## What it says

**The ceiling is lower in patients, and not by enough to matter here.** The intervals overlap, so
this is not evidence that apnoea makes scoring harder for people; the earlier B5 test, which
compared pairwise agreement directly, also found no significant difference (0.701 against 0.675,
p 0.31). What the ceiling gives is the right comparator: in the patient cohort the best model, YASA,
sits 0.105 below it, and the headband models about half a kappa below.

**It does not explain the population result.** Between the two cohorts the ceiling differs by
about five hundredths, on intervals that overlap, while the CNN falls by 0.132 and YASA by 0.109.
If patients were simply harder to score, humans and models would lose together. They do not: the
models move by a factor of two or more than the ceiling does, and the ceiling is not shown to move
at all.

**Where the scorers themselves sit is worth noticing.** In the healthy cohort one scorer is at 0.690
while another is at 0.789, a spread of a tenth of a kappa between two trained technologists reading
the same nights. In the patient cohort that spread narrows to 0.694 against 0.744. Any claim that a
model is "close to human agreement" has to say which human.

## Limits

One group's scorers and one protocol; five scorers is enough for a consensus but thin for a
distribution. The consensus each scorer is measured against is built from four others in DOD-H and
four in DOD-O, so the two are comparable to each other, but neither is comparable to a ceiling built
from a different number of readers. Nothing here was pre-registered, and the comparison was chosen
after the population result was known, which is the weakest footing a number in this project can
have; it is reported as a comparator, not as a finding.
