# v1.1.0

Two things: a correction to results published in v1.0.0, and a new pre-registered arm.

## Correction

Two of the 25 DOD-H recordings were scored against labels half an hour out of step with the signal.
Both carry a lights-off offset of 60 epochs, and that is the size of the shift. It was found while
pinning the source of the reference labels, and the evidence is each recording's own hypnogram: the
published predictions align with it at +60 epochs, where YASA scores 0.770 and 0.647, against -0.010
and -0.027 at the offset used.

What moved, in the population arm:

| | Published | Corrected |
| --- | --- | --- |
| DOD-H frontal, v2 | 0.217 | 0.222 |
| DOD-H frontal, v2 + gain | 0.389 | 0.423 |
| DOD-H frontal, CNN | 0.250 | 0.266 |
| DOD-H frontal, YASA | 0.654 | 0.712 |
| Population effect, YASA | +0.051 [-0.054, 0.140] | +0.109 [0.052, 0.166] |

One conclusion flips. YASA's population effect was reported as indistinguishable from zero, which
read as the polysomnography-trained model being robust to the change from healthy volunteers to
apnoea patients. It is not: corrected, the interval excludes zero and the effect is about the size
of the CNN's. The sentence "only the CNN's interval excludes zero" was wrong and is gone.

**DOD-O is unaffected**, identical to the last decimal place. **The main benchmark table is
unaffected and this was checked, not assumed**: for all 25 DOD-H records its reference is exactly as
long as the recording's own hypnogram, agrees with it on 0.90 to 0.99 of scored epochs, and is
reproduced epoch by epoch from the pinned scorer source. So the ranking result, the human ceiling
and the recorder result stand as published.

The corrected run replaces the published one; the superseded run is kept unchanged in
`results/population_arm_superseded/` so every comparison can be checked. Full account:
`docs/CORRECTION_2026-12-12.md`.

## New: Arm D, the derivation, registered properly

The decomposition's largest factor was also its weakest, because the comparison was chosen after a
montage mismatch forced a channel change. It is now registered and run once on five derivations the
two DOD cohorts share, 25 DOD-H and 55 DOD-O nights, with the nights, labels and model held fixed.

- The derivation is a real factor and a smaller one than the exploratory contrast suggested: the
  whole spread across five derivations is 0.056 [0.036, 0.096] for v2 on DOD-H.
- The prediction about electrode spacing was contradicted with its sign reversed. Longer
  front-to-back derivations should have seen more cortex and scored better; they score worst. The
  best derivation for every headband model in both cohorts is F3-M2, the one closest to what they
  were trained on.
- YASA on C3-M2 reaches 0.723, above the weakest of the five technologists at 0.690.

Nothing in that arm is advice about electrode placement: no forehead headband can record F3-O1 or
F4-O2. Write-up: `research_outputs/arm_d/README.md`.

## Also in this release

- The reference labels are pinned to a commit and fetched by `scripts/fetch_scorers.sh`, so they are
  reproducible from the repository instead of depending on a directory that was never kept.
- Every DOD reference is now held against the hypnogram stored inside the recording before anything
  is scored, and a run whose windows are out of step stops with a message saying so. Five tests
  cover it, including this shift.
- The claim checker measures and reports its own false-pass rate. A made-up three-decimal figure
  matches some saved value about 96 times in 100, so the headline figures in the README and the
  submission abstracts now go through templates filled from the result files, the way the paper's
  macros already did, and the checker fails if a rendered page drifts from its template.
- A decomposition figure, bootstrap bands on the ranking figure, a registered pre-registration for
  an RBD arm on the CAP database with its code and stage mapping, a submission calendar with checked
  deadlines, and a corrected account of what each dataset's access actually requires.

Research software. Not for clinical use.
