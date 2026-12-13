# Correction: a 30-minute label misalignment in two DOD-H records

Found 12 December 2026, while pinning the source of the reference labels for Arm D. It affects
results already published in this repository and in release v1.0.0.

## What is wrong

Two of the 25 DOD-H recordings, `5bf0f969-304c-581e-949c-50c108f62846` and
`b5d5785d-87ee-5078-b9b9-aac6abd4d8de`, were scored against labels **60 epochs, half an hour, out of
step with the signal**. The models' outputs for those nights were compared with the wrong part of
the night.

Both records carry a lights-off offset of exactly 60 epochs, and that is the size of the shift, so
the offset was almost certainly applied on one side of the comparison and not the other. The exact
path cannot be reconstructed: the compact signal files and the scorers directory that run used were
not kept in this repository, and this note does not claim a mechanism it cannot show. What it shows
is the outcome, measured below. The same class of failure was caught in DOD-O before that cohort was
scored; the check that caught it there was never applied to DOD-H.

## The evidence

Each DOD record carries its own consensus hypnogram inside its HDF5 file, aligned with the signal by
construction. Comparing the published predictions against that hypnogram at every offset:

| Record | Published prediction aligns at | Kappa there | Kappa at the offset used |
| --- | --- | --- | --- |
| 5bf0f969 | +60 epochs | 0.770 | -0.010 |
| b5d5785d | +60 epochs | 0.647 | -0.027 |

A kappa below zero for a polysomnography-trained scorer on a clean clinical recording is not a
result; it is a symptom, and it should have been questioned when it was first produced.

## What changes

Re-running the population arm against the reference labels pinned at
`Dreem-Organization/dreem-learning-evaluation` commit `1e4c142d`, with nothing else altered:

| Group | Model | Published | Corrected | Change |
| --- | --- | --- | --- | --- |
| DOD-H frontal | v2 | 0.217 | 0.222 | +0.005 |
| DOD-H frontal | v2 + gain | 0.389 | 0.423 | +0.035 |
| DOD-H frontal | CNN | 0.250 | 0.266 | +0.015 |
| DOD-H frontal | YASA | 0.654 | 0.712 | +0.058 |
| DOD-H central | v2 | 0.206 | 0.210 | +0.004 |
| DOD-H central | v2 + gain | 0.288 | 0.310 | +0.022 |
| DOD-H central | CNN | 0.172 | 0.185 | +0.014 |
| DOD-H central | YASA | 0.666 | 0.723 | +0.057 |

**DOD-O is unaffected**: every group and every model is identical to the last decimal place, which is
what you would expect, because the equivalent problem was caught there before scoring.

The corrected run is kept beside the published one, in `results/population_arm_pinned/`, rather than
replacing it, so the two can be compared.

## What it does and does not change about the paper's claims

- The **population comparison** (healthy against apnoea patients) is DOD-H minus DOD-O, so it moves
  by the DOD-H change above, in the direction of a larger healthy-minus-patient difference.
- The **position comparison** (frontal against central) within DOD-H moves very little, because both
  sides shift together.
- The **recorder result**, which is BOAS against its own simultaneous polysomnography, does not
  involve DOD-H at all and is untouched.
- The **ranking result**, that performance on held-out headband people does not predict performance
  on an unseen dataset, does not depend on these two records: the DOD-H kappas move by thousandths
  for the feature model and by 0.015 for the CNN, and YASA was already far above every headband
  model.
- **The main benchmark table is sound. This was checked, not assumed.** That column goes through
  `epochs_dodh`, which takes its epoch count from the hypnogram stored inside each record rather
  than from the scorer files. Two tests settle it, both on the published outputs in
  `results/external_dodh/predictions/`. First, for all 25 records the reference is exactly as long
  as the record's own hypnogram and agrees with it on 0.90 to 0.99 of scored epochs; the two records
  broken in the population arm are 947 and 918 epochs here, matching their recordings, with YASA at
  0.749 and 0.725 rather than below zero. Second, rebuilding the reference from the pinned scorer
  source gives output identical to the published reference for all 25 records, epoch by epoch. So
  the ranking result, the human ceiling and everything else that rests on that table are unaffected,
  and that part of the work is reproducible from the pinned source.

  Two records, `14c012bd` and `f2a69bdc`, do carry low YASA kappas (0.269 and 0.234). Their windows
  match and their references agree with the recording, so these are hard nights, not misaligned
  ones.

## What the correction changed in the conclusions

One reading flips. Before the correction YASA's population effect was +0.051 with an interval
spanning zero, which read as the polysomnography-trained model being robust to the change from
healthy volunteers to apnoea patients. Corrected, it is +0.109 [0.052, 0.166], an interval that
excludes zero and an effect about the size of the CNN's. The paper said "only the CNN's interval
excludes zero"; that sentence was wrong and has been replaced.

The rest moves without changing meaning: the feature model's population effect goes from +0.017 to
+0.022 and stays indistinguishable from zero, the CNN's from +0.117 to +0.132, the position effect
by a thousandth, the exploratory derivation contrast from +0.106 to +0.111.

## What has been done

1. The reference source is pinned and fetched by `scripts/fetch_scorers.sh`, so it is reproducible
   from this repository rather than depending on a directory that was never kept.
2. `src/external_eval.py` now holds every DOD reference against the hypnogram stored inside the
   recording before anything is scored, and stops the run when they are out of step; five tests
   cover it, including this shift. `analysis/derivation_arm.py` and `analysis/rbd_arm.py` assert
   that the label window matches the signal and record which reference and transition prior they
   used.
3. **The corrected run has replaced the published one.** `results/population_arm/` is now the
   corrected run; the superseded one is kept, unchanged, in `results/population_arm_superseded/`,
   so every comparison on this page can be checked rather than taken on trust.
4. The paper, the README, the stage-0 write-up and the viewer are rebuilt on the corrected numbers,
   each carrying a note of what changed.

## What has not been done

Release v1.0.0 is left as it was published. Superseding it is a separate act: the next release
carries the corrected numbers and says in its notes what moved, and v1.0.0 stays in the record as
what was published on 11 December 2026, with this note attached to it.
