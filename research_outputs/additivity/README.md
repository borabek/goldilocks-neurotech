# Do the factors add up, and are they independent?

Run 19 December 2026. Descriptive, not pre-registered: every input is a result already published
here, and the arithmetic was done after those results were known. Code `analysis/additivity.py`,
result `results/additivity/additivity.json`.

## Why

The paper said four isolated factors do not add up to the whole drop, and never showed the sum.
That is the first thing a reader checks. Showing it changed the claim.

## The sum

| Model | Recorder | Derivation | Position | Population | Sum | Whole drop | Explained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v2 | 0.010 | 0.056 | 0.012 | 0.022 | 0.100 [-0.038, 0.238] | 0.550 | 18% |
| CNN | 0.012 | 0.099 | 0.080 | 0.132 | 0.323 [0.241, 0.406] | 0.431 | 75% |

Sizes are absolute, so the sum is the most generous reading: it treats factors that push in
opposite directions as if they both helped. Intervals are combined as though the four were
independent, which they are not, so the printed interval is narrower than the truth.

**The headline claim was too broad.** "The pieces do not add up to the whole" holds for the feature
model, which leaves four fifths unexplained. For the CNN the four factors reach three quarters of
its drop, and what is missing is closer to a quarter. The paper and the README now say which model
each statement is about.

Until 23 December this table gave the CNN's whole drop as 0.437 and the share as 74%. The drop had been
taken from the class-weighted CNN with temporal context while the four factors were measured on the
plain CNN; both now come from the plain CNN.

## The factors are not independent

The derivation and the position were both measured in both cohorts. The derivation is the one tested here,
because every record carries all five derivations and so gives a spread of its own.

| Model | Spread per record, healthy | Patients | Difference |
| --- | --- | --- | --- |
| CNN | 0.189 | 0.113 | **+0.076 [0.042, 0.114], p < 0.001** |
| v2 | 0.169 | 0.199 | -0.030 [-0.076, 0.015], p 0.19 |
| v2 + gain | 0.206 | 0.235 | -0.030 [-0.081, 0.020], p 0.25 |
| YASA | 0.141 | 0.145 | -0.004 [-0.040, 0.031], p 0.84 |

The CNN's sensitivity to which pair of electrodes is read is nearly twice as large in healthy
sleepers as in apnoea patients. Nothing similar appears in the other three models. A decomposition
assumes each factor costs what it costs regardless of the others; for this model that assumption
fails, which is a reason, and not merely an excuse, for why the parts do not reach the whole.

**Two cautions on that number.** A record's own spread is the largest of five noisy scores minus the
smallest, so it is biased upward and is not comparable with the group-level spread of 0.099 quoted
in Arm D. Only the difference between cohorts is read from it, and only because the records are
about the same length: 987 scored epochs on average in the healthy cohort, 966 in the patient
cohort. If anything the shorter patient records should inflate their spread, which would work
against the direction found.

## What this does not establish

The sum is over four factors that were measurable, not over the factors that exist. Scoring rules,
recording setting, era and centre are all unseparated, and nothing here says the remainder is one
thing rather than several. The interaction test is one factor in one pair of cohorts from one
group; it shows that non-additivity happens, not how much of the shortfall it accounts for.
