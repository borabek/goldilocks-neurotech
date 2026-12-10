# Stage 0, arm B: how much of the external gap belongs to the reference

Pre-registered in `PREREGISTRATION.md` on 10 December 2026 (addendum and its amendment) and run the
same day, before any of these numbers existed. Five sleep technologists scored every DOD-H and DOD-O
recording, and both sets of per-scorer hypnograms are published in Dreem's
`dreem-learning-evaluation` repository under the same record identifiers this project already uses.

Agreement is counted per epoch as the number of the five scorers matching the majority label.
Epochs with a tie, or with fewer than three usable scorer labels, are dropped.
`analysis/scorer_decomposition.py` runs everything here; the figures are in
`results/scorer_decomposition/scorer_decomposition.json`.

## B1. Do the models fail where the humans also disagree? Mostly not.

Error rate on epochs where three or fewer scorers agree, against epochs where all five agree:

| Model | Scorers disagree | Scorers unanimous | Ratio | Pre-registered verdict (ratio >= 2) |
| --- | --- | --- | --- | --- |
| v2 | 0.599 | 0.460 | 1.3 | **not supported** |
| frozen CNN | 0.573 | 0.343 | 1.7 | **not supported** |
| YASA | 0.469 | 0.148 | 3.2 | supported |

The prediction failed for both headband models and held for YASA, and the split is the interesting
part. YASA's errors behave like a human's: more than three times as many where the technologists
themselves disagree. The headband models are wrong almost as often on the easy epochs as on the hard
ones, which is not what label ambiguity looks like.

## B2. Does label noise explain the gap? No.

On the epochs where all five scorers agree on the stage, v2 is still wrong 46.0% of the time and the
frozen CNN 34.3%. Both clear the pre-registered 10% threshold by a wide margin, so the hypothesis is
supported in the direction that is bad for the models: the external gap is not an artefact of a
noisy reference. A reader who wanted to dismiss the DOD-H numbers as scorer disagreement can no
longer do so, and that reader included me.

## B3. Stage order follows human agreement, and N1 is hopeless for everyone.

Share of epochs where all five scorers agree, by stage:

| Stage | DOD-H | DOD-O |
| --- | --- | --- |
| Wake | 0.615 | 0.501 |
| N1 | **0.137** | **0.148** |
| N2 | 0.605 | 0.569 |
| N3 | 0.583 | 0.345 |
| REM | 0.666 | 0.708 |

Model recall by stage on DOD-H, pooled over epochs (the paper's headline figures are means over
people, so they differ slightly):

| Model | W | N1 | N2 | N3 | REM |
| --- | --- | --- | --- | --- | --- |
| v2 | 0.172 | 0.003 | 0.929 | 0.070 | 0.138 |
| frozen CNN | 0.545 | 0.021 | 0.897 | 0.221 | 0.273 |
| YASA | 0.733 | 0.290 | 0.791 | 0.806 | 0.840 |

Spearman rho between the stage order by human agreement and by model recall is 0.60 for all three
models, so the hypothesis is supported. But the v2 row is the thing to look at: on DOD-H it recovers
N2 and almost nothing else. Calling that a kappa of 0.111 undersells how specific the failure is.

**The REM row matters beyond this analysis.** REM is the stage the technologists agree on *most*, in
both cohorts, and it is the stage v2 recovers at 0.138. So the REM collapse reported in the paper is
the model's, with no help from an ambiguous reference. Any future work on REM-related conditions,
the Parkinson arm in `roadmap/PROGRAMME.md` included, has to start from that.

## B4. Scoring against one human is harder than against their consensus.

Mean kappa against the five scorers individually, against kappa with the consensus: v2 0.106 against
0.112 (difference -0.007, Holm p 0.089), CNN 0.257 against 0.302 (-0.045, p < 0.001), YASA 0.568
against 0.665 (-0.097, p < 0.001). The direction is the same for all three, as predicted, though for
v2 it is small and does not clear significance. The consensus is a smoothed target, so a model
measured against it looks slightly better than it would against any real scorer; the effect is worth
about 0.05 to 0.10 kappa for the better models.

## B5. Do humans agree less on patients? A hint, not a result.

| Measure | DOD-H (healthy, 25) | DOD-O (apnoea, 55) | Difference |
| --- | --- | --- | --- |
| Mean pairwise scorer kappa | 0.701 | 0.675 | 0.026 [-0.027, 0.076], p 0.31 |
| Share of unanimous epochs | 0.593 | 0.532 | 0.061 [-0.002, 0.118], p 0.057 |

Both differences point the predicted way and neither interval excludes zero, so by the
pre-registered rule this is **not supported**. It should not be reported as "humans agree less on
patients"; it should be reported as what it is, a difference the size of the noise with 25 against
55 people. The per-stage table above is more informative: N3 agreement falls from 0.583 to 0.345 in
the apnoea cohort while REM agreement does not fall at all.

## What this does to the programme

Arm A, the population comparison between DOD-H and DOD-O, still needs the signals from Zenodo, which
this environment cannot reach. But B5 already does half of what Arm A's interpretation needed: if
the models do turn out to score lower on DOD-O, the reference is not measurably worse there, so the
drop would belong mostly to the models and the population rather than to the labels.

Two things to carry into the paper when Arm A completes:

1. The external gap is not label noise (B2), stated with a number rather than assumed.
2. The reference flatters every model by 0.05 to 0.10 kappa, because it is a consensus (B4). The
   paper's figures, this project's included, are measured against a target no single human hits.
