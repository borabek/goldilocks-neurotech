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

---

# Stage 0, arm A: the population, with the recorder and the laboratory held fixed

Pre-registered before DOD-O was opened, with the montage deviation and the channel choice logged
before anything was scored. DOD-H is 25 healthy volunteers, DOD-O is 55 apnoea patients, recorded by
the same group on the same device and scored by five technologists under the same protocol. Both
cohorts are scored here on F3_F4 and F3_M2, the two frontal derivations they share, which meant
re-scoring DOD-H on channels its published result did not use. `analysis/population_arm.py`,
results in `results/population_arm/population_arm.json`.

## An alignment bug, caught before the numbers were believed

The first run gave kappa 0.088 for YASA on DOD-O, against 0.654 on DOD-H. YASA is trained on
clinical PSG and apnoea patients are its home ground, so that was not credible. It was a bug: the
DOD-O signals are distributed already trimmed to the scorers' window, so epoch 0 of the signal is
scorer epoch `lo`, and the code shifted the labels by `lo` on top of that — up to 75 minutes of
offset. DOD-H records all start at `lo = 0`, which is why the same code was correct there and why
the existing DOD-H result was never affected.

The check that caught it: every record carries the published consensus hypnogram inside its own
file, so the reference rebuilt from the scorer files can be compared against it. Agreement was 0.23
to 0.38 before the fix and 0.91 to 0.99 after, matching DOD-H. The check is now an assertion in the
script. Everything below is from the corrected run.

## What the pre-registered predictions did

Mean per-person kappa, two-sample person-level bootstrap, 10,000 resamples:

| Model | DOD-H (healthy) | DOD-O (patients) | Healthy minus patients |
| --- | --- | --- | --- |
| v2 | 0.222 | 0.200 | +0.022 [-0.053, 0.102], p 0.57 |
| v2 + q75 gain | 0.423 | 0.354 | +0.069 [-0.008, 0.145], p 0.08 |
| frozen CNN | 0.266 | 0.134 | **+0.132 [0.083, 0.181], p < 0.001** |
| YASA | 0.712 | 0.603 | **+0.109 [0.052, 0.166], p < 0.001** |

> Corrected 13 December 2026. Two DOD-H recordings were scored against labels half an hour out of
> step with the signal; this table is from the corrected run. The numbers first published here were
> v2 +0.017, gain +0.034, CNN +0.117 and YASA +0.051 with p 0.31. The verdicts below changed with
> them, A3 most of all. See `docs/CORRECTION_2026-12-12.md`.

- **A1, both headband models drop: half supported.** The CNN drops; v2 does not move.
- **A2, the drop is at least 0.10: half supported.** The CNN at 0.132, v2 nowhere near.
- **A3, YASA drops least: not supported, and now clearly so.** YASA loses 0.109 with an interval
  that excludes zero, about as much as the CNN and far more than v2. Before the correction YASA's
  effect looked indistinguishable from zero, which would have been read as the PSG-trained model
  being robust to the population. It is not.
- **A4, the guard fires more on patients: supported.** The amplitude check fires on 43 of 55 DOD-O
  recordings and 13 of 25 DOD-H recordings.

So the population effect is real but small, and it is specific to one model family. Swapping healthy
volunteers for apnoea patients, with everything else held fixed, costs the CNN 0.132 of a
kappa and costs v2 nothing measurable.

## The thing I did not predict: the derivation

Re-scoring DOD-H on the common channels gave a number for a comparison that was not the point of the
exercise but is the cleanest one available: the same 25 recordings, the same labels, the same
window, two different pairs of electrodes off the same head on the same night. This is exploratory,
not pre-registered.

| Model | Common frontal pair minus the published FP pair |
| --- | --- |
| v2 | **+0.111 [0.051, 0.179], p < 0.001** |
| v2 + q75 gain | **+0.106 [0.052, 0.161], p < 0.001** |
| frozen CNN | -0.031 [-0.084, 0.022], p 0.26 |
| YASA | +0.057 [0.018, 0.102], p 0.002 |

> This table and the next were brought up to the corrected run on 23 December 2026; they had been
> left at their pre-correction values (v2 +0.106, CNN -0.046, YASA -0.001).

For v2, which pair of frontal electrodes you read off the same head matters more than changing the
recorder (-0.010 on BOAS's own PSG) and more than changing the population (+0.022 here). The CNN is
the other way round: the derivation does not move it, the population does.

## The decomposition so far

Everything below is a change in mean per-person kappa, measured with the other factors held fixed:

| What changes | v2 | frozen CNN | Measured on |
| --- | --- | --- | --- |
| The recorder (headband to PSG amplifier) | -0.010 | +0.012 | BOAS, same nights and labels |
| The derivation (two frontal pairs) | +0.111 | -0.031 | DOD-H, same nights and labels |
| The electrode position (frontal to central) | +0.012 / -0.016 | +0.080 / +0.014 | DOD-H / DOD-O |
| The population (healthy to apnoea patients) | +0.022 | +0.132 | DOD-H against DOD-O |
| Everything at once (headband to DOD-H as published) | +0.550 | +0.431 | the preprint |

The gap between the last row and the rest is the finding. The headband models lose about half a
kappa when they meet a new dataset, and the four factors this project has been able to isolate
account for 18% of that for the feature model but 75% for the CNN (see
`research_outputs/additivity/`), with different factors carrying the two families. What is
left is the scoring rules, the recording setup and the interactions between all of them — and arm B
has already ruled out the reference itself, since the models are wrong on 34 to 46% of the epochs
where all five technologists agree.

That is a more uncomfortable conclusion than "device shift" and a more honest one. Nothing simple
explains it.

## For the write-up

- The two model families are broken by different things, which the paper already says about wake and
  amplitude and can now say about the derivation and the population.
- v2's published DOD-H number (kappa 0.111) is partly an artefact of the derivation chosen to mirror
  the headband: the same model on the same nights reaches 0.217 on another frontal pair. The choice
  was pre-registered and correct, but the number should be reported as specific to it.
- The apnoea cohort is not the hard part. That is worth saying plainly, because the natural guess is
  that patients break these models, and they mostly do not.
