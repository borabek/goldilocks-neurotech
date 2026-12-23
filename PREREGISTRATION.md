# Pre-registration: cross-device evaluation on DOD-H and HMC

Tag: `prereg-v1` · Written 26 November 2026 · Author: Bora Bayrakci

This file fixes, before any data is seen, how the frozen Goldilocks models will be tested on two
datasets nobody on the project has opened: DOD-H and a 25-recording subset of HMC. Neither dataset
had been downloaded when this file was tagged. The hashes of every frozen model and evaluation file
are in `preregistration_hashes.json`.

Anything done after the tag that isn't described here gets labelled post hoc, in the results file
and in the paper.

## 1. What we already know (exploratory, Sleep-EDF)

The 20 Sleep-EDF people were looked at during the v2 evaluation, so everything in this section is
exploratory. It's here because it decides what the confirmatory test should ask. Numbers come from
`research_outputs/day1/` and `results/ablation_shift/ablation_shift_metrics.json`.

**The recordings are very different.** BOAS test nights run a median 7.7 hours with 14% wake.
Sleep-EDF recordings run a median 23.0 hours with 70% wake.

**The CNN family doesn't recognise Sleep-EDF wake at all.** Wake recall is 0.87 for the plain CNN on
BOAS and 0.20 on Sleep-EDF wake that falls inside the night, 0.12 outside it. So it isn't only
daytime wake. The plain CNN labels 67% of wake, 77% of REM and 85% of N3 as N2. Collapsing onto one
class like that usually means the input looks unlike anything seen in training.

**The CNN should be almost blind to amplitude.** Every convolution is followed by instance
normalisation over time, which removes any per-epoch scale or offset. The per-recording robust
scaling therefore can't change much apart from what the clip at ±20 cuts off. That makes a
normalisation explanation unlikely before we even run A1.

**The v2 feature model is very sensitive to amplitude.** v2's log-power features shift with gain, so
we can rescale them exactly without touching raw data. Multiplying the Sleep-EDF signal by 2 takes v2
from kappa 0.579 and a 235.9-minute sleep-time error to kappa 0.674 and 110.4 minutes, about where
YASA sits (0.669 and 110.3). The same factor on BOAS makes things worse (kappa 0.661 to 0.281), as
it should.

**A label-free gain correction recovers most of that.** One gain per dataset, matching the median
across recordings of the q-th percentile of epoch log standard deviation to the BOAS fitting nights:

| Rule | Gain on Sleep-EDF | Sleep-EDF kappa / sleep-time error | BOAS test kappa | BOAS probability-validation kappa |
| --- | --- | --- | --- | --- |
| None (shipped) | 1.00 | 0.579 / 235.9 min | 0.661 | 0.567 |
| Dataset q50 | 1.02 | 0.587 / 226.7 min | 0.654 | 0.564 |
| Dataset q75 | 1.20 | 0.636 / 174.4 min | 0.664 | 0.561 |
| Dataset q90 | 1.70 | 0.681 / 110.7 min | 0.648 | 0.511 |

We also tried one gain per recording (q50, q75, q90). It helped Sleep-EDF a bit more but cost more on
BOAS, especially on the probability-validation people (down to 0.443). All six rules are in the results file. We
tried these rules on data we'd already seen, so the q75 and q90 numbers above are the reason for
the test below. They are not evidence on their own.

## 2. Hypotheses

**H1, amplitude.** Much of v2's drop on a new device is a gain mismatch, and a dataset-level gain
calibration fixed in advance recovers part of it.

- Primary rule: dataset-level q75, chosen because it costs no more than 0.01 kappa on either BOAS
  subset. Secondary rule: dataset-level q90, which does better on Sleep-EDF but costs 0.056 on the
  probability-validation people.
- Supported on a dataset if v2 + q75 beats uncalibrated v2 by at least 0.03 in person-averaged
  macro-F1, with the 95% paired bootstrap interval of the difference above 0.
- Not supported if the difference interval includes 0. Contradicted if it's entirely below 0.

**H2, CNN wake.** The CNN family's collapse is a failure to recognise wake on PSG frontal
derivations, not something specific to Sleep-EDF's long recordings.

- DOD-H and HMC are night recordings, so they have far less wake to get wrong. That makes wake recall
  the deciding number, not macro-F1.
- Supported if the plain CNN's mean wake recall on a dataset is below 0.50 while v2's is at least 0.60.
- Contradicted if the plain CNN's wake recall is at least 0.70. That would mean the Sleep-EDF
  collapse came from something about Sleep-EDF itself (recording length, daytime behaviour or a
  preprocessing difference), and A6 becomes the first thing to chase.
- Anything in between is reported as mixed, with no winner.

**Secondary, the family gap.** Gap = v2 macro-F1 minus plain CNN macro-F1, person-averaged, with a
95% bootstrap interval. Below 0.05 with an interval that includes 0: the gap closes. Above 0.15 with
an interval that excludes 0.05: the gap persists. Otherwise mixed.

**Recorded before A1 runs.** The architecture argument above predicts that none of the A1
normalisation variants moves the plain CNN's Sleep-EDF macro-F1 by more than 0.03. If one does, the
instance-normalisation argument is wrong and the paper says so.

## 3. Data

**DOD-H** (Guillot et al., IEEE TNSRE 2020). 25 healthy adults, one night each, scored by 5 sleep
technologists.

- Reference: the consensus hypnogram as defined in the DOD paper. Each scorer is also kept, for a
  human ceiling.
- Channels: FP1-F3 and FP2-F4, used as the two channels for the channel-shared models. That mirrors
  the two BOAS headband channels. v2 and the CNN average their channel probabilities, as they do
  on BOAS.
- Windows: the whole recording is primary. The reference night window ±30 min is secondary,
  defined exactly as `yasa_evaluate.windows`.

**HMC** (Alvarez-Estevez and Rijsman, PhysioNet 2022, CC BY 4.0). The 25 recordings listed in
`data/external_hmc/selection.json`, drawn with seed 20261126 from the public file listing only.

- Reference: the technologists' AASM 2.4 scoring in `SNxxx_sleepscoring.edf`.
- Channel: F4-M1, single channel.
- Windows: the whole recording is primary. Lights-off to lights-on from the scoring file is secondary.

**Processing, both datasets.** Read the native rate from the EDF header. Resample with
`scipy.signal.resample_poly` to 256 Hz for v2 features and to 64 Hz for the CNN. Use 30-second epochs
on the scoring grid. Use the same quality rule as v2 (non-finite or flat epochs are invalid).
Movement and unscored epochs are excluded. Map stage 3 and 4 to N3 where needed. Units are
microvolts.

**Opening order.** Download, hash, extract features with labels set aside, run every model, then
open the labels and score once.

## 4. Models

All frozen, hashes in `preregistration_hashes.json`. Nothing gets refitted or reselected on DOD-H or HMC.

1. v2 feature model, as shipped.
2. v2 + dataset-level q75 gain (primary for H1).
3. v2 + dataset-level q90 gain (secondary for H1).
4. YASA 0.7.0 off the shelf, on the same channel.
5. Plain CNN (`results/cnn/`), the model used for H2.
6. The other six CNN variants and the ensemble of seven, reported in full but not tested.

A CNN retrained with recording-independent normalisation is not part of this file. If it's built,
it goes into a `prereg-v2` addendum that's committed before it's evaluated.

## 5. Metrics and statistics

- Primary: person-averaged macro-F1. Also reported: pooled kappa, wake F1, wake recall,
  per-stage F1, absolute and signed sleep-time error.
- Uncertainty: paired person-level bootstrap, 10,000 resamples, as in `confidence_intervals.py`.
- Multiplicity: Holm correction across the four confirmatory tests (H1 and H2 on each dataset).
- Every table states the number of people and whether a result is confirmatory or exploratory.

## 6. The two headlines, written before the results

Only one of these gets used, and the data decide which. A mix chosen after seeing the numbers isn't
allowed.

**If H1 and H2 are both supported:** "A frozen feature model's cross-device loss was mostly a gain
mismatch that one label-free number per device fixes. The convolutional models that scored best on
the training device failed in a different way: they stopped recognising wake on PSG electrodes."

**If they aren't:** "Selecting by in-domain score picked the models that failed worst on new devices.
Neither amplitude calibration nor shorter recordings explained the drop, so in-domain ranking was not
a safe guide to cross-device performance here."

Partial outcomes are reported hypothesis by hypothesis, with the wording of the closer headline
changed to match.

## 7. The 236-minute error (exploratory, separate from the above)

A sleep-window detector is developed on the Sleep-EDF SC subjects numbered 20 and above, which have
the same long daytime recordings. It's tested once on the usual 20 people (subjects 00 to 19).
Those 20 were already looked at, so this stays exploratory however well it does.

## 8. Deviations

Any change to this plan after the tag gets logged here with its date and reason, and the affected
results are labelled post hoc.

- 26 November 2026, before any DOD-H file was opened: Dreem's S3 bucket for DOD-H no longer
  exists. DOD-H is now on Zenodo (record 15900394, DOI 10.5281/zenodo.15900394, v1 of July 2025)
  as one 21.9 GB zip, too big for the laptop's free space. `scripts/fetch_dodh_compact.py` reads
  the zip one record at a time, hashes each .h5, and keeps only the hypnogram and the FP1-F3 and
  FP2-F4 signals named in section 3. This changes where the data comes from and what is stored,
  not what is analysed. The scorer files for the consensus come from the
  `dreem-learning-evaluation` repository, as in the DOD paper.
- 26 November 2026, amendment v1.1, written before any DOD-H or HMC signal or label was opened
  (the DOD-H records sit on the laptop as compact files; none has been read):
  a bootstrap on the already-inspected Sleep-EDF people (`analysis/gain_uncertainty.py`) showed
  that the q75 gain clearly improves kappa (+0.057, 95% interval 0.019 to 0.100) and the
  sleep-time error (-61.5 min, -98.3 to -32.7), but not macro-F1 (+0.027, -0.007 to 0.058).
  Macro-F1 alone was a poor choice for a hypothesis about amplitude, which mostly shifts the
  wake/sleep boundary and so the totals. H1 is therefore assessed two ways, and both are
  reported:
  - **H1 as originally written** (macro-F1, at least 0.03, interval above 0), unchanged.
  - **H1b, added:** v2 + q75 lowers the absolute sleep-time error against uncalibrated v2, with
    the paired 95% interval entirely below 0, and raises kappa with the interval above 0.
  Holm correction now runs over six tests (H1, H1b and H2 on each dataset). The rules, gains,
  models and every other threshold are unchanged.
- 27 November 2026, before scoring (no model output compared with any label yet):
  - The DOD-H reference is built exactly as the DOD evaluation repository builds it: each scorer
    hypnogram is trimmed to the span all five scored, and for three records to the lights-off /
    lights-on epochs that repository lists (under older record IDs; the three records are the ones
    whose distributed signals are shorter by exactly those amounts). Ranking and consensus are then
    computed on the trimmed hypnograms.
  - Observed from the signals alone: DOD-H carries about half the 16-30 Hz power share of BOAS
    (median 0.0075 against 0.0151 over whole recordings; HMC 0.0152, Sleep-EDF 0.0199). Day 1
    found that the CNN leans on 16-30 Hz power to call wake, so a low wake recall on DOD-H would
    partly reflect this and is not, on its own, evidence about device morphology. H2 is scored as
    written; this note goes next to its result.
- 27 November 2026, after the prereg-v2 result: replicate seeds were added despite the prereg-v2
  sentence ruling them out. See addendum prereg-v2.1; the prereg-v2 verdicts are unchanged by it.
- 28 November 2026, found while writing the model cards: the prereg-v2 addendum says the two new
  CNNs use the same 10 passes as `results/cnn/`. They don't match it: the frozen plain CNN was trained
  for 25 passes (pass 21 selected), while `cnn_lowpass16`, `cnn_hfdrop` and every replicate-seed model
  were trained for 10. Every comparison against the frozen CNN therefore mixes the recipe change with
  a shorter training run, and the seed 20261108 entry of the prereg-v2.1 seed check compares a
  25-pass plain CNN with 10-pass variants. Correction, written before its result is known: train a
  10-pass plain CNN at seed 20261108 (`results/cnn_seed20261108/`), use it as the matched baseline for
  that seed, and re-apply the prereg-v2.1 robustness rule unchanged. The frozen 25-pass CNN stays the
  model of the pre-registered external test; its verdicts are unaffected. The original seed-check file
  is kept as it was.

## Addendum prereg-v2: two CNNs that can't lean on 16-30 Hz

Written 27 November 2026, before either model was trained. DOD-H and HMC were already scored for
the frozen models (section 8), so for these two models the test is pre-specified but not blind:
every number below is labelled accordingly. The original plan here, a CNN retrained with
recording-independent normalisation, is dropped: A1 showed normalisation has no effect on this
architecture.

**Why.** Day 1 found that the CNN's wake decision leans on broadband 16-30 Hz power, which
headband wake carries and PSG wake mostly doesn't. If that is a real mechanism, a CNN denied that
band should recognise wake on other devices better, at a small cost on the headband.

**The two models.** Same architecture, data, split, seed (20261108), 10 passes, selection and
calibration people and smoother as `results/cnn/`. Only the input changes:

- **A, `cnn_lowpass16`:** every epoch is low-passed at 16 Hz (FFT bins above 16 Hz set to zero)
  before the shipped robust scaling, in training and at every evaluation.
- **B, `cnn_hfdrop`:** during training only, each epoch has its 16-30 Hz bins zeroed with
  probability 0.5. Evaluation inputs are untouched.

No other variant, setting or seed will be tried.

**Predictions, against the original plain CNN:**

1. BOAS test (20 people): kappa drops by no more than 0.03.
2. Wake recall rises on Sleep-EDF, DOD-H and HMC. Supported on a dataset if the person-level
   paired 95% bootstrap interval of the change is entirely above 0.
3. Secondary: kappa on Sleep-EDF, DOD-H and HMC, reported with intervals, no threshold.

If the predictions fail, the 16-30 Hz explanation is reported as not supported by this test.

## Addendum prereg-v2.1: checks added after the prereg-v2 result

Written 27 November 2026, after the prereg-v2 result was known and before any of the checks
below was run. The prereg-v2 addendum says no other seed would be tried. The replicate seeds
below go against that sentence, so they are recorded here as a deviation: they were added because
a single-seed result invites the question of luck, and they are reported as a post-result
robustness check. They cannot change the prereg-v2 verdicts above, which stand as written. They
can only strengthen or weaken how those verdicts are read.

**1. Replicate seeds.** `cnn`, `cnn_lowpass16` and `cnn_hfdrop` are each retrained with seeds
20261109 and 20261110, with everything else as in prereg-v2. For each seed, the wake recall change
is computed against the plain CNN of the same seed and against the frozen plain CNN, with the
prereg-v2 evaluation code unchanged. The `cnn_hfdrop` effect is called robust only if the
matched-seed mean change is above 0 for all three seeds on all three external datasets. If any
one is at or below 0, the write-up says the effect depends on the seed.

**2. Multiple testing.** The six prereg-v2 wake tests (two models, three datasets) get two-sided
bootstrap p-values (twice the smaller tail of the 10,000 resampled mean changes) and a Holm
correction across the six. The prereg-v2 verdicts were based on uncorrected intervals; the
corrected result is reported next to them.

**3. Band occlusion on the frozen plain CNN.** At test time only, one band at a time is removed
from the input (FFT bins zeroed): 0.5-4, 4-8, 8-12, 12-16, 16-20, 20-25, 25-30 Hz. For each band
and dataset (BOAS test, Sleep-EDF evaluation, DOD-H, HMC) the change in wake recall and in mean
wake probability on reference-wake epochs is reported, per person and averaged. Prediction: the
summed drop in wake probability from the three 16-30 Hz bands is larger on BOAS than on each of
the three external datasets. Descriptive otherwise.

**4. A length rule for the sleep-window detector.** The frozen detector (W = 61, G = 60) is applied
only to recordings longer than T hours. T is fixed from recording lengths outside the test sets:
the midpoint between the longest BOAS fitting night and the shortest Sleep-EDF development
recording. It is then applied once to every test set. DOD-H and HMC have been seen, so this is
not a blind test of the rule on them.

**5. Error analysis and calibration.** Row-normalised confusion matrices for v2, YASA, the plain
CNN and `cnn_hfdrop` on each dataset, and per-stage F1 for v2 on HMC against DOD-H, to locate
where H1 failed on HMC. For the CNN models, whose probabilities are saved or can be recomputed,
expected calibration error (ECE, 10 equal-width bins on the top probability) on each dataset.
Descriptive, no thresholds.

## Addendum, 28 November 2026: two more seeds and a wider ranking test

Written and pushed before either analysis below was run. Both are exploratory.

**More seeds.** The plain CNN is trained with seeds 20261111 and 20261112, 10 passes, everything else as
in the matched-length check. With the three 10-pass seeds already trained this gives five. Reported:
each seed's BOAS kappa and its wake recall on Sleep-EDF, DOD-H and HMC, and the range across the five.
The paper's statement that the seed alone moves external wake recall stands if the five-seed range of
Sleep-EDF wake recall is at least 0.10 while the BOAS kappa range stays below 0.02; otherwise the
statement is weakened in the text to match.

**Wider ranking test.** Kendall's tau between BOAS kappa and external kappa, computed over every
headband-trained model with predictions on all four datasets: v2, the seven CNN variants, the 10-pass
plain CNNs at all seeds, and the lowpass and dropout CNNs at their three seeds. A 95% interval comes
from resampling people within each dataset (10,000 resamples, seed 20261126) and recomputing every
model's mean kappa and the tau. Also reported: the paired difference in kappa between YASA and the
best headband model on each external dataset, with its person-level interval.

## Addendum, 30 November 2026: the same nights on the PSG amplifier

Written and pushed before any PSG signal was read. Confirmatory for the predictions below, with one
honesty note: the PSG **labels** are not new, because the expert scoring in
`sub-*_task-Sleep_acq-psg_events.tsv` is already the reference for every BOAS number in this project.
What has never been opened is the PSG **signal**. So this is a blind test of the models, not of the
labels, and it is labelled that way in the write-up.

**Why.** Every external dataset in this project changes the recorder, the people, the lab, the scorers
and the scoring rules at once, so the paper cannot say how much of the drop is the device. BOAS
recorded a headband and a full PSG on the same nights, and both are published (OpenNeuro ds005555,
`acq-psg`, pinned to commit `face0956`). Running the frozen models on the PSG channels of the same 20
test people holds the people, the nights, the epoch grid and the expert labels fixed, and changes only
the amplifier, the electrodes and their placement.

**Data.** The 20 BOAS test people already reported. PSG EDF of the same night, 256 Hz, referenced to
M1 (left mastoid). Epoch grid, labels and quality rule exactly as in `pipeline.py`: onsets and
one-based sample bounds from the PSG events file, `stage_hum` as the reference, an epoch good when
every sample is finite and no channel is flat.

**Three inputs, same code path for each:**

- **headband**: HB_1, HB_2, the already-reported result, reused unchanged as the baseline.
- **psg_frontal**: PSG_F3, PSG_F4 (both against M1), the closest PSG equivalent to the headband's
  forehead position.
- **psg_central**: PSG_C3, PSG_C4, the standard AASM placement, which also changes where on the head
  the signal comes from.

**Models.** Frozen v2 (`results/v2/frozen_model.joblib`), the frozen plain CNN, and YASA 0.7.0. No
model is retrained, refitted or recalibrated, and no gain calibration is applied in the primary test.
YASA takes one channel: PSG_F4 for psg_frontal, PSG_C4 for psg_central, HB_2 for headband.

**Primary test.** For v2 and for the CNN, the per-person Cohen's kappa on psg_frontal minus the same
person's kappa on headband, over scored epochs. Reported as the mean paired difference with a 95%
interval and a two-sided p-value from 10,000 person-level bootstrap resamples (seed 20261130), with a
Holm correction across the two models.

**Predictions, fixed now:**

1. **Both headband models drop.** Supported for a model if the paired interval lies entirely below 0.
2. **The drop is large, not marginal.** The device alone accounts for at least half of what was seen
   on DOD-H if the mean drop is at least 0.275 for v2 (half of 0.661 - 0.111) and at least 0.216 for
   the CNN (half of 0.728 - 0.297). Stated per model.
3. **YASA does not drop.** YASA was trained on PSG, so moving to a PSG amplifier should not hurt it.
   Supported if the lower end of its paired interval is above -0.05.
4. **The shift guard notices.** `src/shift_check.py`, with the envelope already stored in
   `results/shift_guard/envelope.json`, is run on the psg_frontal features. Supported if the amplitude
   check fires on at least 15 of the 20 recordings, as it did on 24 of 25 DOD-H recordings.

**Secondary, reported with intervals and no threshold:** macro-F1, wake recall and total sleep time
error for all three inputs; psg_central against psg_frontal, which isolates the placement change; and
whether v2 with its q75 gain calibration recovers any of the drop.

**What each outcome would mean.** If prediction 1 and 2 hold, the device change alone explains most of
the external failure, and the paper's practical rule is strengthened. If the drop is small, then the
people, the scorers and the scoring rules carry most of the DOD-H and HMC gap, the paper's emphasis on
the device is too strong, and the Discussion is rewritten to say so.

**Deviation that would be logged:** if any test person's PSG file is missing, unreadable, or fails the
epoch-grid assertions in `pipeline.py`, that person is dropped, the number is reported, and the
baseline is recomputed on the remaining people.

## Addendum, 10 December 2026: taking the external gap apart

The PSG channel test showed the recorder is not what breaks these models, which leaves the
population, the scorers, the scoring rules, the derivation and the recording length. This addendum
pre-registers the two of those that public data can isolate. Written and pushed before DOD-O was
opened and before any of the scorer analyses below were run.

**One disclosure.** The five DOD-H scorer files have been opened once already, to compute the figure
the paper reports: each scorer against the consensus of the other four, 0.690 to 0.789. Nothing else
has been computed from them. Arm B below is therefore blind in its analyses but not in its data, and
is labelled that way in any write-up.

### Arm A: the population, through DOD-O

DOD-O is DOD-H's sibling dataset: 55 patients with obstructive sleep apnoea, recorded by the same
group, on the same device, scored by five technologists under the same protocol. DOD-H is 25 healthy
volunteers. Comparing the two holds the recorder, the laboratory and the scoring rules fixed and
changes who is being recorded. It is an unpaired comparison between two groups of people, so the
intervals come from a two-sample person-level bootstrap (10,000 resamples, seed 20261210), not the
paired one used for the PSG test.

Frozen models only: v2, the frozen plain CNN and YASA 0.7.0, through the existing
`src/external_eval.py` path, with no retraining and no refitting.

**Predictions, fixed now:**

- **A1.** Both headband models score lower on DOD-O than on DOD-H. Supported for a model if the 95%
  interval on the difference in mean per-person kappa excludes zero.
- **A2.** The population effect is substantial, meaning a drop of at least 0.10 in mean kappa for at
  least one headband model. This threshold is set so that the answer can be "real but small", which
  is what the recorder turned out to be.
- **A3.** YASA, trained on clinical PSG that includes patients, drops less than both headband models.
- **A4.** The shift guard fires on more DOD-O recordings than DOD-H recordings.

Secondary, no threshold: macro-F1, wake recall, REM recall and sleep-time error; what the q75 gain
correction does on DOD-O; whether apnoea severity, where the dataset reports it, tracks the error.

**Known confound, stated in advance:** apnoea fragments sleep and produces frequent arousals, so this
compares healthy volunteers with apnoea patients rather than isolating age, sex or any other
population variable. It will be reported that way.

### Arm B: the scorers, epoch by epoch and stage by stage

Five scorers per recording means the reference itself has a measurable error bar. The question is
not how large it is on average, which is already reported, but whether the models fail where the
humans also fail.

For every epoch, agreement is the number of the five scorers who match the consensus label.

- **B1.** Model errors concentrate in epochs where the scorers disagree. Supported for a model if its
  error rate in epochs with three or fewer agreeing scorers is at least twice its error rate in
  epochs where all five agree.
- **B2.** Label noise does not explain the external gap. Supported if, in the epochs where all five
  scorers agree, v2 and the frozen CNN still misclassify at least 10% on DOD-H.
- **B3.** Per stage, the stages with the lowest human agreement are the stages with the largest model
  shortfall. Supported if the rank order of the five stages by human agreement matches their rank
  order by model recall, for both headband models (Spearman rho above 0.5).
- **B4.** Scoring against one human is harder than scoring against their consensus. Supported if the
  mean kappa of each model against individual scorers is lower than its kappa against the consensus.

Holm correction across B1 to B4 within each model family. Person-level bootstrap as above.

**What each outcome would mean.** If B1 holds and B2 fails, much of what this project has been
calling model failure is disagreement between humans, and the paper's numbers are pessimistic in a
way that should be stated. If B1 and B2 both hold, the models fail both where humans disagree and
where they do not, and the gap is real. If B3 holds, REM and N1 are where both humans and models
struggle, which bears directly on any later work on REM parasomnias.

**Deviation rules.** If DOD-O cannot be obtained, Arm A is reported as not run, with the reason, and
Arm B proceeds alone. If a recording is missing scorer files or fails the epoch-grid checks, it is
dropped, the count is reported, and the rest proceeds.

### Amendment to Arm B, 10 December 2026, before any of it was run

The per-scorer hypnograms for **both** DOD-H and DOD-O turn out to be published together, in the
`scorers/` folder of Dreem's `dreem-learning-evaluation` repository: five scorers for each of
DOD-H's 25 records and DOD-O's 55, under the same record identifiers this project already uses. The
labels therefore do not depend on getting the signals from Zenodo, and one more question can be
asked now, before Arm A runs at all. Nothing below has been computed yet; only the file counts above
have been looked at.

- **B5.** Human scorers agree less on patients than on healthy sleepers. Measured as the mean
  pairwise Cohen's kappa between the five scorers for each recording, and as the share of epochs
  where all five agree. Supported if the two-sample person-level bootstrap interval on the
  DOD-H minus DOD-O difference excludes zero, in the direction of less agreement on DOD-O.
- **B6.** The stages drive it. Per stage, in each cohort, the share of epochs where all five agree.
  Reported with no threshold.

**Why this is registered before Arm A rather than after.** If humans agree less on apnoea patients,
then part of any model drop from DOD-H to DOD-O is a property of the reference, not of the model,
and Arm A's result has to be read against B5 rather than on its own. Registering it first means the
reading cannot be chosen after seeing which way Arm A came out.

### Deviation and channel decision for Arm A, 10 December 2026, before any DOD-O signal was scored

Arm A was registered on the assumption that DOD-H and DOD-O differ only in who was recorded. Opening
the channel inventory of one record from each zip shows that is not true: the two datasets do not
share a montage.

- DOD-H: C3_M2, F3_F4, F3_M2, F3_O1, F4_M1, F4_O2, FP1_F3, FP1_M2, FP1_O1, FP2_F4, FP2_M1, FP2_O2.
- DOD-O: C3_M2, C4_M1, F3_F4, F3_M2, F3_O1, F4_O2, O1_M2, O2_M1.

DOD-O has no Fp derivations at all, so the FP1-F3 and FP2-F4 pair this project used for DOD-H, chosen
to mirror the BOAS headband, cannot be used on DOD-O. Comparing the published DOD-H result with a
DOD-O result would therefore confound the population with the derivation, which is exactly the
mistake this arm exists to avoid. Only the channel inventories have been read; no signal has been
scored.

**The fix, fixed now.** The five derivations common to both datasets are C3_M2, F3_F4, F3_M2, F3_O1
and F4_O2. All five are saved for both datasets, and the comparison is run twice:

- **Primary, derivation held fixed:** both cohorts scored on F3_F4 and F3_M2, the two frontal
  derivations present in both, which also means re-scoring DOD-H on channels it has not been scored
  on before. Predictions A1 to A4 are judged on this comparison. Because DOD-H is re-scored, its
  numbers here will not equal the published ones, and both are reported.
- **Secondary, as published:** DOD-O on F3_F4 and F3_M2 against the existing DOD-H result on
  FP1-F3 and FP2-F4. This is the comparison a reader would make from the two papers, and it is
  reported with the derivation confound named.
- **Placement, free of extra cost:** C3_M2 is common to both and central, so the frontal-to-central
  step measured on BOAS's PSG can be repeated here, in both cohorts.

**Noted for the write-up, not a hypothesis.** That two sibling datasets from the same group, released
together, do not share a montage is itself an illustration of the paper's argument: a new dataset
changes several things at once, and someone comparing the two published numbers without opening the
files would not know it.

## Arm C — REM sleep behaviour disorder on the CAP Sleep Database, 11 December 2026

Registered before any CAP file has been downloaded. At the time of writing the dataset is not
reachable from the machine this analysis runs on, so nothing about it has been opened: the record
names, counts and channel inventories below are taken from the database's published description and
are confirmed against the dataset itself at download time, with any difference logged here as a
deviation before scoring.

RBD is among the strongest early markers of Parkinson's disease, and the CAP Sleep Database
(PhysioNet, open access) holds polysomnograms of RBD patients and of healthy sleepers, scored to
Rechtschaffen and Kales rules, with frontal bipolar derivations in many records. That makes it the
nearest open approximation to the question "does this measurement survive in a population defined by
a disorder of REM sleep".

The reason to expect it will not is already measured in this project: **REM is the stage these
models lose first.** v2's REM recall falls from 0.694 on BOAS to 0.137 on DOD-H. A model that cannot
hold REM on an unseen dataset cannot say anything about an REM parasomnia. This arm is therefore
registered as a test of the measurement with an expected negative result, and the gate below is
written so that a negative result ends the arm rather than being worked around.

### What changes, and what that costs

Against BOAS this dataset changes the recorder, the population, the scorers, the scoring rules, the
derivation, the era and the country at once. Nothing here isolates a factor the way Arms A and B
did, and no number from this arm is a decomposition term. Two comparisons are meaningful:

- **Within CAP, RBD against the healthy sleepers**, which holds the centre, the montage family, the
  scoring rules and the era roughly fixed and varies the population. This is the arm's real question.
- **CAP as a whole against DOD-H and BOAS**, which is a fourth external dataset for the existing
  claim that in-domain ranking does not predict external performance, and nothing more.

### Stage mapping, fixed now

R&K to AASM: W to W, S1 to N1, S2 to N2, **S3 and S4 both to N3**, R to REM, MT and any unscored or
unparsed epoch to unscored and excluded. The mapping is implemented in `src/rk_mapping.py` and
tested in `tests/test_rk_mapping.py` before any record is read. Collapsing S3 and S4 is the standard
correspondence and is not a judgement call, but it is a rule change and it is named as one: AASM N3
is not defined by the same amplitude criterion, and part of any N3 result belongs to that.

### The gate

**No statement about RBD, Parkinson's disease or any clinical use is made from this arm unless the
measurement first holds in the healthy CAP sleepers.** Holding is defined before the data as: mean
per-person REM recall at or above 0.60 and mean per-person kappa at or above 0.50, for at least one
of the frozen headband models, in the control group. If no model clears that, the arm's result is
"the measurement does not transfer to these recordings", the RBD-against-control comparison is still
computed and reported for completeness, and it is reported as uninterpretable for the condition.

### Predictions

- **C1.** Both frozen headband models score worse on CAP than on DOD-H. Measured as mean per-person
  kappa on the CAP controls against the DOD-H frontal result from Arm A. Supported if the two-sample
  person-level bootstrap interval on the difference excludes zero in that direction.
- **C2.** REM is where it fails. Mean per-person REM recall below 0.40 on CAP for both v2 and the
  CNN, in both groups. Supported if the person-level bootstrap interval lies wholly below 0.40.
- **C3.** Staging is worse in the RBD group than in the controls. Measured as the difference in mean
  per-person kappa, RBD minus control, with a two-sample person-level bootstrap. Supported if the
  interval excludes zero in that direction. **Read only through the gate above and the age note
  below.**
- **C4.** The label-free shift guard fires on CAP more often than on DOD-H. Reported as the share of
  records flagged by each rule, per group. Supported if the amplitude rule fires on more than half
  the CAP records.
- **C5.** YASA, which was not trained on any of this, loses less than the headband models do, as it
  did on DOD-H and DOD-O. Supported if YASA's drop from DOD-H to the CAP controls is smaller than
  both headband models' drops, on the same records.
- **C6.** Descriptive, no threshold: the confusion matrix per group, and the share of REM epochs
  called N2 or wake, which is where an RBD-relevant error would show.

### Age, and why C3 may be unreadable

The CAP healthy sleepers are not recruited as age-matched controls for the RBD patients, and RBD
presents late in life. If the two groups differ in mean age by more than ten years, C3 confounds the
disorder with age, and it is reported as an age-and-disorder difference with the gap stated, never
as an RBD effect. Age and sex per group are read from the dataset's own record files and reported
whatever they show. If the dataset does not carry them, that is reported too and C3 is descriptive
only.

### Other limits, named before the result

The recordings are old, from one Italian centre, and the control group is small. Montages vary
between records, so the derivation used for each record is logged and the arm is reported on the
subset that carries a frontal bipolar derivation, with the excluded records counted. Single scorer
per record, so no human ceiling is available here and the Arm B reading does not transfer.

### Arm C inventory, 20 December 2026, logged before any CAP signal was scored

The dataset was downloaded and compacted today. What it holds differs from the plan above in three
ways, all recorded here before a single epoch was scored:

- **31 of the 38 records carry a frontal bipolar derivation; 7 do not and are excluded**, as the
  limits above provide for. The exclusions are not spread evenly: all 7 are healthy sleepers
  (`n6`, `n7`, `n9`, `n12`, `n13`, `n14`, `n15`), which record referential montages (C3-A2, F3-A2
  and the like) rather than bipolar pairs. The arm therefore runs on **22 RBD records and 9
  controls**, and the gate — which is read on the controls — rests on 9 people, not 16. This
  weakens the gate rather than the comparison, and no threshold is changed to accommodate it.
- **`rbd10` and `rbd11` are the same recording.** Their signals are byte-identical over all
  6,435,000 samples; only the annotation files differ, agreeing on 0.983 of 858 epochs. They are
  published under two names in the database's own RECORDS file. Counting them as two people would
  inflate the RBD group and narrow every bootstrap interval that uses it. **`rbd11` is dropped**
  and the arm runs on 21 RBD records. The choice between the two is arbitrary and was made by name
  order, before any scoring; `rbd10` is the copy kept.
- **No record carries an age or a sex.** The annotation headers hold neither, so the age note above
  applies in its stated form: C3 cannot be read as an RBD effect, and is reported as descriptive
  only, with the absence of demographics stated rather than worked around.

Three control records were recorded below 512 Hz (`n16` at 100 Hz, `n4` and `n8` at 200 Hz) and are
upsampled to 250 Hz by the same path as every other record. Nothing above 50 Hz survives in `n16`;
the models read 16-30 Hz, so the band they use is intact, and the record is kept.

## Arm D — the derivation axis, confirmatory, 11 December 2026

Registered before any signal is scored on these channels. The DOD-H and DOD-O signals were deleted
from the working machine after Arm A finished and are being downloaded again from Zenodo as this is
written; nothing from them has been opened since. The Arm A predictions that already exist are on
F3_F4 and F3_M2 only, and no number below has been computed on any other derivation in DOD-O.

### Why this arm exists

Arm A produced the largest single factor this project has measured: re-scoring the same DOD-H
nights on F3_F4 and F3_M2 instead of the FP pair moved v2 by +0.106 [0.045, 0.175]. That comparison
was **exploratory**. It was decided after the montage mismatch between the two datasets forced a
channel change, which is exactly the situation in which a number should not be trusted: the
comparison was chosen once the data had already been handled.

So the largest term in the decomposition table is the one with the weakest standing. This arm fixes
that, by testing the question properly and in both cohorts before looking.

### What is scored

The five derivations the two datasets share — **F3_F4, F3_M2, C3_M2, F3_O1, F4_O2** — plus, in
DOD-H only, the **FP1_F3 and FP2_F4** pair the headband result used. Every derivation is scored on
the same nights, against the same consensus labels, on the same epoch grid, through the same code
path, with the four frozen models. Nothing differs between conditions but which pair of wires the
voltage was measured across.

The derivations are ordered once, now, by inter-electrode distance, because that is the physical
quantity a prediction can be made about: **FP1_F3 and FP2_F4 (shortest, adjacent frontal) < F3_F4 <
F3_M2 and C3_M2 < F3_O1 and F4_O2 (longest, front to back).** A longer distance sees more cortex and
a larger signal for the same noise, so if the headband models are limited by what a short frontal
derivation can see, the score should rise along this ordering.

### Predictions

- **D1, the one that matters.** The derivation is a larger factor than the population. Measured, per
  model and per cohort, as the spread across the five shared derivations (highest minus lowest mean
  per-person kappa) against the population effect Arm A measured for the same model. Supported if
  the spread's bootstrap interval lies wholly above that effect.
- **D2.** It is a property of the derivation, not of the cohort. Measured as the Spearman correlation
  between the five derivations' mean kappas in DOD-H and in DOD-O, per model. Supported if the
  interval excludes zero and the point estimate is above 0.5.
- **D3.** Score rises with inter-electrode distance, for v2. Spearman between the distance ordering
  above and mean per-person kappa. Supported if the interval excludes zero in that direction.
- **D4.** The two model families do not agree on which derivation is best. Measured as the Spearman
  between v2's and the CNN's derivation rankings, within a cohort. Supported if the interval
  includes zero or is negative. This is the prediction that would be most awkward if it fails,
  because the whole paper argues these families fail differently.
- **D5.** Even the best derivation stays below the human ceiling measured on DOD-H (each scorer
  against the consensus of the other four, 0.690 to 0.789). Supported if the best mean per-person
  kappa's interval lies wholly below 0.690.
- **D6.** Descriptive, no threshold: the label-free shift guard's verdict per derivation, and the
  q75 gain correction's estimate per derivation.

All within-cohort contrasts are paired on the record, because the same nights are scored under every
condition, with 10,000 person-level resamples and Holm correction across the five derivations.

### What this arm cannot say, stated before the result

**It is not a design recommendation.** F3_O1 and F4_O2 run from the forehead to the back of the
head. No forehead headband can record them, and nothing in this arm suggests a band should try. If
the longest derivations win, the finding is about what the external gap is made of — part of it is
simply that a forehead band sees less — and not about a product. If a reader takes a sentence from
this arm as advice to move the electrodes, the write-up has failed, and the write-up says so.

It is also still within-dataset. Both cohorts come from one group and one device, so "derivation"
here means a choice of channels inside one recording, not the derivation differences between a
headband and a clinical montage, which no dataset in this project separates.

### Arm D amendment, 11 December 2026, before any signal was scored

The FP pair cannot be included on the same footing. The compact files being re-downloaded keep only
the five derivations the two datasets share, and the DOD-H FP files are not being fetched again, so
including FP would also mean comparing a two-channel condition against five one-channel conditions.
Every condition in Arm D is therefore a **single derivation**, scored as that one channel in both
channel slots, which is the per-channel-and-average path the models already use. The FP comparison
stays where it is: Arm A's exploratory result, labelled as such. D3's distance ordering drops its
first rung and runs F3_F4 < F3_M2 and C3_M2 < F3_O1 and F4_O2. Recorded before any signal was read.

### Arm D disclosure, 11 December 2026: a one-record smoke test was run and its numbers were seen

Before the full run, `analysis/derivation_arm.py` was executed on a single DOD-H record on the
F3_O1 derivation, into a scratch directory that was then deleted, to check that the code path works
end to end on the re-downloaded files. The four kappas it printed were seen. They are not reported
as a result and the scratch output was discarded, but seeing them is a look at the data before the
analysis, and the rule in this repository is that such a look is written down rather than left out.

What was seen: on that one record the CNN and YASA scored higher than their DOD-H frontal means and
v2 scored lower. One record says nothing, and no prediction, threshold or analysis choice was
changed after seeing it; D1 to D6 stand exactly as registered above. The disclosure exists so that a
reader can judge that for themselves rather than take it on trust.

Running the full arm on a subset would have been the worse error, because the label-free gain
correction is calibrated as a median across the records in a group, so a partial run would produce
a different correction than the complete one. The arm is run once, on every record.

### Arm D scorer provenance, 11 December 2026, found before the arm was reported

Arm D reads the five scorers' hypnograms from the dataset authors' own evaluation repository,
`Dreem-Organization/dreem-learning-evaluation`, pinned to commit `1e4c142d`. `scripts/fetch_scorers.sh`
fetches exactly that commit, so the reference labels are reproducible from this repository alone.

Pinning it exposed a difference from the earlier arms. For two DOD-H records,
`5bf0f969-304c-581e-949c-50c108f62846` and `b5d5785d-87ee-5078-b9b9-aac6abd4d8de`, the scored window
from the pinned source is 947 and 918 epochs, while the window the population arm used was 887 and
858: 60 epochs, half an hour, shorter at the end of each night. The earlier scorers directory was
not kept in this repository and cannot now be inspected.

**Which one is right.** Both are correctly aligned at the start, which was checked against the
hypnogram stored inside each record's own HDF5 file: agreement 0.962 and 0.957 for the earlier
window, 0.960 for the pinned one. The difference is only that the earlier window stopped half an
hour early. The pinned source is the one used from here on, because it is the dataset authors'
published file, it is reproducible from a commit hash, and nothing distinguishes the earlier one
except that it scored less of each night.

**What this costs.** Two of 25 DOD-H records now carry about 6 per cent more scored epochs than they
did in the population arm, so Arm D's DOD-H numbers are not exactly comparable with Arm A's. D1
compares Arm D's derivation spread against Arm A's population effect, and that comparison inherits
the difference. It is reported with this note attached rather than silently.

**Not fixed here.** The clean repair is to re-run the earlier arms on the pinned source and
republish whatever changes. That re-runs numbers already in the paper, so it is not done inside an
arm that was registered for something else. It is recorded as the open item it is.

## Addendum, 20 December 2026: fifteen more seeds, and what they did to the threshold

Written after the fifteen were trained and scored. Exploratory, and recorded here because the
result bears on a rule that was registered.

The 28 November addendum fixed a rule over **five** seeds: the seed statement stands if the
five-seed range of Sleep-EDF wake recall is at least 0.10 while the BOAS kappa range stays below
0.02. Scored as written, over those five, it holds: 0.241 and 0.0080. That verdict stands.

Fifteen further seeds (20261201-20261215, 10 passes, everything else as in the matched-length
check) were trained on 20 December to measure the spread rather than test it. Over all twenty the
same two numbers read 0.385 and 0.0711. The external half of the threshold is met more clearly;
the headband half is not met at all, and would not have been had twenty seeds been registered
instead of five. The five registered seeds fall in a band nine times narrower than the twenty.
Nothing was selected: every seed trained is reported, and the fifteen were fixed as a block
before the first was run.

Two consequences, both written into the paper:

1. The claim that these networks are *indistinguishable* on the headband does not survive twenty
   seeds, and is withdrawn. BOAS kappa runs from 0.669 to 0.740.
2. A new descriptive result, which no rule covers: across the twenty, BOAS kappa does not predict
   Sleep-EDF wake recall (Kendall's tau -0.04, 95% bootstrap interval -0.41 to 0.36). The seed
   with the lowest headband kappa has the highest external wake recall.

## Addendum, 22 December 2026: C6 computed

C6 of the CAP arm, registered as descriptive with no threshold, was not computed when the rest of
the arm was run, although the paper said it was in the result files. It is now computed, by
`analysis/rbd_arm_c6.py`, from the predictions that arm already saved; no modelling choice was
added and no threshold applied. The paper reports it. The gate stays shut and the arm still makes
no claim about the disorder.

## Addendum, 22 December 2026: D4 recorded as unevaluable

D4 of the derivation arm asked whether the two model families disagree on which derivation is best,
and set its criterion on a correlation interval. No interval was computed, and with five
derivations per cohort a Spearman coefficient rests on five paired ranks, so no interval would be
informative. The coefficients are in the result file and neither is distinguishable from zero,
which is the direction D4 predicted, but the test as registered is underpowered. It is recorded as
unevaluable rather than as support, and the paper says so. This was found in a pre-submission check
on 22 December, not at the time the arm was run.

## Addendum, 23 December 2026: errors found in the last read before posting

No model, threshold or prediction changes here. The entries above are left as they were written; where
one of them is wrong, this entry is the correction.

1. **CAP does carry age and sex.** The 20 December inventory said no record carries either. The
   annotation headers hold none, but PhysioNet publishes both for every record in a separate file,
   `gender-age.xlsx`. The nine scored controls average 33 years (23 to 42; 7 women, 2 men) and the 21
   RBD patients 71 (58 to 82; 3 women, 18 men). The gap of 37 years is past the ten this plan allows,
   so C3 is an age-and-disorder difference, with the gap stated, and never an RBD effect. The gate had
   closed already, so no conclusion changes. `analysis/rbd_arm_ages.py`,
   `results/rbd_arm/demographics.json`. The plan's "single scorer per record" is also not
   something the database states; it says the scoring was done by neurologists at the centre.
2. **One seed's row mixed two models.** In the twenty-seed table, seed 20261108 had the headband kappa
   of its 10-pass model and the Sleep-EDF wake recall of the frozen 25-pass CNN (0.130). Its own value
   is 0.100. The five-seed range of wake recall is therefore 0.271, not 0.241; the rule holds as before.
   The twenty-seed range, tau (-0.04) and its interval (-0.41 to 0.36) are unchanged to two decimals.
3. **One run was discarded.** Seed 20261201 was first trained in a cloud container under newer library
   versions (BOAS kappa 0.7291). That run was deleted, so that all fifteen came from one environment, and
   the seed was retrained with the others (0.7353). "Every seed trained is reported" is true of seeds,
   not of runs. The first run's files no longer exist.
4. **The CNN's whole drop came from another variant.** The additivity arithmetic took the headband-to-DOD-H
   drop from the class-weighted CNN with temporal context (0.437) while its four factors were measured on
   the plain CNN. On the plain CNN the drop is 0.431, and the share is 75%, not 74%.
5. **D4.** The 22 December entry said the result lay in the direction D4 predicted. In words, D4 says the
   two families do not agree on which derivation is best. They do: F3_M2 is best for v2 and for the CNN in
   both cohorts. The registered correlation test still cannot be scored; the sentence behind it is
   contradicted.
