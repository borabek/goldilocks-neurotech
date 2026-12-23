<!-- Generated from README.md.in by paper/make_numbers.py. Edit the template, not this file. -->
# Goldilocks: forehead-EEG sleep staging, and what actually breaks it

[![checks](https://github.com/borabek/goldilocks-neurotech/actions/workflows/checks.yml/badge.svg)](https://github.com/borabek/goldilocks-neurotech/actions/workflows/checks.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25105386.svg)](https://doi.org/10.5281/zenodo.25105386) [![paper](https://img.shields.io/badge/paper-10.5281%2Fzenodo.25547978-blue)](https://doi.org/10.5281/zenodo.25547978)


> **Correction, 12 December 2026.** Two of the 25 DOD-H recordings were scored against labels half
> an hour out of step with the signal in release v1.0.0, so some of its DOD-H numbers are wrong.
> Everything below is from the corrected run. What changed, by how much, and what did not:
> [`docs/CORRECTION_2026-12-12.md`](docs/CORRECTION_2026-12-12.md). DOD-O is unaffected.

Bora Ilban Bayrakci, University of Essex. Project page:
[borabek.github.io/goldilocks-neurotech](https://borabek.github.io/goldilocks-neurotech/).

This started as a project at the Oxford NeuroTech Hackathon (7-8 November 2026) and is now an
individual research output. The question is narrow: a sleep stager trained on a two-channel
forehead headband looks good on held-out people from the same headband. How much of that
survives on other recorders, and why does it break where it does?

Two model families are trained on the BOAS headband recordings (OpenNeuro ds005555) and frozen:

- **v2**, gradient boosting on 14 spectral features per channel, with a sequence smoother;
- **a CNN family**, a small 1-D network on the raw 64 Hz signal, with several variants.

They are then tested on Sleep-EDF and, in a test written down before any label was seen
(`PREREGISTRATION.md`, tag `prereg-v1`), on DOD-H and a 25-recording subset of HMC. YASA is the
off-the-shelf baseline. DOD-H's five human scorers give a ceiling.

**How this was run.** The hypotheses, thresholds and scoring code for the external tests were
committed and tagged before the labels were downloaded, so the predictions below could fail, and
most of them did: three of the four predictions of the recorder test were contradicted, and the
derivation hypothesis came out with its sign reversed. One result that had survived its
pre-registered test did not survive a replicate-seed check added afterwards, and is reported as
withdrawn rather than removed. One scoring error found after release is corrected in the open, at
the top of this page. The headline numbers in the paper are written in by
[`paper/make_numbers.py`](paper/make_numbers.py) from the result files, and
[`scripts/verify_claims.py`](scripts/verify_claims.py) checks the text back against them. CI runs
both on every push, re-scores the pre-registered external test to confirm it comes out unchanged,
and checks the frozen files against their hashes;
[`scripts/clean_clone_check.sh`](scripts/clean_clone_check.sh) reproduces the results from a fresh
clone, in CI on every push to `main`. More detail in
[How the evidence is kept honest](#how-the-evidence-is-kept-honest).

## What came out

- Picking a model by its headband score doesn't pick the one that travels. Across the eight frozen
  headband models, the rank correlation between headband kappa and kappa on a new dataset was
  -0.43, -0.14 and 0.07; widening the test to
  19 models, including retrained ones and extra seeds, did not
  change that. The weakest frozen CNN on the headband was the best headband model on DOD-H and HMC.
- What a model was trained on mattered more than its rank at home. YASA, trained on clinical PSG, was
  the worst model on the headband and the best on all three clinical-style datasets (kappa 0.655
  on DOD-H and 0.614 on HMC; the human scorers on DOD-H range from
  0.690 to 0.789).
- A label-free gain correction, fixed in advance, helps v2 where the amplitude mismatch is large
  (DOD-H, estimated gain 4.06) and hurts it where the mismatch is small
  (HMC, 1.38), where it
  pushes REM over into wake.
- The CNNs lose wake on PSG recordings (0.87 wake recall on the headband, 0.13 on Sleep-EDF for the
  frozen model) and use 16-30 Hz power as a wake cue on every dataset.
- Retraining without that cue looked like a fix on one seed and wasn't one. Across
  20 seeds of one recipe, headband kappa runs 0.669 to
  0.740 and Sleep-EDF wake recall 0.07 to
  0.46 -- and the first shows no relation to the second (Kendall tau
  -0.04, interval -0.41 to 0.36). Single-seed
  comparisons of a few points between CNN variants mean little. The first five seeds happened to fall
  in a band 9 times narrower than the twenty, which is why the earlier
  write-up called these models indistinguishable on the headband; that word is withdrawn.
- Changing only the recorder costs nothing measurable. Scoring the same BOAS nights from the PSG recorded
  beside the headband -- same people, same labels, same epoch grid, different amplifier and
  electrodes -- moved v2 by -0.010 [-0.081, 0.048] and the CNN by
  +0.012 [-0.022, 0.043], while YASA, trained on
  clinical PSG, gained 0.072 [0.028, 0.121]. Three of that test's four pre-registered
  predictions were contradicted. So the external collapse is not the hardware; it belongs to the
  people, the scorers and the scoring rules that change with the dataset.
- Nor is the population, except for the CNN. DOD-O is DOD-H's sibling: 55 apnoea patients, same
  group, same device, same five-scorer protocol, against 25 healthy volunteers. The two do not share
  a montage, so both were scored on the two frontal derivations they do share. Healthy minus
  patients in mean per-person kappa: v2 +0.022 [-0.053,
  0.102], the frozen CNN +0.132 [0.083,
  0.181], YASA +0.109 [0.052,
  0.166]. Patients are not the hard part.
- The derivation matters, and the first estimate of it was too large. Re-scoring the same
  25 DOD-H nights on a different pair of frontal electrodes moved v2 by
  +0.111 [0.051, 0.179], but that
  comparison was chosen after a montage mismatch forced a channel change, so it was registered as
  its own test and re-run on five derivations in both cohorts. Across all five the whole spread is
  0.056 [0.036, 0.096] for v2 on DOD-H and
  0.049 [0.024, 0.095] on DOD-O: a factor
  of ordinary size, not a uniquely large one.
- The reason given for it was wrong, and backwards. A longer inter-electrode distance sees more
  cortex, so the front-to-back derivations should have been the best; they are the worst. The best
  for both v2 and the CNN, in both cohorts, is F3-M2, the one closest to what they were
  trained on (rank correlation with distance -0.63 for v2 on DOD-H). Nothing
  here is advice about where to put electrodes: no forehead band can record F3-O1 or F4-O2.
- The reference is not the explanation either. Five technologists scored every DOD-H epoch; on the
  epochs where all five agree on the stage, v2 is still wrong 46% of the time and the frozen CNN
  34%. The pre-registered prediction that model errors would concentrate where humans disagree
  failed for both headband models (ratios 1.3 and 1.7, threshold 2) and
  held only for YASA (3.2),
  whose errors behave like a human's.
- **A pre-registered arm closed its own gate.** The last arm asked whether any of this survives in
  people with REM sleep behaviour disorder (CAP Sleep Database). It was registered with a gate: no
  statement about the disorder unless the models first stage the healthy sleepers at REM recall
  0.60 and kappa 0.50. On the 9 controls v2
  reaches kappa 0.304 and the CNN 0.108. The gate closed, so
  the arm reports that the measurement does not transfer and makes no claim about the disorder.
  YASA stages the same recordings at 0.704, so the data is not the problem.
  v2 scores 0.192 [0.078, 0.311] *higher* here
  than on DOD-H, against the arm's own first prediction: how current the scoring rules are does not order these
  datasets by difficulty. Detail in [`research_outputs/arm_c/`](research_outputs/arm_c/).
- **How far the pieces go depends on the model.** Summing the four isolated factors as magnitudes gives
  0.100 against v2's whole drop of 0.550, which is 18% of it, and
  0.323 against the CNN's 0.431, which is 75%. "The pieces do
  not add up" is a statement about the feature model; for the CNN they nearly do.
- **And the pieces interact.** The CNN's sensitivity to which derivation is read is
  0.189 per record in healthy sleepers against 0.113 in
  patients, a difference of 0.076 [0.042,
  0.114]. v2 and YASA show nothing of the kind. The cost of changing one factor
  depends on the others, which is one reason a decomposition like this does not close.
- A label-free sleep-window detector, used only on recordings longer than 14.4 hours, cuts YASA's
  sleep-time error on Sleep-EDF from 110 to 41 min and v2's from 236 to 158 min, and leaves night
  recordings alone.

The preprint is [`paper/main.pdf`](paper/main.pdf), archived at
[doi:10.5281/zenodo.25547978](https://doi.org/10.5281/zenodo.25547978). The full write-ups, with every number traced to a
result file, are in
[`research_outputs/day1/`](research_outputs/day1/README.md) (exploratory checks) and
[`research_outputs/day2/`](research_outputs/day2/README.md) (the pre-registered test and the
checks that followed it) and [`research_outputs/day3/`](research_outputs/day3/README.md) (the paper's
benchmark, the ranking test and the follow-up checks).

## Layout

```
PREREGISTRATION.md        hypotheses, thresholds, deviations log and addenda
pipeline.py               shared core: features, metrics, protocol (see note below)
v2_model.py               v2 model
yasa_evaluate.py          masks, windows and scoring used by every evaluation
protocol.json             the BOAS person-level split
v2_protocol.json          v2 design, selection and calibration people
preregistration_hashes.json, SHA256SUMS.txt

src/                      model training, prediction and evaluation
analysis/                 ablations and follow-up analyses (one script per question)
scripts/                  data download and compaction, verify_claims.py
tests/                    unit tests
data/                     derived features, selections and manifests (raw recordings are downloaded)
results/                  every saved model, prediction and metric
research_outputs/         dated write-ups of the research rounds
site/                     the project page, filled in from the result files
paper/                    the preprint: LaTeX source, figure and number scripts, built PDF
docs/                     reproducibility, limitations, data sources and licences, model cards, where files moved
roadmap/                  what comes next: studies, regulatory notes, product specs
hackathon/                the hackathon submission, kept for the record
neurorelease/             the drug-delivery research track from the hackathon
```

`pipeline.py`, `v2_model.py` and `yasa_evaluate.py` stay at the top level on purpose. The
pre-registered evaluation code imports them from there, and its SHA-256 hashes are frozen in
`preregistration_hashes.json`, so moving or editing them would break the record of what was fixed
before the test. Files moved on 27 November 2026; [`docs/LAYOUT.md`](docs/LAYOUT.md) lists every
old and new path, which matters when reading `PREREGISTRATION.md` and the hackathon documents.

## Running it

Install the pinned `requirements.txt`, plus `requirements_live.txt` for the CNN scripts (JAX).
Run everything from the repository root.

```
python -m pytest -q                      # unit tests
python scripts/verify_claims.py          # every figure on the slides and handout against the
                                         # saved results, and every file against SHA256SUMS.txt
python src/reproduce_v2.py               # v2 tests and evaluation from the saved weights
python src/external_eval.py score        # re-score the pre-registered external test
python analysis/benchmark.py             # the paper's main table and ranking test
python paper/make_numbers.py && python paper/make_figures.py   # regenerate the paper's numbers and figures
python src/make_viewer.py                # results/viewer/index.html: every test night, all models, guard verdicts
sh scripts/fetch_boas_psg.sh             # the BOAS PSG recordings (about 3 GB, not in the repository)
python analysis/boas_psg_channels.py prepare data/boas   # then: score, then report
```

`analysis/boas_psg_channels.py` is the pre-registered test that runs the frozen models on the PSG
channels of the same BOAS test nights, with the people, the labels and the epoch grid held fixed, so
that the recorder is the only thing that changes. Its result is
[`results/boas_psg/boas_psg_result.json`](results/boas_psg/boas_psg_result.json).


The raw recordings are not in the repository. `scripts/fetch_external_data.py`,
`scripts/fetch_dodh_compact.py` and `node scripts/acquire.mjs` download them;
`src/build_epoch_cache.py` builds the 64 Hz caches the CNN scripts read. Each script's docstring
gives its exact command line. Datasets and licences: [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md). The full guide, including
what needs raw data, is [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md); everything that limits the
results is in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## How the evidence is kept honest

- Hypotheses, thresholds and the analysis were committed before the external labels were
  downloaded (tag `prereg-v1`), and the frozen models were hashed. Anything added later is written
  as a dated addendum, and every departure from the plan is logged in its deviations section.
- Evaluation is person-level throughout, with paired bootstrap intervals (10,000 resamples) and
  a Holm correction over the confirmatory tests.
- Results that went against the hypotheses are reported the same way as those that held.
- The headline figures in the paper and README, and those in the viewers, are written by a script that
  reads a result file. The others were typed and compared with their files one by one. `scripts/verify_claims.py`
  fails if a figure does not trace back to a saved value, if a
  rendered page has drifted from its template, if a tracked file is missing from the hash manifest,
  or if a claim this project has retracted reappears. What it cannot do is read a sentence: a
  number can be right while the sentence around it is wrong, which is why the corrections in
  `docs/` exist and why the paper was read cold before release.

## Licence and citation

Code is MIT-licensed (`LICENSE`); the paper, figures and result files are CC BY 4.0. Third-party data
keeps its own licence. To cite the paper: B. I. Bayrakci, *The recorder is not what breaks it: a
pre-registered test of forehead-EEG sleep staging on unseen datasets*, 2026,
[doi:10.5281/zenodo.25547978](https://doi.org/10.5281/zenodo.25547978). `CITATION.cff` has the entry for the
paper and the code. Who did what: `CONTRIBUTIONS.md`.
