# Goldilocks: the research programme

One question runs through everything here: **when does a sleep or attention model trained on one
headband, in one population, scored by one set of people, still mean something somewhere else?**
The preprint answers a small part of it and shows that the obvious answer is wrong. This document is
the whole plan, written in one place, in the order the work has to happen and with the data each
step actually needs.

Written 10 December 2026. Nothing below stage 0 has started.

---

## Where the programme stands

The preprint established two things, both by pre-registered test:

1. Choosing a model by its score on held-out people from the same headband does not choose the model
   that travels. Rank correlation between headband kappa and external kappa: -0.43, -0.14, 0.07.
2. The recorder is not the cause. Scoring the same BOAS nights from the simultaneously recorded PSG
   (same people, same labels, same epoch grid) moved v2 by -0.010 [-0.081, 0.048] and the CNN by
   +0.012 [-0.022, 0.043]. Three of four pre-registered predictions were contradicted.

So the external collapse belongs to what else changes with a dataset: the population, the scorers,
the scoring rules, the derivation and the recording length. The programme starts by measuring those,
because every clinical ambition below depends on knowing which of them matters.

---

## Stage 0 — Finish the decomposition (2 weeks, data in hand or open)

### 0.1 Population axis: DOD-O

DOD-O is DOD-H's sibling: 55 patients with obstructive sleep apnoea, recorded by the same group with
the same device and the same five-technologist scoring protocol. DOD-H is 25 healthy volunteers.
Running the frozen models on both isolates the population the way the PSG test isolated the recorder.

- **Reuses:** `src/external_eval.py` unchanged; `scripts/fetch_dodh_compact.py` with a changed
  dataset name.
- **Measures:** kappa, macro-F1, wake recall, REM recall and sleep-time error on DOD-O against DOD-H;
  whether the q75 gain correction and the shift guard behave the same.
- **Honest limit:** "population" here means healthy volunteers against apnoea patients, and apnoea
  fragments sleep. It is a clean contrast of who is recorded, not of age or sex.

### 0.2 Scorer axis, per stage

The human ceiling is already measured overall (each DOD-H scorer against the consensus of the other
four, 0.690 to 0.789). What is not known is where the disagreement sits.

- Score the models against each of the five scorers individually, not only the consensus, which is
  itself built from them.
- Split scorer disagreement and model error by stage. The question that matters: do the models fail
  where the humans also disagree (N1, REM transitions), or where the humans agree? The first is
  largely label noise and the reported numbers are pessimistic; the second is a real model failure.
- Repeat on DOD-O, which is also five-scored.

### 0.3 The residual

What the first two do not explain belongs to derivation, scoring rules and recording length. Report
it as a residual rather than attributing it.

### Output

A decomposition table: recorder (measured, about zero), population, scorer noise, residual. This
turns the current paper's "I cannot separate these" into "three of them are separated", and is
either a second preprint or a much stronger v2.

---

## Stage 1 — Clinical populations, in order of what the data allows

Four conditions, ordered by how soon real work can start, not by how interesting they sound. Each
one is a question about whether the measurement survives in that population, never a claim about the
condition.

### 1.1 Autism — the best data fit (open, no permissions)

The Simons Sleep Project publishes **Dreem 3 EEG headband** recordings taken at home from 102
autistic children aged 10 to 17 and 98 of their non-autistic siblings, more than 3,600 nights, with
smartwatch and sleep-mat data, parent questionnaires and diaries alongside.

This is the closest public data to what Goldilocks is actually about: a forehead headband, worn at
home, in children, with sibling controls. It allows questions nothing else here can:

- Does staging quality differ between autistic children and their siblings, and in which stages?
- Night-to-night variability within a child, which is the quantity any treatment-monitoring claim
  would rest on and which no single-night dataset can show.
- Headband against the sleep mat and the watch: three devices, same nights.

Separately, the NCH Sleep DataBank has 149 autistic children aged 8 to 16 with 197 age-matched
controls, and published machine-learning results on them (AUC 0.93 to 0.98) that give an external
comparison point.

**Blocked on:** a supervisor. SFARI Base needs a principal investigator, an institutional
Signing Official and an IRB approval or exemption, not a student registration. The earlier estimate
here was wrong; [`data_access.md`](data_access.md) sets out what each dataset actually requires.

### 1.2 Parkinson's, through REM sleep behaviour disorder (open)

RBD is among the strongest early markers of Parkinson's disease. The CAP Sleep Database on PhysioNet
is open access and contains 22 RBD recordings and 16 controls, with frontal bipolar derivations
(Fp2-F4, F4-C4) and REM annotated.

The honest reason this is interesting and the honest reason it is gated are the same: **REM is the
stage these models lose first.** v2's REM recall falls from 0.694 on BOAS to 0.137 on DOD-H. A model
that cannot hold REM on a new dataset cannot say anything about an REM parasomnia. The study is
therefore framed as a test of the measurement, with a likely negative result that is worth
publishing either way.

**Watch out for:** CAP is scored to Rand-and-Kales rules, not AASM, so stages must be mapped and the
rule change becomes yet another axis; the recordings are old and from one Italian centre; 22 against
16 is small.

### 1.3 ADHD — the original purpose

This is what the project was built for, and the plan already exists in
[`adhd_paediatric_protocol.md`](adhd_paediatric_protocol.md): a home feasibility study in children
aged 8 to 12 on stable stimulant medication, observational, with no change to anyone's treatment.

What has changed is that a data-first step can come before the clinical one. The NCH Sleep DataBank
holds 3,984 paediatric sleep studies with linked electronic health records, including diagnoses and
medications. That allows a retrospective question with no recruitment at all: in children with an
ADHD diagnosis on stimulant medication, how does sleep differ from matched controls, and does the
staging model hold up on them?

**Blocked on:** less than was thought. The NSRR copy is granted per dataset on a web-based Data
Access and Use Agreement, non-commercial use only; the credentialed copy with the training course is
the PhysioNet one. Submit the NSRR agreement now: it costs an evening and the wait runs in the
background. See [`data_access.md`](data_access.md).

### 1.4 Alzheimer's and dementia — longest lead time

Sleep and circadian disruption appear early in Alzheimer's, and sleep EEG has been used to separate
dementia, mild cognitive impairment and normal cognition in a clinical set of 10,784 polysomnograms
from 8,044 people. That work came out of the Human Sleep Project / BDSP collection, which is
published as an open AWS dataset and is explicitly aimed at brain-health indicators including
neurodegenerative disease. The NSRR also holds HAASSA, home polysomnography in an elderly cohort
under surveillance for Alzheimer's.

So the data exists, but it is large, mostly elderly, clinical-montage and access-controlled, and the
question is furthest from a forehead headband. This arm is a reading and access-application task
first, and an analysis second.

### The gate that applies to all four

No clinical arm produces a claim about a condition until the staging measurement has been shown to
hold **in that population's recordings**, stage by stage, with the stages the condition depends on
reported separately. If the measurement does not hold, that is the result, and it is published as
such. This is not caution for its own sake: the preprint exists because a model that looked good
in-domain did not travel, and repeating that mistake with a disease attached would be worse.

---

## Stage 2 — Prospective studies (needs people, ethics and time)

These cannot be brought forward by finding better public data; they need participants.

- **Day model** ([`day_model/`](day_model/)): does the headband see attention lapses in people it has
  never seen? Protocol, consent form and ERAMS application draft are written and waiting for a
  supervisor. This is the only one a student can run alone, and it tests the half of the original
  Goldilocks idea that has never been tested at all.
- **Paired headband and PSG** ([`paired_psg_study.md`](paired_psg_study.md)): the prospective version
  of the device test, in a sleep lab, with a clinical half. Step 0 of that document — BOAS's own PSG
  channels — is now done and came back negative, which lowers this study's priority and changes its
  question from "does the device matter" to "does it matter outside one laboratory".
- **ADHD paediatric feasibility** ([`adhd_paediatric_protocol.md`](adhd_paediatric_protocol.md)):
  needs a clinician, NHS ethics through IRAS, and the two above.

## Stage 3 — Translation (only with a clinical partner behind it)

- [`regulatory/`](regulatory/): intended use, the ISO 14971 hazard list built from failures this
  project actually measured, and where IEC 62304 and ISO 13485 would apply.
- [`specs/release_profile_design.md`](specs/release_profile_design.md): turning measured sleep and
  attention into a target drug-release profile. Needs the paediatric data.
- [`specs/evidence_tracker.md`](specs/evidence_tracker.md): buildable now, needs only time.
- [`specs/nanoparticle_screener.md`](specs/nanoparticle_screener.md): parked until a dataset justifies
  it, for reasons the exposure-model work already measured.

---

## Rules that hold everywhere in this programme

1. Hypotheses, thresholds and analysis code are fixed and pushed before the data is opened.
2. Validation groups by whatever the confound is — person, source study, cohort — never by row.
3. Every figure is person-level with a bootstrap interval; no single-seed comparisons.
4. Negative results are published with the same effort as positive ones. Two of this project's three
   main results so far are negative.
5. Every number in a paper is regenerated from code and checked against its source
   (`scripts/verify_claims.py`), and the repository rebuilds from a clean clone
   (`scripts/clean_clone_check.sh`).
6. No claim about a condition, a treatment or a person's health. This is research software.

## Timeline

| Horizon | What |
| --- | --- |
| Done, 10 Dec | Stage 0: the recorder, the derivation, the position, the population and the reference |
| Done, 12 Dec | The derivation registered properly across five derivations in two cohorts |
| Done, 13 Dec | A 30-minute label misalignment in two DOD-H recordings found, corrected and published |
| Done, 16 Dec | The human ceiling measured in the patient cohort as well as the healthy one |
| 1-3 months | Autism arm on the Simons data; RBD arm on CAP; NCH and BDSP access applications submitted |
| 3-6 months | Day model, if a supervisor is found; ADHD retrospective once NCH access arrives |
| 6-12 months | Alzheimer arm; paired PSG study; the ADHD prospective study with a clinician |

## Status

| Item | Status | Data | Blocked on |
| --- | --- | --- | --- |
| Device axis | **Done**, negative | BOAS PSG, open | — |
| Population axis (DOD-O) | **Done**, corrected 13 Dec; costs the CNN and YASA, not v2 | Open | — |
| Scorer axis, per stage | **Done**, the gap is not label noise | In hand | — |
| Derivation axis | **Done and registered**, a factor of ordinary size, not the largest | DOD-H and DOD-O, open | — |
| Human ceiling, both cohorts | **Done**, descriptive; the ceiling's fall does not explain the models' | Scorer files, open | — |
| Autism (Simons Sleep Project) | Application stage | Controlled, SFARI Base | A supervisor to be PI |
| Parkinson / RBD (CAP) | **Pre-registered**, code written and tested | Open | Network access to physionet.org |
| ADHD retrospective (NCH) | Ready to apply | NSRR agreement | Submitting the DAUA |
| Alzheimer (BDSP, HAASSA) | Reading stage | Credentialed | Access, and a sharper question |
| Day model | Written, unsubmitted | Collected by the study | A supervisor |
| Paired PSG | Proposal | Collected by the study | A sleep lab |
| ADHD prospective | Outline | Collected by the study | Clinician, NHS ethics |
| Regulatory pack | First drafts | — | A defined product |
| Evidence tracker | Spec | Public registries | Time |
| Nanoparticle screener | Parked | Does not exist yet | A dataset worth the model |
