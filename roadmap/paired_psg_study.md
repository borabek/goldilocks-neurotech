# Paired headband and PSG study: separating the device from everything else

**Proposal, version 0.1 (30 November 2026). Needs a sleep lab partner and ethics approval.**

## The problem this solves

The preprint compares models trained on a forehead headband with the same models on three external
datasets. Every external dataset changes several things at once: the recorder and electrode placement,
but also the people, the lab, the scorers, the scoring rules and the length of the recording. When the
CNN fails on DOD-H, the paper cannot say how much of that is the device and how much is the people or
the scorers. Its mechanism experiments (band occlusion, gain changes) are simulations on the same data,
not a controlled change of device.

The fix is to hold everything constant except the device: the same people, the same nights, the same
scorers, recorded by the headband and by standard PSG at the same time.

## Step 0: what can be done now, for free

BOAS itself recorded the headband and PSG simultaneously, and the PSG files are published alongside the
headband files on OpenNeuro (ds005555, `acq-psg`). The models were trained on the headband channels
only. If the PSG montage includes frontal EEG leads (to be checked in the channel files), the frozen
models can be run on those PSG channels for the 20 BOAS test people. That is a device change with
exactly the same people, nights and expert labels, and it uses no new data.

This should be pre-registered like the external test (hypotheses and the comparison fixed, then the PSG
channels opened) and done before asking anyone for lab time. If the drop on BOAS PSG channels is as large
as on DOD-H, the device explains most of the gap; if it is small, the people and scorers do, and the
study below should be redesigned around that.

## The study

**Design.** Adults sleep one night in a sleep lab wearing full PSG and the forehead headband at the same
time. One night per person. A second night for a subset of 10 people, to estimate night-to-night
variation inside a person.

**Participants.** 40 adults: 20 healthy volunteers and 20 people already booked for a diagnostic PSG
for suspected sleep apnoea or insomnia, who agree to wear the headband as well. The clinical half
matters because HMC showed that patients behave differently from volunteers.

**Recording.** Standard AASM PSG montage. Headband placed per the manufacturer's instructions,
synchronised to the PSG by a marker event at lights-off and a check against a shared signal feature.

**Scoring.** PSG scored to AASM rules by two independent scorers blind to all model output, with
disagreements resolved by a third. The headband is never scored by hand; it is only an input.

**Comparisons**, all on the same epochs:

| Model input | What changes compared with BOAS training |
| --- | --- |
| Headband channels | People and lab only |
| PSG frontal channel closest to the headband (for example Fp1 or F3 against a mastoid) | People, lab and device |
| PSG central channel (C4-M1) | People, lab, device and placement |

The difference between the first two rows is the device effect, with people, nights and scorers held
fixed. The difference between the second and third is the placement effect.

**Primary outcome.** Cohen's kappa against the PSG consensus, per person, and the paired per-person
difference between headband input and PSG frontal input, for v2, the CNN and YASA. 95% person-level
bootstrap intervals.

**Secondary outcomes.** Total sleep time error; wake recall (where the CNN broke); whether the shift
guard in `src/shift_check.py` fires on the PSG input and not on the headband input.

**Sample size.** The paired design is what makes 40 people enough. Back-calculated from the paper's
bootstrap intervals, the person-level standard deviation of kappa is mostly between 0.11 and 0.17 on
the night-time datasets. If the two inputs correlate at 0.5 within a person, the standard deviation of
the paired difference is about the same, and 40 people give a 95% interval of roughly plus or minus
0.035 to 0.05 on the mean difference. That is narrow enough to tell a device effect of the size seen
on DOD-H (kappa drops of 0.2 or more for the CNN family) from no effect. It will be recomputed from
Step 0's variance before the study is fixed.

## What it needs

- A sleep lab partner with AASM-accredited scorers. If the lab is in the NHS, the study needs NHS
  Research Ethics Committee review through IRAS and HRA approval, which replaces the University's own
  full review.
- One or more headbands of the BOAS type, and agreement from the manufacturer or a clear licence to use
  the device in research.
- Pre-registration of hypotheses, the analysis and the frozen models before the first night.

## Risks to participants

Low. PSG is standard care for the clinical half and routine research for the volunteers; the headband
adds a soft band on the forehead. The main burden is a night in a lab. Patients receive their clinical
report as normal; the headband output plays no part in it.
