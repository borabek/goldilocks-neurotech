# Day model: can a forehead EEG headband see attention slipping?

**Study protocol, version 0.1 (30 November 2026). Not yet reviewed or approved.**

Principal investigator: Bora Bayrakci, undergraduate, School of Computer Science and Electronic
Engineering (CSEE), University of Essex. Supervisor: to be confirmed.

## 1. Why

Goldilocks started as a two-part idea: measure sleep at night, measure attention during the day, and
use both to judge whether a treatment is working for one person. The preprint covers the night and
shows how fragile a forehead model is when the device changes. The daytime half has never been tested.

The question here is narrow on purpose. During a boring task that needs sustained attention, do the
few seconds of forehead EEG before a lapse look different from the seconds before a correct response,
in a person the model has never seen? If the answer is no, the daytime half of the idea should be
dropped or rethought before anyone builds on it.

## 2. Hypotheses

Fixed here and to be committed to the repository, with a hash, before the first participant is
recorded.

- **H1.** A model trained on other people predicts the next-trial lapse from the preceding 8 seconds of
  forehead EEG better than chance: mean per-person area under the ROC curve above 0.5, with the 95%
  person-level bootstrap interval excluding 0.5.
- **H2.** The EEG model beats a baseline that uses only time on task and the person's recent reaction
  times. This matters more than H1: lapses get more common as a task goes on, and an EEG model could
  pass H1 just by tracking the clock.
- **H3 (exploratory).** Features that carried over between devices in the sleep work (relative band
  power, especially alpha and theta) carry the signal, rather than raw amplitude.

## 3. Design

Within-person, single session of about 60 minutes in a quiet room on campus. No deception, no drugs,
no stimulation. Participants wear a consumer dry-electrode forehead EEG headband (the same kind of
device as in the sleep work) while doing a computerised task.

**Task.** The Sustained Attention to Response Task (SART; Robertson et al., 1997): digits 1 to 9 appear
one at a time on a screen; press a key for every digit except 3. It is simple, widely used and known
to produce lapses in healthy adults within minutes. Four blocks of about 8 minutes, short breaks in
between. Every 60 to 90 seconds at random, a thought probe asks "Where was your attention just now?"
(on task / thinking about something else / blank), answered with one key.

**Session plan**

| Minutes | Step |
| --- | --- |
| 0-10 | Information sheet recap, questions, consent form, short questionnaire (age band, sleep last night, caffeine today) |
| 10-15 | Headband fitted, signal checked, 2 minutes eyes open and 2 minutes eyes closed at rest |
| 15-20 | Practice block (not analysed) |
| 20-55 | Four task blocks with breaks |
| 55-60 | Headband removed, debrief, chance to ask questions |

## 4. Participants

- Adults aged 18 or over, recruited by poster and email from University of Essex students and staff.
- Excluded: anyone who reports epilepsy or a history of seizures, a skin condition on the forehead, or
  who is taking medicine that they have been told affects alertness. These are exclusions for the
  participant's comfort and for data quality; the procedure itself carries no seizure risk (no
  flashing stimuli).
- No one in a dependent relationship with the investigator (for example students the investigator
  teaches or marks).
- Target: 30 people. This is a feasibility-sized sample. With about 30 lapses per person over 32
  minutes of task, 30 people give roughly 900 lapses; that is enough to estimate a per-person AUC with
  an interval of usable width, but not to detect small effects. The point of this study is to find out
  whether a larger one is justified.

## 5. Data

| Data | Form | Identifiable? |
| --- | --- | --- |
| Forehead EEG | Raw signal from the headband, 256 Hz or the device's native rate | No, once stored under a study code |
| Task events | Stimulus, response, reaction time, probe answers, with timestamps | No |
| Questionnaire | Age band (18-24, 25-34, 35+), hours slept last night, caffeine today (yes/no) | No |
| Consent form | Name and signature | Yes; kept separately, on paper or in the University's e-signature system |

The link between name and study code is kept only on the consent form, stored separately from the
data, and destroyed once the withdrawal window (two weeks after the session) closes. After that the
dataset is anonymous. Data are stored on University-managed storage, not personal devices. If the
data are shared with the paper, only the anonymous dataset is shared, and only if participants agreed
to that on the consent form.

## 6. Labels and analysis

A **lapse** is a key press on a 3 (commission error) or a reaction time on a go trial above the
person's own 90th percentile. Probe answers are a secondary label.

Features from the 8 seconds before each stimulus: the same per-epoch features as the v2 sleep model
(relative band powers, log SD, spectral edge and so on), computed in 2-second windows. Models:
gradient boosting on the features, and the time-plus-reaction-time baseline for H2.

**Validation:** leave-one-person-out. A person's data never appears in training and test at once,
which is the whole lesson of the sleep paper.

**Statistics:** per-person AUC, averaged over people; 95% intervals from 10,000 person-level bootstrap
resamples; H2 tested on the paired per-person difference. Holm correction across H1 and H2.

**Analysis code** is written and run on simulated data before the first real recording, then frozen
with the hypotheses.

## 7. Risks to participants

Low. The headband is a consumer device worn on the forehead with dry electrodes; possible minor
discomfort or a temporary mark. The task is boring, which is the point. Participants can stop at any
time without giving a reason. The headband is cleaned with alcohol wipes between participants. No
information about health is collected beyond the three questionnaire items, and the study gives no
feedback about anyone's attention or brain activity, because the model is unvalidated and feedback
could be misread as a diagnosis.

## 8. What would change the plan

- If H1 fails: report it, and drop the daytime half of Goldilocks unless there is a specific reason
  to think a different task or device would change the result.
- If H1 passes but H2 fails: the headband sees fatigue over time, not lapses; say so.
- If signal quality excludes more than a third of the task time (as happened on some sleep nights),
  stop after 10 participants and fix the fitting procedure before continuing.

## References

- Robertson IH, Manly T, Andrade J, Baddeley BT, Yiend J (1997). 'Oops!': performance correlates of
  everyday attentional failures in traumatic brain injured and normal subjects. *Neuropsychologia*
  35(6):747-758.
- University of Essex, Research governance, ethics and integrity:
  https://www.essex.ac.uk/student/research-governance
