# First hazard list (ISO 14971 style)

**First draft, 30 November 2026,** for the future intended purpose in `intended_use.md`. ISO 14971:2019
asks a manufacturer to identify hazards, estimate and evaluate the risks, control them, and check that
the controls work. This is only the first step, and its value is that most of the entries come from
failures that were actually measured in this project, not imagined ones.

Severity and probability are rough, on three-point scales, and will be redefined properly once there
is a risk management plan. "Probability" means the probability of harm, not of the software error.

**Severity:** 1 minor (no change in care), 2 moderate (an unnecessary change in medicine or timing,
reversible), 3 serious (harm from a wrong change in treatment that is not caught).

**Probability before control:** L low, M medium, H high.

| # | Hazard | How it leads to harm | Evidence from this project | Sev. | Prob. | Control | Verified by |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | Model used on a headband or channel it was not validated on | Sleep time systematically wrong; clinician changes the dose timing on a false pattern | The best in-domain model ranked low on new recorders (preprint); CNN wake recall fell to 0.10-0.37 on Sleep-EDF across seeds | 2 | H | Device whitelist checked from device metadata; shift guard withholds estimates outside the training envelope | Paired PSG study; guard evaluation on each new device |
| H2 | Amplitude or gain different from training (new electrodes, poor contact) | Same as H1 | 24 of 25 DOD-H recordings outside the BOAS gain range; v2 errors large there | 2 | H | Gain check in the shift guard; label-free calibration only after validation | `results/shift_guard/shift_guard_eval.json` |
| H3 | Recording much longer than a night (headband left on, daytime included) | Total sleep time inflated by daytime naps or wrongly scored wake | Sleep-EDF: 236-minute v2 error from long recordings | 2 | M | Length flag; sleep-window detector before any total is computed | Length-rule analysis; guard flags all 20 Sleep-EDF recordings |
| H4 | Poor signal for much of the night | Estimate based on a fraction of the night, presented as a whole night | On some BOAS nights only about a quarter of epochs pass the quality check | 2 | M | Report the scored fraction with every estimate; withhold below a minimum (to be set from data) | Viewer shows scored fraction; threshold to be validated |
| H5 | Failure the guard does not detect | Wrong estimate shown as valid | The guard catches none of the CNN's large external errors | 2 | M | Do not ship a model whose failures the guard cannot see; prefer v2-type models whose failures it does catch; clinician review of all output | Guard evaluation per model before release |
| H6 | Model confidence misread as reliability | Clinician trusts a confident but wrong night | The CNN's most confident Sleep-EDF epochs were mostly wrong (risk-coverage analysis) | 2 | M | Do not display per-epoch confidence as a reliability measure | Usability review |
| H7 | Wrong recording attached to a child | Another child's sleep used for a treatment decision | Not tested | 3 | L | Pairing of headband to child at the clinic; identifier checks on upload | Software tests; process audit |
| H8 | Timestamps or time zones wrong | Sleep onset shifted relative to medicine timing | Not tested; onsets are used throughout the code | 2 | L | All times stored in UTC with a fixed offset per recording; unit tests | Unit tests |
| H9 | Output read as a diagnosis or dose advice by family | Family changes medicine without the clinician | Not tested | 3 | L | Families see no estimates; intended use limits users to clinicians | Usability study |
| H10 | Software change alters results silently | Clinician compares nights scored by different versions | Frozen models and hashes already used for the pre-registration | 2 | M | Version stamped on every result; frozen-model hashes; regression tests on reference recordings in CI | CI checks (already in place for research numbers) |
| H11 | Skin irritation or discomfort from the headband | Minor skin reaction, child refuses to wear it | Not tested in children | 1 | M | Use a headband with biocompatibility evidence; wear-time and comfort as study outcomes | Paediatric feasibility study |
| H12 | Loss or disclosure of health data | Privacy harm to the child and family | Not applicable yet | 2 | L | Data minimisation, encryption, access control; data protection impact assessment | Security review |

## What this already tells me

- The biggest hazards are statistical, not mechanical: the device change is the dominant risk, and it
  is exactly what the research found. That is why the paired PSG study comes before any clinical use.
- Two controls exist in code today (the shift guard and frozen hashes in CI), but neither is validated
  as a risk control. A control only counts once it is shown to reduce the risk; for the CNN the guard
  does not.
- H5 is the uncomfortable one. If a model's failures cannot be detected, the honest control is not to
  ship that model, however good its in-domain score.

## Next steps

1. A risk management plan: scope, the severity and probability scales, and the criteria for
   acceptable risk.
2. Replace the rough probabilities with measured ones from the paired and paediatric studies.
3. Link each control to a software requirement and a test (IEC 62304, see `standards.md`).
