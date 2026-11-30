# Where the standards apply

**Notes, 30 November 2026.** What each standard would mean for Goldilocks if it became a medical device
with the intended purpose in `intended_use.md`, and what in the repository already points in the
right direction. None of this makes the current code compliant with anything.

## ISO 13485:2016, quality management

**What it is.** The quality management system a medical device manufacturer runs: document control,
design controls, supplier control, complaints, corrective and preventive action, management review.
It applies to the organisation, not to one product.

**When it applies.** Once there is a company or institution placing the device on the market, or a
clinical investigation that needs design controls. A student project does not have one, and should not
pretend to.

**What exists today.** Habits that would carry over: every result regenerated from code and checked
against saved files (`scripts/verify_claims.py`, CI), frozen models with hashes, a deviations log in
`PREREGISTRATION.md`, and dated write-ups. These look like design history, but they are not a quality
system.

## IEC 62304:2006 + A1:2015, software life cycle

**What it is.** The life-cycle process for medical device software: development planning,
requirements, architecture, detailed design, implementation, verification, release, maintenance, risk
management and configuration management, with the rigour scaled by a software safety class:
A (no injury possible), B (non-serious injury possible), C (death or serious injury possible).

**Likely class.** B. A wrong estimate could lead to an unnecessary or wrong change in medicine timing
that the clinician does not catch, which is a non-serious injury in most cases. Class C would apply if
the software ever recommended doses, which the intended purpose rules out. The class is set from the
hazard analysis, after controls outside the software (such as clinician review) are taken into account.

**What exists today, and the gaps.**

| 62304 activity | Today | Gap |
| --- | --- | --- |
| Software development plan | Day-by-day research plans | A real plan with deliverables and reviews |
| Requirements | Implicit in code and the paper | Written requirements, each linked to a hazard control and a test |
| Architecture | Folder layout (`docs/LAYOUT.md`) | Documented architecture with software items and their safety class |
| Unit verification | 30 unit tests, CI on every push | Coverage tied to requirements; tests for the guard's thresholds |
| Integration and system testing | Re-scoring the external test in CI | System tests on reference recordings with expected outputs |
| Configuration management | Git, tags, frozen hashes | Formal release process and change control |
| SOUP (third-party software) | Pinned `requirements.txt` | A SOUP list with versions, intended use and known anomalies (NumPy, SciPy, scikit-learn, MNE, JAX, YASA) |
| Problem resolution | Deviations log | A problem-report process feeding risk management |

## ISO 14971:2019, risk management

See `hazard_analysis.md`. It runs across the whole life cycle and feeds IEC 62304's safety class and
requirements. ISO/TR 24971 is the guidance on applying it.

## Others that would apply

- **IEC 82304-1** (health software product safety), for the software as a standalone product.
- **IEC 60601-1** (basic safety of medical electrical equipment) and **IEC 60601-2-26** (particular
  requirements for electroencephalographs), if a headband were built or modified rather than bought as
  a device that already meets them. The home use setting would also bring in **IEC 60601-1-11**.
- **ISO 10993** (biological evaluation) for skin contact, normally covered by the headband maker.
- **IEC 62366-1** (usability engineering), because two hazards (H6, H9) are about misreading the output.
- **UK GDPR and the Data Protection Act 2018**, with a data protection impact assessment, for health
  data about children.

## The honest order of work

1. Keep the research software clearly labelled as research, as now.
2. Do the paired PSG study and the paediatric feasibility study, which measure the risks that matter.
3. Only with a clinical partner and an organisation behind it: a quality system, a software
   development plan under IEC 62304, and a risk management file under ISO 14971, built from the
   start rather than retrofitted.
