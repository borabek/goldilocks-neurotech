# Roadmap

**Start with [`PROGRAMME.md`](PROGRAMME.md)**, which holds the whole plan in one place: what is done,
what comes next, which public dataset each clinical arm would use and what blocks it. The files in
this folder are the detail behind it.

What comes after the preprint, written down properly so that each piece can be picked up, criticised
or handed to someone. None of it has started. Nothing here has ethics approval, and nothing here is a
clinical claim.

The order matters. Each step is there because the one before it showed something was missing:

1. **The paper** showed that a forehead sleep model's score on its own headband says little about a
   new recorder. So the next sleep study has to put both devices on the same nights:
   [`paired_psg_study.md`](paired_psg_study.md).
2. **Goldilocks was always meant to cover the day as well as the night.** The day model asks whether
   the same kind of headband can see attention slipping during a simple task. It is the only item a
   student can run at Essex without a clinical partner, so it comes with a full protocol, consent form
   and ethics application draft: [`day_model/`](day_model/).
3. **The use case is children taking ADHD medicine.** Stimulants are known to affect sleep, and
   nobody measures that night by night at home. That study needs a clinician, NHS ethics and both of
   the studies above first: [`adhd_paediatric_protocol.md`](adhd_paediatric_protocol.md).
4. **Before any of it touches care,** the software has to be built as a medical device would be:
   [`regulatory/`](regulatory/) has the intended-use statement, a first ISO 14971 hazard list built
   from the failures in the paper, and where IEC 62304 and ISO 13485 apply.
5. **The drug-delivery side (NeuroRelease)** is further out. [`specs/`](specs/) holds four short specs:
   turning measured sleep and attention into a target release profile, a living tracker of ADHD
   drugs and delivery systems, a nanoparticle screener that waits for a dataset good enough to
   deserve it, and a possible extension to autism.

| Document | Status | Blocked on |
| --- | --- | --- |
| `day_model/protocol.md` | Ready for supervisor review | A supervisor, a headset |
| `day_model/consent_form.md` | Ready for supervisor review | Ethics approval |
| `day_model/ethics_application_draft.md` | Draft of the ERAMS answers | Supervisor sign-off |
| `paired_psg_study.md` | Proposal | A sleep lab partner |
| `adhd_paediatric_protocol.md` | Outline protocol | A clinician, NHS ethics, the two studies above |
| `regulatory/intended_use.md` | First draft | A defined product |
| `regulatory/hazard_analysis.md` | First hazard list | Design decisions |
| `regulatory/standards.md` | Applicability notes | A quality system |
| `specs/release_profile_design.md` | Spec | Data from the paediatric study |
| `specs/evidence_tracker.md` | Spec, buildable now | Time |
| `specs/nanoparticle_screener.md` | Spec | A curated dataset |
| `specs/autism_extension.md` | Scoping note | Literature review, data access |
