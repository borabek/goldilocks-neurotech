# Ethics application draft (University of Essex, ERAMS)

**Draft answers, prepared 30 November 2026 for discussion with a supervisor. Not submitted.**

At Essex, applications go through ERAMS (https://erams.essex.ac.uk). A student application is routed
first to the supervisor, who confirms they have read and approved the proposal and the application,
then to the departmental Ethics Officer. Low-risk research of the kinds listed in Annex B can be
approved by the Ethics Officer; anything else goes to an Ethics Sub-Committee, and higher-risk research
to the University Ethics Committee. Recording physiological signals is not obviously an Annex B
category, so I expect this to go to the Sub-Committee and have planned for its meeting deadlines.
Approval cannot be retrospective: no one is recorded until it is granted.

Before submitting: complete the University's Moodle course on research involving human participants,
and agree a supervisor.

The headings below follow the information ERAMS asks for. Wording will be adjusted to the live form.

---

## Project details

**Title.** Can a forehead EEG headband detect moments of lost attention?

**Applicant.** Bora Bayrakci, undergraduate, School of Computer Science and Electronic Engineering.

**Supervisor.** To be confirmed. The supervisor monitors the conduct of the study: meets the applicant
before recruitment starts, after the first three sessions, and at the end of data collection.

**Proposed dates.** Start no earlier than the approval date. Data collection over about six weeks;
analysis and write-up over the following two months.

**Funding.** None. Equipment: one consumer EEG headband, either borrowed from the department or bought
by the applicant. Participant payment: to be agreed with the supervisor and the department.

**Previous applications.** None. Related work: the applicant's preprint on forehead EEG sleep staging,
which used only public, already-anonymised datasets and needed no ethics review.

## Summary of the project (lay language)

Attention slips during dull tasks. This study tests whether a simple headband that records the brain's
electrical activity through the forehead can tell, a few seconds ahead, when a slip is about to happen.
Thirty adult volunteers each do a one-hour session: they wear the headband while pressing a key for
numbers on a screen, except the number 3. A computer model is then trained on some volunteers and
tested on others. The result tells us whether the idea is worth pursuing in a larger study.

## Methods

See `protocol.md`, sections 3 to 6. In short: single one-hour session; consumer dry-electrode forehead
EEG; the Sustained Attention to Response Task with thought probes; three questionnaire items; analysis
with leave-one-person-out validation and person-level bootstrap intervals, with hypotheses and code
fixed in a public repository before data collection.

## Participants and recruitment

- 30 adults aged 18 or over, from University of Essex students and staff.
- Recruited by posters on campus and an email to student mailing lists, with the department's
  permission. The poster and email point to the information sheet.
- Excluded: epilepsy or history of seizures, a skin condition on the forehead, medicine known to affect
  alertness, and anyone the applicant teaches or marks.
- No children, no one who lacks capacity to consent, and no recruitment through the NHS.

## Consent

Written consent on the form in `consent_form.md`, after the participant has had the information sheet
for at least 24 hours. The applicant goes through the sheet in person before the session and answers
questions. Optional consent is asked separately for public data sharing.

## Risks and how they are managed

| Risk | Likelihood | Management |
| --- | --- | --- |
| Discomfort from the headband | Low | Soft band, adjustable; participant can loosen or remove it at any time |
| Skin irritation | Very low | Dry electrodes, no gel; electrodes cleaned with alcohol wipes between participants; exclusion of skin conditions |
| Seizure | Not expected | No flashing or rapidly changing stimuli; people with epilepsy excluded |
| Boredom, fatigue | Expected, mild | Breaks between blocks; can stop at any time |
| Participant reads meaning into their data | Low | No individual feedback given, and the information sheet says why |
| Incidental finding | Not possible in practice | A consumer forehead headband with an unvalidated model cannot support any health finding; no one inspects the EEG clinically, and the information sheet says no feedback is given |
| Loss of personal data | Low | Only the consent form identifies anyone; stored separately; link destroyed after two weeks |

Risks to the researcher: lone working in a campus room during the day only, with the supervisor told
of each session time.

## Data management

- Data collected: EEG, task events, three questionnaire items. No names in the data.
- Pseudonymised during the two-week withdrawal window, anonymous afterwards.
- Stored on University-managed storage. No data on personal devices or personal cloud accounts.
- Retention as the University's research data policy requires.
- Sharing: anonymous data only, and only for participants who gave optional consent.
- The University of Essex is the data controller; lawful basis to be stated as the University
  specifies for student research.

## Dissemination

A research report, a public code repository, and possibly a preprint and a workshop paper. No
participant will be identifiable.

## Attachments to upload

1. `protocol.md` (as a PDF)
2. Participant information sheet and consent form (`consent_form.md`, as a PDF)
3. Recruitment poster and email text (to be written once the supervisor has reviewed the above)
4. Short description of the headband, with the manufacturer's safety information

## References

- University of Essex, Applying for University ethical approval:
  https://www.essex.ac.uk/student/research-governance/applying-for-university-ethical-approval
- University of Essex, University ethics review process:
  https://www.essex.ac.uk/student/research-governance/university-ethics-review-process
- University of Essex, Administrative Structure for Ethics Review, Annex B (low-risk research)
