# Getting the data: what each dataset actually requires

Checked 11 December 2026 against each resource's own documentation. This page exists because the
programme's first draft was wrong about two of them, in opposite directions, and a plan that
misstates its own blockers is not a plan.

## Corrections to the earlier estimate

| Dataset | What the programme said | What is actually required |
| --- | --- | --- |
| Simons Sleep Project | "Blocked on reading the terms and registering. Nothing else." | **Much heavier.** A principal investigator applies, not a student; the institution must have an executed Researcher Distribution Agreement with a named institutional Signing Official; the project needs an IRB approval or exemption document. |
| NCH Sleep DataBank | "Credentialed access: a training course, a data use agreement and a wait." | **Lighter, by the NSRR route.** NSRR grants access per dataset to anyone who completes its web-based Data Access and Use Agreement. NCH is non-commercial use only. The PhysioNet copy is the credentialed one. |

## Simons Sleep Project (the autism arm)

The data is at SFARI Base, dataset DS0000089: Dreem 3 headband EEG, an EmbracePlus smartwatch and
a Withings mattress sensor, over 3,600 nights from 102 autistic children aged 10 to 17 and 98
non-autistic siblings, with whole-exome sequencing and parent diaries.

Access, in the order SFARI's own researcher packet gives it:

1. A SFARI Base account. If the institution is not already registered, registration asks for a
   **Signing Official** with authority to bind the institution in a legal agreement, in the manner
   of a material transfer agreement.
2. The institution's executed **Researcher Distribution Agreement**, and a joinder to it. Where no
   RDA exists, SFARI sends one to the institutional officer for signature once a request is approved.
3. A SFARI Base **project**: title, abstract, and an **IRB approval or exemption document**.
4. A request naming the resource. Data must stay under the approved investigator's control and may
   never be redistributed or made public.

**What this means in practice.** This is not a form an undergraduate submits on their own. It needs
an Essex academic willing to be the principal investigator, the university's research office for the
Signing Official, and an ethics approval or exemption from the Faculty ethics committee for a
secondary analysis of de-identified data. The ethics route is the quick part — secondary analysis of
an existing de-identified dataset is usually an exemption rather than a full application — and the
supervisor is the slow part. Finding one is the real blocker for the autism arm, and it is the same
blocker as the day model's.

**Why it is still worth the trouble.** It is the only public dataset that matches what this project
is about: a forehead-mounted headband, worn at home, unsupervised, over many nights, in children,
with sibling controls. It also carries something no other arm does: **repeated nights within the
same child**, which is the only way to measure whether a staging number is stable enough to track
anything over time.

**One technical note worth having before applying.** The Dreem 3 montage is three frontal electrodes
(FP1, F7, F8) and two occipital (O1, O2). It therefore offers long front-to-back derivations, which
the BOAS headband does not. Arm D is measuring exactly what those long derivations are worth. If
Arm D finds that inter-electrode distance carries much of the external gap, the Simons arm is where
that is checked on a real home headband rather than inside a clinical montage, and the application
should say so.

## NCH Sleep DataBank (the ADHD retrospective)

3,984 paediatric polysomnograms from 3,673 patients recorded at Nationwide Children's Hospital
between 2017 and 2019, with linked clinical observations including diagnoses and medications.

Two routes exist and they are not equivalent:

- **NSRR** (sleepdata.org/datasets/nchsdb): access is per dataset and granted on completion of the
  web-based Data Access and Use Agreement. Non-commercial use only. This is the route to take.
- **PhysioNet**: the credentialed copy, with the training course and the longer wait.

An Essex affiliation and a stated non-commercial research purpose should be enough for the NSRR
route. This one is worth submitting immediately, because it costs an evening and the wait runs in
the background.

## CAP Sleep Database (the RBD arm)

Open access on PhysioNet, no agreement at all. The only obstacle is network: the analysis machine
cannot currently reach physionet.org. Two ways round it, in `roadmap/cap_download.md`.

## BDSP and HAASSA (the Alzheimer arm)

Still at the reading stage, and correctly so. Both are access-controlled and clinical-montage, and
the question is furthest from a forehead headband. Nothing here should be applied for until the
question is sharper than "sleep EEG separates dementia from normal cognition", which is already
published and is not this project's contribution.

## The order to do them in

1. **NSRR DAUA for NCH.** An evening, no supervisor, starts a clock that runs while everything else
   happens.
2. **Find a supervisor.** This unlocks the Simons arm, the day model and the paired PSG study at
   once. It is the single highest-value action on this page and it is not a data task.
3. **Simons Base application**, once a supervisor exists.
4. **BDSP**, only after the question is sharper.
