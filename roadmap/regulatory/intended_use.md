# Intended use

**First draft, 30 November 2026.** Written by a student, not a regulatory professional. Its purpose is
to fix what the software is and is not for, because under UK and EU law whether software is a medical
device, and how it is classified, turns on the intended purpose the manufacturer states.

## Today: research software, not a medical device

The code in this repository is research software. It is not intended for diagnosis, monitoring,
treatment or any other medical purpose, it makes no claim about anyone's health, and it must not be
used to make decisions about anyone's care. That statement appears in the README, the model cards and
the viewer, and it is the reason the software can be published at all without a conformity assessment.

Anything that changes this (a clinician using the output, a claim in marketing, a feature that tells a
user something about their sleep or their medicine) changes the intended purpose, and the rest of this
folder starts to apply.

## The intended purpose it might one day have

Written down now so that the risk analysis and the studies are aimed at a specific claim, not a vague
one. Each part limits what the device may claim.

> **Goldilocks** is software that estimates sleep stages and total sleep time from a forehead EEG
> headband worn at home, and attention lapses from the same headband during a short task. It is
> intended to give the clinician responsible for a child aged 8 to 12 who is being treated with a
> stimulant medicine for ADHD a night-by-night record of sleep timing and duration, as **additional
> information alongside** the clinical assessment and the family's report. It does not diagnose ADHD
> or any sleep disorder, does not recommend a dose or a medicine, and its output is to be reviewed by
> the clinician before any use. It is intended for use only with the headband models and recording
> conditions it has been validated on, and it withholds its estimates for recordings outside those
> conditions.

| Element | Draft answer |
| --- | --- |
| Medical purpose | Monitoring (sleep and attention during treatment) |
| Disease or condition | ADHD treated with stimulant medicine |
| Patient population | Children aged 8 to 12 under specialist care |
| Intended user | The treating clinician; families see nothing that could change treatment without the clinician |
| Use environment | Home recording, clinical review |
| Hardware | Named, validated headband models only |
| What it must not do | Diagnose, recommend doses, or show estimates from unvalidated devices or conditions |

The last line is not decoration. The preprint shows that a model which looks best on its own headband
can fail on another device, so "only on validated devices, and withhold otherwise" is part of the
intended purpose itself, implemented by the shift guard.

## How this would likely be classified

This needs a regulatory professional, and the rules are changing, so this is only a first look.

- **Great Britain.** Devices are regulated under the UK Medical Devices Regulations 2002, which are
  still mostly based on the old EU directives. The MHRA published draft amending regulations in May
  2026 that move classification closer to the EU MDR; the software-specific provisions were reported
  to be held back pending other work. The classification must be checked against whatever is in force
  when it matters.
- **European Union.** Under the EU MDR, Rule 11 places software that provides information used to
  take decisions with diagnostic or therapeutic purposes in class IIa or higher, and software intended
  to monitor physiological processes in class IIa. This intended purpose would likely be at least
  class IIa.
- **United States, for comparison.** Automated sleep staging software from EEG has been cleared by the
  FDA as a class II device under 21 CFR 882.1400 (product code OLZ), with the condition that all output
  is subject to verification by a qualified user.

## References

- UK Medical Devices Regulations 2002 (SI 2002/618): https://www.legislation.gov.uk/uksi/2002/618/contents/made
- MHRA, Crafting an intended purpose in the context of software as a medical device:
  https://www.gov.uk/government/publications/crafting-an-intended-purpose-in-the-context-of-software-as-a-medical-device-samd
- FDA product classification, OLZ:
  https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpcd/classification.cfm?id=OLZ
