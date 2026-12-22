# Posting the preprint on TechRxiv

TechRxiv needs no endorsement, unlike arXiv. Everything below is ready; nothing here has to be
written on the night.

- **Upload** `paper/main.pdf` (12 pages). TechRxiv takes the PDF itself, not the LaTeX source, so
  the `goldilocks-arxiv.tar.gz` in this folder is for arXiv in January and is not used here.
- Preprints are typically posted within about four business days of submission, and each one gets
  its own DOI.
- A posted preprint cannot be deleted. A withdrawal stays online, marked withdrawn. Submit the
  version you mean to stand behind.

## The form, field by field

**Title**
The recorder is not what breaks it: a pre-registered test of forehead-EEG sleep staging on unseen
datasets

**Author** Bora Bayrakci, University of Essex. Sole author; there are no co-authors to notify.

**Abstract** paste `submission/abstract.txt` (1900 characters, macros already expanded).

**Keywords** sleep staging; EEG; wearable; distribution shift; pre-registration; domain
generalisation

**Subject area** Biomedical engineering, or signal processing if the form asks for a second.

**Funding** None.

**Conflicts of interest** None. The BOAS dataset is published by Bitbrain; the author has no
relationship with the company and used only its public release.

**Data and code availability** Everything is public:
<https://github.com/borabek/goldilocks-neurotech>, archived at
<https://doi.org/10.5281/zenodo.25508365> (release v1.2.0). The pre-registration, every saved
prediction and a one-command reproduction script are in the repository. Raw recordings are
downloaded from their original sources by scripts there; none is redistributed.

**Licence** CC BY 4.0 unless there is a reason to pick otherwise. It is the least restrictive of
the usual options and does not prevent later journal submission.

## After it is posted

Add the TechRxiv DOI to `CITATION.cff` and to the paper's "Data and code availability" section, in
the same way the Zenodo DOI is recorded there, then rebuild the PDF and the package. Posting here
does not rule out arXiv later; arXiv accepts work already posted elsewhere, and the endorsement for
eess.SP (code 7UHJSH) or cs.LG (code JCGJJA) can be chased in January without a deadline over it.
