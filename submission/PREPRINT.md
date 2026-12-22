# Where to post the preprint

**The plan is Zenodo.** Status checked 22 December 2026. Preprint servers change; check before
relying on any line here.

## TechRxiv — closed

TechRxiv's own notice, posted 6 March 2026, says it is preparing a transition to a new platform and
that submissions are temporarily closed. Published content stays up and its DOIs resolve, but
nothing new can be posted, and no IEEE source gives a reopening date. Wiley's Authorea is in the
same state after its May 2026 migration. Do not plan around either.

## Zenodo — open, no gatekeeper, and already in use here

Zenodo's upload types include Publication → Preprint, and every published upload gets a DOI. There
is no moderation queue and no endorsement. The repository is already archived there, so the paper
would sit beside its own code under the same account.

Upload `paper/main.pdf`, resource type Preprint, title and abstract from below, and link the
software archive (10.5281/zenodo.25508365) as a related identifier. This is the fastest certain
route to a citable preprint DOI.

## arXiv — not part of this plan

arXiv needs an endorsement for a first submission to a category, and chasing one over the
Christmas break was not worth the uncertainty. It is dropped from this round. The route stays open
if it is ever wanted: arXiv accepts work already posted elsewhere, so the Zenodo preprint does not
close it, one endorsement for the primary category is enough, and cross-lists are added afterwards
from the user page. Codes issued in December 2026, which may or may not still be valid later:
eess.SP `7UHJSH`, cs.LG `JCGJJA`, q-bio.NC `HSPGJM`.

## OSF Preprints — open, with a caveat worth checking

OSF Preprints accepts all research areas, moderates before posting and issues a DOI, indexed in
Google Scholar, OpenAlex and Europe PMC. Note that in September 2026 the Center for Open Science
announced it would stop accepting code and data submissions, with existing ones going read-only in
early 2027. That announcement concerned code and data rather than preprints, but check the current
state of the preprint service before choosing it.

## The form, wherever it is posted

**Title** The recorder is not what breaks it: a pre-registered test of forehead-EEG sleep staging
on unseen datasets

**Author** Bora Bayrakci, University of Essex. Sole author.

**Abstract** `submission/abstract.txt` (1900 characters, macros expanded).

**Keywords** sleep staging; EEG; wearable; distribution shift; pre-registration; domain
generalisation

**Funding** None. **Conflicts** None; the BOAS dataset is published by Bitbrain and the author has
no relationship with the company.

**Data and code** <https://github.com/borabek/goldilocks-neurotech>, archived at
<https://doi.org/10.5281/zenodo.25508365>.

**Licence** CC BY 4.0 unless there is a reason to choose otherwise.

Once a preprint DOI exists, add it to `CITATION.cff` and to the paper's data-and-code section, then
rebuild the PDF and the package.
