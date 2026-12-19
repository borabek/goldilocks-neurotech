# Posting the preprint

Everything needed is in this folder. The package builds on its own, with no `.bib`: arXiv uses the
committed `main.bbl`, which is how it wants bibliographies.

- `goldilocks-arxiv.tar.gz` — upload this. It holds `main.tex`, `numbers.tex`, `table1.tex`,
  `main.bbl` and the five figures. Last tested build: 10 pages, no errors, no undefined references.
- `abstract.txt` — the abstract as plain text, macros expanded, for the submission form.

## What to put in the form

**Title**
The recorder is not what breaks it: a pre-registered test of forehead-EEG sleep staging on unseen
datasets

**Authors** Bora Bayrakci (University of Essex)

**Abstract** paste `abstract.txt`.

**Primary category** `eess.SP` (signal processing). **Cross-list** `q-bio.NC` and `cs.LG`.
Signal processing is the better primary: the paper is about what a measurement does when the
recording setup changes, and eess.SP reviewers see that kind of work most often.

**Comments field**
`10 pages, 5 figures. Pre-registrations, code, frozen models and a script that checks every figure
in the paper against the saved results: https://github.com/borabek/goldilocks-neurotech. Archived
at doi:10.5281/zenodo.25140621`

**Licence** CC BY 4.0, which matches the repository and lets the work be reused with attribution.

**MSC/ACM** leave blank.

## The one thing that can hold this up

A first-time submitter to an archive may need an endorsement from an existing arXiv author.
arXiv grants it automatically to submitters it recognises as being at an academic institution, so
**register with the Essex address, not a personal one**. If it still asks, the request is one email
and a six-character code back from any Essex academic who has posted to eess.SP or q-bio.

## After it is live

Add the arXiv identifier to `README.md.in` (not `README.md`, which is generated), to `CITATION.cff`
as a second identifier, and to the paper's availability note. Then the submission calendar in
`roadmap/submissions.md` can cite it: every venue on that list wants a preprint link.
