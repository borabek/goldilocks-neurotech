# Compiling the EMBC version

`paper/embc.tex` targets IEEE's `IEEEtran` conference class, which is not installed on the machine
this work is built on. The file therefore carries a fallback: where `IEEEtran.cls` is absent it
compiles with a geometry-matched approximation (US letter, 10pt, two columns of 3.4in with a 0.2in
gutter) so the length can be checked. **That fallback is for measuring only.** What goes to EMBC
must be compiled with the real class.

On Overleaf: new project, upload `embc.tex`, `numbers.tex`, `refs.bib` and the `figures/` folder,
set the compiler to pdfLaTeX, and it will pick up `IEEEtran` from Overleaf's TeX Live.

**Length.** In the fallback it comes to three pages, roughly two and three quarters of content plus
references. EMBC 2027 allows four pages of technical content and a fifth for references, so there is
room, and IEEEtran sets slightly tighter than the approximation. Check the real page count on
Overleaf before submitting; if it runs long, the table duplicates the decomposition figure and is
the first thing to cut.

**What differs from the full paper.** The EMBC version carries the ranking result, the recorder
test, the decomposition and the scorer analysis, and drops the seed-variance section, the
risk-coverage analysis and the failure-case figure. Every figure in it is written by
`paper/make_numbers.py` from the saved results and is checked by `scripts/verify_claims.py`, as in
the other two versions.

**Before submitting.** Confirm the page limit and the clinical-relevance requirement on the EMBC
2027 site; both are taken from the 2027 call as read on 11 December 2026 and are the venue's to
change.
