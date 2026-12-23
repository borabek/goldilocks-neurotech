# v1.2.1 — corrections from a last read before posting the preprint

No model was retrained and no verdict of a registered test changed, except that the wording of D4 is
now recorded as contradicted. What was wrong in v1.2.0:

- **CAP does carry age and sex.** The paper said it did not. The controls average 33 years and the
  RBD patients 71, so the group difference is one of age and disorder together. The gate had closed
  already and no conclusion changes.
- **One seed's row mixed two models.** Seed 20261108 had the headband kappa of the 10-pass model and
  the Sleep-EDF wake recall of the 25-pass one. The five-seed recall range is 0.271, not 0.241. The
  twenty-seed result is the same to two decimals.
- **One training run had been discarded without being mentioned.** Seed 20261201 was retrained so that
  all fifteen added seeds came from one environment. Both headband scores are now given.
- **The CNN's whole drop came from another CNN variant.** The four factors account for 75% of it, not
  74%.
- **"No isolated factor is worth more than a tenth of a kappa" was false.** The population costs the
  CNN 0.132. The text now gives that number.
- **"The best derivation for every headband model" was false** for the gain-corrected v2 in DOD-O. It
  holds for v2 and the CNN.
- **C6.** YASA is not the only model whose REM error grows in the patient group; v2's does too.
- **Figure 2** labelled the recorder comparison with 25 people. It has 20. In Figure 3 the legend
  covered some of the points.
- **The verifier could not fail on retracted claims.** It printed them and exited with success. It now
  fails on everything it reports.

The paper now has its own record as a preprint, doi:10.5281/zenodo.25547979; 10.5281/zenodo.25105386 stays
the DOI of the code. The author is given as Bora Ilban Bayrakci in the paper, `CITATION.cff` and README, with an
ORCID iD, and the paper has a statement on ethics, funding and interests.

New since v1.2.0: a project page (`site/`), the C6 confusion matrices (`results/rbd_arm/c6_confusion.json`), ages and sexes of
the scored CAP records (`results/rbd_arm/demographics.json`), and DOIs in the bibliography.

Details, dated: `PREREGISTRATION.md`, addendum of 23 December 2026.
