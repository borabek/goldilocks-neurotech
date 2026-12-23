# v1.2.2 — wording corrected after a full reread of the posted paper

No result, figure or number changed. Every hand-typed number in the paper was compared with its result
file and they
matched after rounding (one bound given as 0.001 is 0.0011 and now reads "about"). These sentences did not match the results they described:

- **"Apnoea costs the two models that were not trained on a headband."** Wrong: the two are the CNN, which
  was trained on the headband, and YASA, which was not.
- **"The derivation is the only factor measured in both cohorts."** The electrode position was too.
- **"Every number in the paper is written into the text by a script."** The headline numbers are. The rest
  were typed, and have now each been compared with their file.
- **The gain correction on the PSG input "matches the HMC reading".** It does not: on HMC it clearly hurt.
- **The sleep-window detector made night recordings "slightly worse".** By 2 to 26 minutes, which for the
  CNN on BOAS more than doubles the error.
- **"Every headband-trained model under-calls N3 everywhere, BOAS included."** Outside BOAS, yes, heavily. On
  BOAS v2 misses part of it but does not call it less often than the scorers.
- **The recorder test's intervals admit "a few hundredths" of a kappa.** Up to about 0.08 for v2.

Also: the recording gate's cost on DOD-H is stated, the verdicts of the population arm are in the appendix,
the README's correction banner no longer says that the numbers below it are the uncorrected ones, and the
paper gives the DOI that leads to its latest version.
