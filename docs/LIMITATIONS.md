# Limitations

Everything a careful reader should hold against the results, in one place. The paper's Limitations
section is a short version of this.

## What the test can and cannot show

- **Only two clean tests.** Sleep-EDF was inspected during development, so its numbers are not a fresh
  test. DOD-H and HMC were opened only after the pre-registration, with 25 people each. The BOAS test
  people were used for every in-domain number and have been looked at many times.
- **Who was recorded.** The training data and two of the three external datasets come from healthy
  adults. HMC is a clinical sample, but 25 recordings. Nothing here covers children, older adults or
  any sleep disorder in particular.
- **One headband.** Every headband model was trained on a single device. Whether the findings hold for
  other headbands is not tested.
- **What the decomposition can and cannot carry.** The population comparison is healthy volunteers
  against apnoea patients, so it mixes who is recorded with a condition that fragments sleep, and it
  is unpaired, 25 people against 55. The derivation comparison is paired and clean but exploratory:
  it was decided after the two datasets turned out not to share a montage. The factors were each
  measured in a different setting, so they cannot be added, and the table in the paper does not
  claim they can; the point is that each is small. The scorer analysis rests on one dataset's five
  technologists, recruited to score it, who need not represent scoring practice in general.
- **What the PSG channel test does and does not show.** Running the frozen models on BOAS's own PSG
  recordings changes the amplifier, the electrodes and their position with the people, the nights and
  the labels held fixed, and the headband models score as they did on the headband. Both recordings
  were made in the same laboratory on the same night, the reference labels were scored on those PSG
  signals, and 20 people rule out a drop the size of the DOD-H one but not a small one. The test says
  the recorder is not what breaks these models; it does not say which of population, scorers, scoring
  rules, derivation or recording length does, because the external datasets change all of them at once.
- **Rank correlations are imprecise.** Eight frozen models, or 19 with retrained models and extra
  seeds, give wide uncertainty on Kendall's tau, and the person-resampled intervals are shrunk towards
  zero by the same noise. Read the wider test as support for the eight-model result. An earlier
  version of this note said that five of the 19 were seeds of one recipe with nearly identical BOAS
  kappa. Twenty seeds of that recipe later showed BOAS kappa running from 0.669 to 0.740, nine times
  the band those five spanned, so the five were an unusually tight sample and the word
  "indistinguishable" has been withdrawn from the paper. Across the twenty, BOAS kappa does not
  predict Sleep-EDF wake recall at all (Kendall's tau -0.04, interval -0.41 to 0.36).
- **YASA is not a neutral comparison.** It was trained on clinical PSG and the three external datasets
  are clinical-style recordings, so its win there says that training data matching the test domain
  matters. It was the worst model on the headband. It was also run on frontal channels, not the
  central channel it was mainly trained on.

## Labels and references

- **Different scoring rules.** Sleep-EDF uses Rechtschaffen and Kales (stages 3 and 4 merged into N3),
  the others AASM. Scoring teams differ in how they call N1 and the edges of wake.
- **Little N3 in the training data.** BOAS has 3.6% N3, so every headband model under-calls N3 everywhere.
- **The DOD-H human ceiling is not a like-for-like comparison.** Each human scorer is compared with the
  consensus of the other four; models are compared with the consensus of all five.
- **The vendor comparison uses the vendor's mask.** Bitbrain's scorer is compared only on the epochs it
  labels.

## Models and statistics

- **One seed per frozen CNN.** The pre-registered external test used one trained copy of each CNN. Five
  seeds of the plain CNN show that external wake recall can move between 0.10 and 0.37 on Sleep-EDF with
  the seed alone, so any single-seed CNN comparison, the H2 verdict on HMC included, is fragile.
- **Training length mismatch.** The frozen plain CNN was trained for 25 passes and the retrained models
  for 10; this was found late and corrected with a 10-pass baseline, as logged in the pre-registration.
- **The gain statistic is crude.** It responds to montage, population and the amount of wake as well as
  to amplitude, which is why it overshoots on HMC.
- **The H2 thresholds sat either side of the observed values,** which made a mixed verdict likely.
- **DOD-H is band-limited** compared with the other datasets; this was noted before scoring and
  complicates the H2 reading there.
- **The length rule for the sleep-window detector was never really tested.** No test recording falls
  near its 14.4-hour cut-off.
- **Mechanism claims are partial.** Band occlusion shows what the CNN uses, not why headband wake carries
  more 16-30 Hz power; forehead muscle activity is a likely reason that was not measured. Rebuilding the
  input caches bit for bit rules out a stale cache, not a flaw in the preprocessing itself.

## Use

These are research models. Nothing here has been validated for clinical use or for any decision about a
person's care.

## What the claim checker does and does not guarantee

`scripts/verify_claims.py` is quoted in this repository as evidence that no figure in the paper or
the README has drifted from the results. That is true of some figures and much weaker for others,
and the distinction was not made clearly enough until 11 December 2026.

- **Figures tied to a result field cannot be wrong.** In the paper they go through a
  `\val{group}{item}{field}` macro; in the README and the submission abstracts they go through a
  `{{group@item@field}}` placeholder in a `.md.in` template. Both are filled from the result files
  by `paper/make_numbers.py`, so the number printed is the number computed.
- **Every other figure is only matched against the pool of values in the result files**, and that
  pool holds tens of thousands of numbers. The checker now measures what that is worth and reports
  it as `coincidence_rate`: a made-up three-decimal figure in this project's range passes about 96
  times in 100. A loose match therefore proves almost nothing on its own.

This was not hypothetical. Two confidence intervals in the README were a digit away from their
source, and the check passed them because the wrong values happened to appear elsewhere among the
results. They were corrected, and the headline figures in the README are now template-tied. The
figures still matched loosely are the incidental ones: counts, thresholds and figures quoted inside
prose that no result field holds on its own.
