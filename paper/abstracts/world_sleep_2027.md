<!-- Generated from world_sleep_2027.md.in by paper/make_numbers.py. Edit the template, not this file. -->
# World Sleep 2027, fast-track abstract (deadline 20 January 2027)

Draft of 11 December 2026. Every figure below is filled in from the saved results by
`paper/make_numbers.py`, not typed by hand, so it cannot drift from the analysis. The length limit
has not been confirmed on the submission site; this draft is about 300 words and will be trimmed to
whatever the form allows.

**Title.** Held-out people do not predict a new dataset: a pre-registered test of forehead-EEG sleep
staging

**Author.** Bora Ilban Bayrakci, University of Essex

## Abstract

**Introduction.** Automatic sleep staging from reduced-montage wearables is usually validated on
held-out participants from the same device and recording setup. Whether that protocol selects a
model that performs on recordings it has never seen has not been tested directly.

**Methods.** A gradient-boosted feature model, with and without a label-free amplitude correction, and
a convolutional network were trained on forehead-headband recordings and frozen; YASA 0.7.0, trained on
polysomnography, was the comparator. Hypotheses, thresholds and analysis code were committed and hashed
before the labels of two of the three external datasets were opened; the third had been seen during
development. All intervals are
person-level bootstraps over 10,000 resamples.

**Results.** Rank correlation between performance on held-out headband participants and performance
on the external datasets was -0.43, -0.14 and 0.07. Scoring
the same nights from their simultaneous polysomnography, with identical participants, labels and
epoch grid, moved the feature model by -0.010 (95% CI -0.081 to
0.048) and the convolutional model by 0.012 (-0.022 to
0.043), while YASA gained 0.072 (0.028 to
0.121). Three of four pre-registered predictions were contradicted. Summed with that recorder effect as magnitudes, the population (25 healthy volunteers against 55 apnoea patients),
electrode position and derivation accounted for 18% of the feature model's total
drop but 75% of the convolutional model's. On epochs where
all five technologists agreed, the feature model was still wrong on 46% of them and the
convolutional model on 34%, so reference noise does not explain the gap.

**Conclusion.** Validation on held-out participants from the same recording setup does not predict
transfer, and the recording device is not the cause. An external, pre-registered result should be
the default for wearable staging.
