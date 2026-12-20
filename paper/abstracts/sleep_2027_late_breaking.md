<!-- Generated from sleep_2027_late_breaking.md.in by paper/make_numbers.py. Edit the template, not this file. -->
# SLEEP 2027 late-breaking abstract (window 8 February to 15 March 2027)

Draft of 16 December 2026. Every figure is filled in from the saved results by
`paper/make_numbers.py`, so it cannot drift from the analysis. Late-breaking submissions must carry
data found between December 2026 and March 2027; the arms below were registered and run on 11 and
12 December 2026 and the dates are in `PREREGISTRATION.md`.

**Title.** What the gap between a sleep headband and a clinic is made of: four factors isolated, and
none of them large enough

**Author.** Bora Bayrakci, University of Essex

## Abstract

**Introduction.** Automatic sleep staging trained on a wearable loses accuracy on clinical
recordings. Which part of that loss belongs to the device, to the montage, to the patients and to
the scorers has not been separated with the other factors held fixed.

**Methods.** Four model families were frozen after training on forehead-headband recordings with
simultaneous polysomnography, then evaluated under analysis plans registered publicly before each
dataset was opened. Four factors were isolated in turn, each with the nights, the labels and the
model held constant: the recorder, using nights where a headband and a polysomnograph recorded the
same sleep; the derivation, across the five derivations two sibling cohorts share; the electrode
position, frontal against central; and the population, 25 healthy volunteers
against 55 apnoea patients recorded by one group under one protocol. All intervals
are person-level bootstraps over 10,000 resamples with Holm correction within each arm.

**Results.** Changing only the recorder moved the feature model by -0.010
(-0.081 to 0.048) and the convolutional model by 0.012
(-0.022 to 0.043). The whole spread across five derivations was
0.056 (0.036 to 0.096) for the feature
model, and the best derivation for every headband model in both cohorts was the one closest to its
training montage rather than the one spanning the most cortex. The population cost the convolutional
model 0.132 (0.083 to 0.181) and the feature model
nothing measurable. Against these, the whole drop from headband to clinical recordings was
0.550 and 0.437. Inter-scorer agreement cannot absorb the remainder: the
human ceiling is 0.757 and 0.708 in the two cohorts, on overlapping
intervals, a difference far smaller than the models'; and on
epochs where all five technologists agreed the feature model was still wrong on
46% of them.

**Conclusion.** No isolated factor accounts for more than about a tenth of a kappa, and summed they
account for 18% of the feature model's loss against 74% of the
convolutional model's; the factors move the two model families in different directions. The device, the usual explanation, is the
smallest of them. What remains lies in the recording setting and the scoring rules, which no
currently available dataset separates.
