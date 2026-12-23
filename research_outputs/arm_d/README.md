# Arm D: what the choice of derivation costs

Registered 11 December 2026 before the signals finished downloading; run once, on both cohorts,
11-12 December 2026. Five derivations, 25 DOD-H nights and 55 DOD-O nights, same labels, same epoch
grid, same frozen models, 10,000 person-level resamples, Holm correction within each cohort and
model. Result file: `results/derivation_arm/derivation_arm.json`.

## Why the arm exists

The decomposition table's largest factor for v2 was also its weakest. Re-scoring DOD-H on a
different pair of frontal electrodes moved v2 by +0.111 [0.051, 0.179], but that comparison was
chosen **after** a montage mismatch forced a channel change, so it was labelled exploratory. This
arm asks the question properly.

## Verdicts against the registered predictions

| | Prediction | Result |
| --- | --- | --- |
| **D1** | The derivation is a larger factor than the population | **Half supported.** For v2 yes, in both cohorts: spread 0.056 [0.036, 0.096] on DOD-H and 0.049 [0.024, 0.095] on DOD-O, both wholly above the population effect of 0.022. For the CNN no: 0.099 [0.073, 0.128] on DOD-H does not clear its population effect of 0.132, and on DOD-O the spread is 0.030. |
| **D2** | The ordering is a property of the derivation, not the cohort | **Supported for the frozen CNN only**, and there completely: it ranks the five derivations identically in both cohorts (Spearman 1.00). v2 0.60, the gain-corrected variant 0.20, YASA 0.00; none of those clears the threshold with five points. |
| **D3** | Score rises with inter-electrode distance | **Contradicted, with the sign reversed.** On DOD-H every model runs the other way (v2 -0.63, gain-corrected -0.79, CNN -0.37, YASA -0.79); on DOD-O it is flat. The long front-to-back derivations are the *worst* for the headband models, not the best. |
| **D4** | The two model families do not agree on the best derivation | **Cannot be scored as registered; contradicted in words.** No interval was computed on the correlation, and five derivations would not make one informative (v2 against CNN: 0.30 on DOD-H, 0.10 on DOD-O). On which derivation is best the two families agree: F3_M2 for v2 and for the CNN, in both cohorts. YASA prefers C3_M2. See `PREREGISTRATION.md`, 23 December 2026. |
| **D5** | Even the best derivation stays below the human ceiling | **Supported for every headband model, and false for YASA.** The best headband result is the CNN's 0.284 [0.253, 0.316] on DOD-H. YASA on C3_M2 reaches 0.723 [0.686, 0.758], above the weakest of the five technologists (0.690). |
| **D6** | Descriptive | Guard verdicts and gain estimates per derivation are in the result file. |

## Mean per-person kappa, by derivation

| Cohort | Model | F3_F4 | F3_M2 | C3_M2 | F3_O1 | F4_O2 |
| --- | --- | --- | --- | --- | --- | --- |
| DOD-H | v2 | 0.201 | **0.249** | 0.210 | 0.193 | 0.199 |
| DOD-H | CNN | 0.231 | **0.284** | 0.185 | 0.228 | 0.214 |
| DOD-H | YASA | 0.712 | 0.686 | **0.723** | 0.663 | 0.660 |
| DOD-O | v2 | 0.170 | **0.220** | 0.216 | 0.197 | 0.197 |
| DOD-O | CNN | 0.139 | **0.150** | 0.119 | 0.139 | 0.127 |
| DOD-O | YASA | 0.603 | 0.644 | **0.676** | 0.647 | 0.649 |

## What it means

**The derivation matters, and less than the exploratory number said.** Across the five derivations
the two cohorts share, the whole spread is 0.03 to 0.10 of a kappa. The exploratory FP-against-F3
comparison put a single contrast at +0.111. Both can be true -- the FP pair is not among these five,
so this arm cannot reproduce that contrast -- but the honest reading is that the derivation is one
factor of roughly the same size as the others, not a uniquely large one. The decomposition's
conclusion is unchanged and if anything stronger: nothing isolated so far comes close to the half
kappa that meeting a new dataset costs.

**The prediction about distance was wrong, and backwards.** The reasoning was that a longer
inter-electrode distance sees more cortex, so the headband models should do better on F3_O1 and
F4_O2. They do worse. F3_M2, a frontal electrode referenced to the mastoid, is the best derivation
for both v2 and the CNN in both cohorts (v2 with the gain correction prefers C3_M2 in DOD-O), and the front-to-back pairs are at the bottom. A plausible
reading is that these models were trained on a short frontal montage and have learned what that
montage's amplitudes and spectra look like, so the derivation closest to training wins regardless of
how much cortex it sees -- but that is an explanation invented after the result, and it is labelled
as one.

**One thing to be careful not to say.** Nothing here is advice about where to put electrodes. F3_O1
and F4_O2 run from the forehead to the back of the head and no forehead headband can record them.
The arm measures what part of the external gap is made of the derivation, not what a product should
do.

## Provenance and comparability

The reference labels come from the dataset authors' evaluation repository pinned at commit
`1e4c142d` (`scripts/fetch_scorers.sh`). That source scores two DOD-H records half an hour longer
than the directory the earlier arms used, which was not kept in this repository. Both are correctly
aligned; the earlier one simply stops earlier. So D1's comparison against the population effect
carries that difference, and the size of it is being measured by re-running the population arm
against the pinned source. See PREREGISTRATION.md, "Arm D scorer provenance".

One DOD-O record in the archive has no scorer file and is excluded, leaving 55, which matches the
cohort as published.
