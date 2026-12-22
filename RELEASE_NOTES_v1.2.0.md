# v1.2.0 — a fifth arm, a withdrawn word, and a verifier that argues back

This release adds one pre-registered arm, retracts one claim and one word, and
hardens the machinery that catches both kinds of error. Every number in the paper
is still generated from a result file; nothing here is typed by hand.

## New evidence

**Arm C: REM sleep behaviour disorder (CAP Sleep Database).** Registered behind a
gate: the models had to stage the 9 healthy controls competently before anything
about the 21 RBD recordings would be read. The gate closed — v2 reached kappa
0.304 [0.196, 0.416] on the controls, the CNN 0.108 [0.076, 0.155], against a
threshold of 0.50 — so the arm makes **no claim about the disorder**. It is
reported in full anyway, because a closed gate is a result. YASA, which was not
gated, reached 0.704 [0.642, 0.774].

Two departures were logged before any CAP signal was scored: 7 of 38 records have
no frontal bipolar derivation and were excluded (all controls), and `rbd10` and
`rbd11` are byte-identical over 6,435,000 samples, so `rbd11` was dropped.

**Twenty training seeds, up from five.** Fifteen more plain CNNs, fixed as a block
before the first was trained and all reported. The pre-registered rule was written
over five seeds and holds as written. Over twenty it would not: headband kappa runs
0.669 to 0.740, nine times the band the five spanned.

- The word *indistinguishable* is **withdrawn**. These networks differ on the
  headband too.
- What replaces it is stronger: across the twenty, headband kappa does not predict
  Sleep-EDF wake recall (Kendall's tau −0.04, interval −0.41 to 0.36). The seed with
  the lowest headband kappa has the highest external wake recall. This is the
  paper's ranking result with everything fixed but the seed.

**The frozen feature model under a newer library.** v2 re-run from the committed
BOAS features under scikit-learn 1.9.1 reproduces its committed predictions exactly:
0 of 18,612 epochs differ across 20 people.

## Corrections carried through

The retracted additivity claim (the four factors account for 18% of v2's drop but
74% of the CNN's, not "at most a fifth" of both) reached ten places: the preprint
abstract, the workshop and EMBC versions, two conference abstracts, the viewer, a
figure caption and two research notes. All corrected. Four human-ceiling sentences
that asserted a fall the next sentence disclaimed were reworded to the overlapping
intervals they actually rest on.

Found by reading the paper cold: the introduction promised three contributions and
delivered six; a section opened with "two more factors … both pre-registered" and
contained three, one exploratory.

## Machinery

- `verify_claims.py` now scans **all 64 prose files** for retired claims, not a
  hand-listed 7; fails when a tracked file has no manifest entry; and refuses any
  outward file that quotes the five-seed range without the twenty.
- `scripts/make_abstract_txt.py` generates the plain-text abstract from the paper's
  own and **exits non-zero rather than write one over arXiv's 1920-character cap**.
  The abstract had been 2436 characters and would have been rejected at the form.
- Clean-clone reproduction added to CI on pushes to main.
- `requirements.lock` was a freeze of the authoring machine: 179 packages, including
  Flask, mediapipe, opencv and playwright, none of which this project imports. It is
  regenerated in a clean environment holding only the two requirements files, and is
  now 51 packages, checked by running the tests and reproducing v2 under exactly those
  versions. YASA is pinned at 0.7.0, which earlier arms had recorded nowhere.

## Paper

12 pages, six figures. The decomposition table, which had been running 43pt past
its column since it was written, is now a full-width float. No overfull boxes.
