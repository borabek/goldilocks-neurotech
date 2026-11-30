# Spec: nanoparticle screener

**Status: deliberately parked, 30 November 2026.** Waits for a dataset that can support it.

## Where the idea came from

The first hackathon idea (NeuroBridge) was a model that screens nanoparticle designs for how well
they deliver a drug to the brain. The exposure-model work in `neurorelease/exposure_model/` tested the
premise on the best public corpus available (Yousfan et al., 2024: 402 usable rows from 157 source
studies) and the premise did not hold. Held out by whole source study, formulation descriptors on
their own were barely better than predicting the mean, and adding them to measured blood exposure made
predictions worse. The one apparent win, against a route-specific baseline, did not survive the
leakage audit.

So a screener built on today's public data would be a model of which lab did the experiment, not of
the particle. This spec says what a dataset would need before the screener is worth building.

## What the dataset needs

| Requirement | Why | Today |
| --- | --- | --- |
| Many formulations measured **within the same study protocol** | Between-study offsets swamp formulation effects; within-study comparisons cancel them | Few studies compare more than a handful of formulations |
| Standard descriptors measured the same way (size by the same method, zeta potential, surface chemistry, drug loading) | Descriptors measured differently across labs are not the same variable | Mixed methods, often missing |
| Brain and blood exposure as full time courses, not single AUCs | AUC hides when the drug arrives, which matters for a release profile | Mostly AUC or single time points |
| The drug classes of interest, including ADHD medicines | No ADHD drug appears in the current corpus | 0 rows |
| Raw values with units and sampling times, not only figures | One corpus record had to be quarantined because its units could not be reconciled with the source table | Values often read off figures |

## How it would be judged

The same way the exposure model was, and nothing less:

- validation grouped by source study, never by row;
- a leakage audit of the grouping itself, with detectors proved able to fire on injected violations
  before the real data is touched;
- comparison against a boring baseline (a route or class ratio), with a bootstrap interval on the
  difference; a screener that cannot beat that baseline is not a screener.

## Decision

Do not build it until a dataset meeting the table above exists. If one appears, the exposure-model
code in `neurorelease/exposure_model/` is the starting point: the grouped validation and the leakage
audit transfer unchanged.
