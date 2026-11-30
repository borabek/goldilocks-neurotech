# Spec: release-profile design

**Status: spec only, 30 November 2026.** Depends on data from the paediatric study, which does not
exist. Nothing here is dosing advice, and nothing here should ever be shown to a family.

## The idea

A stimulant tablet is designed to release the drug over time in a particular shape: some immediately,
some hours later. That shape is chosen for a typical child's school day. The original Goldilocks pitch
asked a different question: if you could measure, for many children, when during the day attention
fails and how late medicine in the blood starts to cost sleep, what release shape would a formulation
team aim for? The output is a **target profile** for formulation scientists, not a recommendation for
any child.

## Inputs

| Input | Source | Exists? |
| --- | --- | --- |
| Attention-lapse rate by time of day, on and off medicine | Day model, then paediatric study | No |
| Sleep onset latency and total sleep time against time of last dose | Paediatric study (diary plus headband) | No |
| Plasma concentration over time for existing formulations | Published pharmacokinetic studies and product information | Yes, to be curated |
| Uncertainty of each of the above | Person-level bootstrap, as in the preprint | Method exists |

## Output

A target concentration window over the day (a band, not a line), with:

- the hours in which concentration should be inside the window to cover the measured attention
  failures;
- the time after which concentration should be below a threshold to leave sleep onset unaffected,
  estimated from the sleep-latency data;
- the uncertainty on both, and the number of children the estimate rests on.

Then a comparison of existing release profiles against that band: where each one under-covers the
afternoon or over-runs into the evening. Formulation routes that could produce a given shape (pulsatile
tablets, in-situ forming hydrogels, nanocarriers) are listed as directions for formulation teams, not
evaluated here.

## What would make it wrong

- Population averages hide the children for whom the timing matters most; the output must show the
  spread between children, not just the mean.
- The sleep effect may be driven by rebound as the drug wears off rather than by concentration at
  bedtime; the model has to allow both.
- Observational data cannot show that changing the profile would change sleep. Any profile this
  produces is a hypothesis for a trial, which would be run by others.

## First buildable piece

A small, sourced table of published plasma-concentration curves for licensed methylphenidate and
amphetamine formulations, digitised with the source and figure number for each point, held out by
source in any model, exactly as the NeuroRelease exposure model was. This can be built now and is
useful on its own.
