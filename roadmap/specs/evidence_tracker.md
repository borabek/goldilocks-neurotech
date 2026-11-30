# Spec: living evidence tracker for ADHD medicines and delivery systems

**Status: spec, buildable now, 30 November 2026.**

## Problem

What is known about ADHD medicines and their delivery systems changes month by month: trials register,
recruit, report or stop; regulators approve new formulations; shortages change what is prescribed.
A literature review is out of date when it is published. The NeuroRelease work also showed how easily
two papers can report the same measurement under different titles (the leakage audit found two such
pairs), so a tracker has to check its sources, not just collect them.

## What it does

A small program, run on a schedule, that keeps one table of **evidence items** current and records
every change.

**Sources, in order of trust:**

1. Regulators: MHRA product information, EMA European public assessment reports, FDA approvals.
2. Trial registries: ClinicalTrials.gov (public API) and the ISRCTN registry.
3. Published papers: PubMed, by query, with the DOI as the key.

**Each item records:** drug, formulation and release mechanism, population (age band), status
(registered, recruiting, completed, reported, approved, withdrawn), outcome measures, whether sleep is
measured and how (diary, actigraphy, PSG), the source URL and identifier, the date first seen, and the
date last checked.

**Checks before an item is accepted:**

- Identifier resolves (DOI, NCT or ISRCTN number, regulator page).
- Duplicate detection across sources: the same trial in a registry and a paper becomes one item with
  two sources, not two items.
- Numbers quoted from a source are stored with where they appear, so they can be re-checked, in the
  same spirit as `scripts/verify_claims.py`.

**Changes are logged, never overwritten:** a trial moving from recruiting to completed is a new row in
the change log with the date, so the history of the evidence is kept.

## Output

- A table that can be filtered (drug, formulation, age, sleep measured or not).
- A short weekly digest of what changed.
- One question it should answer on day one: which registered trials of ADHD medicines in children
  measure sleep objectively? That is the gap the paediatric study sits in.

## Out of scope

Judging the quality of evidence or recommending treatments. The tracker shows what exists and what
changed, with sources.

## First version

ClinicalTrials.gov only, ADHD and stimulant medicines in under-18s, items and change log in SQLite,
run weekly, with tests that use saved API responses so they do not depend on the network.
