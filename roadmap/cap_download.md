# Getting the CAP Sleep Database onto the analysis machine

> **Done, 20 December 2026.** The arm has run; see `research_outputs/arm_c/`. The notes below are
> kept because they are what the download actually needed, and because the same routes apply to
> anyone reproducing it. One addition from doing it: PhysioNet redirects every file to
> `physionet-open.s3.amazonaws.com`, so a network allowlist needs both hosts, not just
> `physionet.org`. The 38 recordings are about 13.6 GB of EDF; `scripts/fetch_cap.py fetch`
> downloads them all before compacting, so on a machine with less than ~15 GB free, fetch and
> compact one record at a time and delete each raw file as you go.

Arm C is pre-registered and its code is written and tested. The only thing missing is the data. On
a machine whose network reaches PhysioNet the arm runs on its own; where outbound requests to
physionet.org are blocked, the files have to be brought in by hand.

Nothing here is a research decision. Either route gives the same files.

## Route 1, on a machine that can reach PhysioNet

    python scripts/fetch_cap.py list      # confirm the record names and counts first
    python scripts/fetch_cap.py fetch     # download and compact, about 4 GB
    python analysis/rbd_arm.py predict data/external_cap/compact data/boas_cache
    python analysis/rbd_arm.py report

## Route 2, download on your own machine

In a terminal on your own computer, in a folder with about 5 GB free:

    mkdir -p cap && cd cap
    curl -fsSL https://physionet.org/files/capslpdb/1.0.0/RECORDS -o RECORDS
    grep -E '^(rbd[0-9]+|n[0-9]+)(\.edf)?$' RECORDS | sed 's/\.edf$//' | while read r; do
      for ext in edf txt; do
        [ -s "$r.$ext" ] || curl -fL --retry 5 -o "$r.$ext" \
          "https://physionet.org/files/capslpdb/1.0.0/$r.$ext"
      done
    done
    ls *.edf | wc -l     # expect 38: 22 RBD and 16 healthy sleepers

Then the folder is staged across and compacted with:

    python scripts/fetch_cap.py compact <that folder>

## What to check before scoring, whichever route

`scripts/fetch_cap.py list` prints the record names and counts straight from the database's own
RECORDS file. The pre-registration says 22 RBD and 16 controls, taken from the published
description. **If the real counts differ, that difference is logged in PREREGISTRATION.md as a
deviation before anything is scored**, not quietly absorbed. The same holds for any record whose
montage carries no frontal bipolar derivation: it is counted and excluded, not substituted.
