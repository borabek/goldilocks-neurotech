# Getting the CAP Sleep Database onto the analysis machine

Arm C is pre-registered and its code is written and tested. The only thing missing is the data, and
the only thing in the way is that physionet.org is not on this session's network allowlist, so every
request from the analysis machine is refused before it reaches PhysioNet.

Nothing here is a research decision. Either route gives the same files.

## Route 1, one setting change (preferred)

On claude.ai, Settings, Capabilities, add to the allowed domains:

    physionet.org
    www.medrxiv.org

The second is for posting the preprint later and costs nothing to add now. Then the whole arm runs
unattended:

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
