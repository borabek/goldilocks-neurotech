#!/bin/sh
# Download the PSG recordings of the 20 BOAS test people from OpenNeuro (ds005555, pinned commit
# face0956), for analysis/boas_psg_channels.py. About 3 GB. The headband recordings come from
# scripts/acquire.mjs; only the PSG side is downloaded here.
#
# Usage: sh scripts/fetch_boas_psg.sh [directory]        (default: data/boas)
#
# analysis/boas_psg_channels.py checks every file against the SHA-256 in the pinned commit's annex
# pointer before using it, so a partial or altered download is caught there.
set -eu
dir="${1:-data/boas}"
base="https://s3.amazonaws.com/openneuro.org/ds005555"
for s in 1 6 7 9 19 20 30 34 37 49 50 52 63 70 87 88 101 102 118 122; do
  f="$dir/sub-$s/eeg/sub-${s}_task-Sleep_acq-psg_eeg.edf"
  if [ -s "$f" ]; then
    echo "have sub-$s"
    continue
  fi
  mkdir -p "$dir/sub-$s/eeg"
  echo "fetching sub-$s"
  curl -fL --retry 3 -o "$f" "$base/sub-$s/eeg/sub-${s}_task-Sleep_acq-psg_eeg.edf"
done
ls "$dir"/sub-*/eeg/*acq-psg_eeg.edf | wc -l
