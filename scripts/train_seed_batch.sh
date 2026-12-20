#!/bin/sh
# Train further replicate seeds of the plain CNN, one recipe, one changed thing: the seed.
#
# The paper's main warning — that the training seed moves external wake recall further than most
# design choices — rests on five seeds. Five shows the effect is there; it does not measure it.
# This script adds more, and is resumable: a seed whose results directory already exists is
# skipped, so it can be stopped and started again.
#
# Usage:  sh scripts/train_seed_batch.sh <boas-cache-dir> [seed ...]
#
# With no seeds given it trains the fifteen that take the published set from five to twenty.
# One seed takes about ten minutes on two cores and proportionally less on more; the whole set is
# a few hours, so run it where the machine stays awake.
set -eu
cache="${1:?usage: sh scripts/train_seed_batch.sh <boas-cache-dir> [seed ...]}"
shift || true
if [ "$#" -gt 0 ]; then
  seeds="$*"
else
  seeds="20261201 20261202 20261203 20261204 20261205 20261206 20261207 20261208 \
         20261209 20261210 20261211 20261212 20261213 20261214 20261215"
fi

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export JAX_PLATFORMS=cpu

# Check the cache before training rather than fifteen minutes into it. A wrong path used to fail
# only when the first missing night was reached, which wasted a run and read like a code fault.
cache_problem=$(python3 scripts/check_night_cache.py "$cache") || true
if [ -n "$cache_problem" ]; then
  echo "cache check failed: $cache_problem" >&2
  echo "the BOAS night cache holds files named sub-<n>.npz; pass the directory holding them" >&2
  exit 1
fi

for s in $seeds; do
  # A directory is not a finished seed: a crashed run leaves an empty one behind, and checking
  # only for the directory would skip that seed for good. Look for a result file in it.
  if [ -n "$(find "results/cnn_seed$s" -name '*.json' -print -quit 2>/dev/null)" ]; then
    echo "== seed $s already trained, skipping"
    continue
  fi
  rm -rf "results/cnn_seed$s" 2>/dev/null || true
  echo "== seed $s  ($(date +%H:%M:%S))"
  python src/cnn_challenger.py "$cache" 10 "--seed=$s"
done
echo "== done; trained seeds:"
ls -d results/cnn_seed* | sed 's|results/||'
