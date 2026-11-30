#!/bin/sh
# One command to check this repository from scratch: clone it fresh from GitHub, install the pinned
# requirements into a new virtual environment, run the tests, re-run the claim checker, reproduce the
# v2 result from the frozen weights, and regenerate the paper's main table, comparing every value
# against the committed one.
#
# Nothing here needs the raw recordings: every step runs from the saved features, models and
# predictions in the repository. The CNN scripts and the external re-scoring need the EEG caches and
# requirements_live.txt, so they are not part of this check; CI covers them.
#
# Usage: sh scripts/clean_clone_check.sh [work directory]      (default: a new directory in /tmp)
set -eu
work="${1:-/tmp/goldilocks_clean_check}"
repo="https://github.com/borabek/goldilocks-neurotech"
rm -rf "$work"
mkdir -p "$work"
cd "$work"

echo "== cloning $repo"
git clone -q "$repo" repo
cd repo
echo "commit $(git rev-parse --short HEAD)"

echo "== installing requirements.txt"
python3 -m venv "$work/venv"
"$work/venv/bin/pip" install -q -r requirements.txt

echo "== unit tests"
"$work/venv/bin/python" -m pytest -q

echo "== verify_claims.py (every figure against the saved results, every file against SHA256SUMS.txt)"
"$work/venv/bin/python" scripts/verify_claims.py | tail -6

echo "== reproduce_v2.py (frozen weights, 20 test people)"
"$work/venv/bin/python" src/reproduce_v2.py > "$work/reproduce.json"
tail -1 "$work/reproduce.json" > /dev/null
echo "ok"

echo "== benchmark.py, compared with the committed result"
"$work/venv/bin/python" analysis/benchmark.py > /dev/null
"$work/venv/bin/python" scripts/compare_json.py results/paper/benchmark.json

echo "== files that re-running changed"
git diff --stat | tail -1
echo "(any change should be in the last digit only: floating-point arithmetic is not bit-identical"
echo " across machines. Anything larger is a real difference and needs explaining.)"
