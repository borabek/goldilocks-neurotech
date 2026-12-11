#!/usr/bin/env bash
# The five scorers' hypnograms for DOD-H and DOD-O, from the dataset authors' own evaluation
# repository, pinned to a commit so the reference labels are reproducible.
#
# The earlier arms of this project used a scorers directory that was not kept in this repository,
# and for two DOD-H records it ended 60 epochs before this one does. See PREREGISTRATION.md,
# "Arm D scorer provenance". From here on every arm reads the labels from this pinned source.
set -euo pipefail
COMMIT=1e4c142d84634b60898845243b01b81d7eb4acec
DEST=${1:-_ext/dreem-learning-evaluation}
if [ ! -d "$DEST/.git" ]; then
  git clone -q https://github.com/Dreem-Organization/dreem-learning-evaluation.git "$DEST"
fi
git -C "$DEST" fetch -q origin "$COMMIT" 2>/dev/null || git -C "$DEST" fetch -q origin
git -C "$DEST" checkout -q "$COMMIT"
echo "scorers at $DEST/scorers, pinned to $COMMIT"
ls "$DEST/scorers" 
