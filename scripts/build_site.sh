#!/bin/sh
# Assemble the project page into a folder: sh scripts/build_site.sh [folder]   (needs pdftocairo)
set -eu
out="${1:-_site}"
mkdir -p "$out/figures" "$out/viewer"
cp site/index.html "$out/"
cp paper/main.pdf "$out/paper.pdf"
cp results/viewer/index.html "$out/viewer/"
for f in fig1_ranking fig5_decomposition fig6_rbd_gate; do
  pdftocairo -svg "paper/figures/$f.pdf" "$out/figures/$f.svg"
done
