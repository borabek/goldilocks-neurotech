# Reproducing the results

There are three levels, from "two minutes on any laptop" to "download the raw recordings and retrain".
Run everything from the repository root.

## 1. From the repository alone (about two minutes, no downloads)

This is what the GitHub Actions workflow (`.github/workflows/checks.yml`) runs on every push.

```
pip install -r requirements.txt
python -m pytest -q                                   # unit tests
python scripts/verify_claims.py                       # every figure in the paper, README, model cards and
                                                      # slides against the saved results; every file against SHA256SUMS.txt
python analysis/benchmark.py                          # the paper's main table and ranking test, from saved predictions
python paper/make_numbers.py && python paper/make_figures.py
python src/external_eval.py score                     # re-score the pre-registered external test
python analysis/prereg_v2_holm.py                     # multiple-testing correction for the retrained CNNs
python scripts/compare_json.py results/paper/benchmark.json   # compare a regenerated file with the committed one
```

Every one of these regenerates a committed file. `scripts/compare_json.py` reports any value that moved
by more than 1e-9.

## 2. v2 from its saved weights (a few minutes)

```
python src/reproduce_v2.py
```

Runs the v2 tests and re-evaluates the frozen model on BOAS and Sleep-EDF from the feature files in
`data/features/`. On the same machine, repeated runs agree to about the 15th decimal place; the last
digit of some floats can differ between runs, and it did so before the repository was reorganised too.

## 3. From the raw recordings (hours, several GB)

Downloads:

```
node scripts/acquire.mjs                              # BOAS headband nights from OpenNeuro, checksum-verified
python scripts/fetch_external_data.py sleepedf-eval   # the 20 Sleep-EDF evaluation recordings
python scripts/fetch_external_data.py sleepedf-dev    # Sleep-EDF development recordings (detector tuning)
python scripts/fetch_external_data.py hmc             # the 25 HMC recordings in data/external_hmc/selection.json
python scripts/fetch_dodh_compact.py                  # DOD-H from Zenodo, compacted on the fly
python scripts/compact_hmc.py && python scripts/compact_sleepedf_dev.py
```

64 Hz epoch caches for the CNN (`src/build_epoch_cache.py verify` checks a rebuilt file against a cached
one bit for bit):

```
python src/build_epoch_cache.py boas <BOAS root> <out dir>
python src/build_epoch_cache.py sleepedf <folder with SC4*-PSG.edf> <out dir>
```

Then, for example:

```
python src/cnn_challenger.py <BOAS cache> 10 --seed=20261111        # one CNN, about 12-15 minutes on 2 CPU cores
python src/external_eval.py predict dodh <compact> <scorers> <BOAS cache>
python src/external_eval.py predict hmc <compact> <BOAS cache>
python analysis/ranking_extended.py --boas-cache B --ext-cache E --new-cache N
```

Each analysis script's docstring gives its exact command line and says which caches it needs.

## Pinned versions and checksums

- Python 3.13; `requirements.txt` for everything except the CNN, `requirements_live.txt` adds JAX and YASA.
- `SHA256SUMS.txt` holds the hash of every tracked file; `verify_claims.py` checks them.
- `preregistration_hashes.json` holds the hashes of the files frozen by the pre-registration (tag
  `prereg-v1`); CI checks they have not changed.
- Bootstrap resampling uses seed 20261126 throughout; CNN training seeds are in each `cnn_freeze_record.json`.

## What cannot be rerun from here

- The Yousfan et al. workbook behind `neurorelease/exposure_model/` is CC BY-NC 4.0 and is not included.
  Download it from the publisher (supporting file `mp3c00880_si_003.xlsx`) into `data/external_yousfan/`;
  its MD5 should be `fdd98a50447d9fd21288b0c2ca653601`.
- The vendor's own scorer is not available; its labels come with BOAS and are read from there.
