"""Fetch the CAP Sleep Database records Arm C needs and compact them to the project's npz format.

CAP is open access on PhysioNet. Two groups are taken: the RBD recordings and the healthy sleepers,
by the record-name prefixes the database publishes. Nothing is selected by looking at a signal.

The script works in two modes so it can run wherever the data is reachable:

    python scripts/fetch_cap.py list                      # record names and sizes, no download
    python scripts/fetch_cap.py fetch  [outdir]           # download, then compact
    python scripts/fetch_cap.py compact <edfdir> [outdir] # compact files already on disk

Compact output matches the other external datasets: one npz per record with `signals` (channels by
samples, 250 Hz), `channels`, `fs`, plus `hypnogram` from the annotation file and `meta` with the
montage actually found, the start time and whatever demographics the headers carry.
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

BASE = 'https://physionet.org/files/capslpdb/1.0.0/'
GROUPS = {'rbd': re.compile(r'^rbd\d+$'), 'control': re.compile(r'^n\d+$')}
TARGET_FS = 250

# Frontal bipolar derivations, best first: the first two are the nearest analogue to the forehead
# headband this project's models were trained on. Names in CAP vary in case and separator.
PREFERRED = ['FP2-F4', 'FP1-F3', 'F4-C4', 'F3-C3', 'F4-T4', 'F3-T3']


def norm(name):
    return re.sub(r'[\s_]', '', str(name)).upper().replace('–', '-')


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={'User-Agent': 'goldilocks-cap-fetch'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def record_names():
    """The RBD and control record names, read from the database's own RECORDS file."""
    names = [ln.strip() for ln in get(BASE + 'RECORDS').decode().splitlines() if ln.strip()]
    names = [n[:-4] if n.endswith('.edf') else n for n in names]
    out = {g: sorted(n for n in names if pat.match(n)) for g, pat in GROUPS.items()}
    return out, names


def demographics(header_text):
    """Age and sex out of an annotation header, if it carries them. Never inferred."""
    meta = {}
    for key, pat in (('age', r'age\s*[:=]\s*(\d{1,3})'), ('sex', r'(?:sex|gender)\s*[:=]\s*([mfMF])')):
        m = re.search(pat, header_text, re.I)
        if m:
            meta[key] = int(m.group(1)) if key == 'age' else m.group(1).upper()
    return meta


def pick_channels(available):
    """The frontal bipolar derivation to score, and every candidate seen. None if the record has none."""
    table = {norm(c): c for c in available}
    for want in PREFERRED:
        if want in table:
            return table[want], sorted(table)
    return None, sorted(table)


def compact_one(edf, txt, outdir):
    import mne
    from rk_mapping import hypnogram, parse_annotations

    raw = mne.io.read_raw_edf(edf, preload=False, verbose='ERROR')
    chosen, seen = pick_channels(raw.ch_names)
    if chosen is None:
        return {'record': edf.stem, 'skipped': 'no frontal bipolar derivation', 'channels': seen}

    raw.pick([chosen]).load_data(verbose='ERROR')
    fs = float(raw.info['sfreq'])
    sig = raw.get_data()[0] * 1e6                       # mne returns volts; the project works in uV
    if abs(fs - TARGET_FS) > 1e-6:
        up, down = (TARGET_FS, int(round(fs))) if float(fs).is_integer() else (TARGET_FS * 2, int(round(fs * 2)))
        g = np.gcd(up, down)
        sig = resample_poly(np.nan_to_num(sig), up=up // g, down=down // g)

    start = raw.info.get('meas_date')
    start_s = (start.hour * 3600 + start.minute * 60 + start.second) if start else 0
    n = int(sig.shape[0] // (TARGET_FS * 30))
    text = txt.read_text(errors='replace')
    hyp = hypnogram(parse_annotations(text), start_s, n)

    meta = {'record': edf.stem, 'group': next(g for g, p in GROUPS.items() if p.match(edf.stem)),
            'derivation': chosen, 'channels_available': seen, 'original_fs': fs,
            'start_seconds': start_s, 'start_known': start is not None, 'epochs': n,
            'scored_epochs': int(sum(s >= 0 for s in hyp)), **demographics(text[:2000])}
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f'{edf.stem}.npz', signals=sig[None, :n * TARGET_FS * 30].astype('float32'),
                        channels=np.array([chosen]), fs=np.float64(TARGET_FS),
                        hypnogram=np.array(hyp, dtype='int8'), meta=json.dumps(meta))
    return meta


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'list'
    if mode == 'list':
        groups, every = record_names()
        print(json.dumps({'total_records': len(every),
                          **{g: {'n': len(v), 'records': v} for g, v in groups.items()}}, indent=2))
        return
    if mode == 'fetch':
        outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'data/external_cap'
        raw_dir = outdir / 'raw'
        raw_dir.mkdir(parents=True, exist_ok=True)
        groups, _ = record_names()
        for rec in [r for v in groups.values() for r in v]:
            for ext in ('.edf', '.txt'):
                dest = raw_dir / f'{rec}{ext}'
                if dest.exists():
                    continue
                print(json.dumps({'downloading': dest.name}), flush=True)
                dest.write_bytes(get(BASE + rec + ext, timeout=900))
        edfdir = raw_dir
    else:
        edfdir = Path(sys.argv[2])
        outdir = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / 'data/external_cap'

    report = []
    for edf in sorted(Path(edfdir).glob('*.edf')):
        if not any(p.match(edf.stem) for p in GROUPS.values()):
            continue
        txt = edf.with_suffix('.txt')
        if not txt.exists():
            report.append({'record': edf.stem, 'skipped': 'no annotation file'})
            continue
        report.append(compact_one(edf, txt, Path(outdir) / 'compact'))
        print(json.dumps(report[-1]), flush=True)
    (Path(outdir) / 'inventory.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
