"""Run the frozen models on the PSG channels of the same BOAS test nights.

Pre-registered on 30 November 2026 (PREREGISTRATION.md, last addendum), before any PSG signal was
read. The people, the nights, the epoch grid and the expert labels are identical to the BOAS test
result already reported; only the amplifier, the electrodes and their placement change.

Stage 1 reads each test person's PSG EDF, checks it against the SHA-256 in the pinned commit's annex
pointer, and writes the v2 features and the 64 Hz cache for both channel pairs.
Stage 2 scores every input with frozen v2, the frozen plain CNN and YASA, and writes predictions.
Stage 3 computes the paired per-person differences and the pre-registered verdicts.

Usage:
    bash scripts/fetch_boas_psg.sh <directory>        # downloads the PSG EDFs (not in the repository)
    python analysis/boas_psg_channels.py prepare <directory>
    python analysis/boas_psg_channels.py score
    python analysis/boas_psg_channels.py report
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'analysis'))

PIN = 'face09565c4337ddbce7a048c9b02060ad20df45'
RAW = f'https://raw.githubusercontent.com/OpenNeuroDatasets/ds005555/{PIN}'
S3 = 'https://s3.amazonaws.com/openneuro.org/ds005555'
CACHE = Path('/tmp/goldilocks_boas_psg')
OUT = ROOT / 'results/boas_psg'
PAIRS = {'psg_frontal': ['PSG_F3', 'PSG_F4'], 'psg_central': ['PSG_C3', 'PSG_C4']}
YASA_CH = {'psg_frontal': 'PSG_F4', 'psg_central': 'PSG_C4'}
RESAMPLES, SEED = 10_000, 20261130


def test_people():
    hist = json.loads((ROOT / 'results/v2/historical_boas_predictions.json').read_text())
    return sorted(hist, key=lambda s: int(s.split('-')[1]))


def fetch(url, timeout=600):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


# ------------------------------------------------------------------- stage 1: prepare --
def prepare(edf_dir):
    """Read each test person's PSG EDF, check it against the annex hash, and write the model inputs.

    The EDFs are not in the repository. `scripts/fetch_boas_psg.sh` downloads them from OpenNeuro at
    the pinned commit; this stage verifies every file against the SHA-256 in that commit's annex
    pointer before it is used, so the data is the published data whatever route it travelled.
    """
    from pipeline import epoch_features
    import mne
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    edf_dir = Path(edf_dir)
    manifest = []
    for sub in test_people():
        if all((CACHE / f'{sub}_{name}_v2.npz').exists() for name in PAIRS):
            continue
        base = f'{RAW}/{sub}/eeg/{sub}_task-Sleep_acq-psg'
        events = pd.read_csv(f'{base}_events.tsv', sep='\t')
        pointer = fetch(f'{base}_eeg.edf').decode()
        size, digest = pointer.split('SHA256E-s')[1].split('.edf')[0].split('--')[:2]
        edf = next((p for p in [edf_dir / f'{sub}_task-Sleep_acq-psg_eeg.edf',
                                edf_dir / sub / 'eeg' / f'{sub}_task-Sleep_acq-psg_eeg.edf'] if p.exists()), None)
        if edf is None:
            print(json.dumps({'missing': sub}), flush=True)
            continue
        assert edf.stat().st_size == int(size), (sub, edf.stat().st_size, size)
        h = hashlib.sha256()
        with edf.open('rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b''):
                h.update(chunk)
        assert h.hexdigest() == digest, f'{sub}: SHA-256 does not match the OpenNeuro annex pointer'
        raw = mne.io.read_raw_edf(edf, preload=False, verbose='ERROR')
        fs, names = float(raw.info['sfreq']), raw.ch_names
        assert fs == 256, (sub, fs)
        starts = np.rint(events.onset.to_numpy() * fs).astype(int)
        assert np.allclose(events.duration, 30) and np.max(np.abs(starts / fs - events.onset)) < 1 / fs
        assert np.array_equal(events.begsample.to_numpy() - 1, starts)
        assert np.all(starts >= 0) and np.all(starts + int(30 * fs) <= raw.n_times), sub
        y = events.stage_hum.to_numpy().astype('int8')
        onset = events.onset.to_numpy()
        for name, chans in PAIRS.items():
            picks = [names.index(c) for c in chans]
            feats, good, cnn_in = [], [], []
            for i in range(0, len(events), 32):
                ep = np.stack([raw.get_data(picks=picks, start=int(a), stop=int(a + 30 * fs)) * 1e6
                               for a in starts[i:i + 32]])
                good.extend((np.isfinite(ep).all(axis=(1, 2)) & (np.std(ep, axis=-1).min(axis=1) > 1e-6)).tolist())
                feats.append(epoch_features(np.nan_to_num(ep), fs))
                cnn_in.append(resample_poly(np.nan_to_num(ep), up=1, down=4, axis=-1).astype('float16'))
            good = np.array(good)
            np.savez(CACHE / f'{sub}_{name}_v2.npz', X=np.concatenate(feats), good=good, onset=onset, y=y)
            np.savez_compressed(CACHE / f'{sub}_{name}.npz', X=np.concatenate(cnn_in), y=y, good=good, onset=onset)
        first, last = int(starts[0]), int(starts[-1] + 30 * fs)
        np.savez(CACHE / f'{sub}_yasa.npz', fs=fs, first=first,
                 **{c: (raw.get_data(picks=[names.index(c)])[0, first:last] * 1e6).astype('float32')
                    for c in sorted(set(YASA_CH.values()))})
        manifest.append({'subject': sub, 'epochs': int(len(events)), 'psg_channels': names,
                         'good_frontal': int(np.load(CACHE / f'{sub}_psg_frontal_v2.npz')['good'].sum()),
                         'good_central': int(np.load(CACHE / f'{sub}_psg_central_v2.npz')['good'].sum()),
                         'edf_bytes': int(size), 'sha256': digest, 'source': f'{S3}/{sub}/eeg/{edf.name}'})
        del raw
        print(json.dumps(manifest[-1] | {'psg_channels': len(names)}), flush=True)
    if manifest:
        old = json.loads((OUT / 'acquisition.json').read_text()) if (OUT / 'acquisition.json').exists() else []
        seen = {m['subject'] for m in manifest}
        (OUT / 'acquisition.json').write_text(json.dumps(
            sorted([m for m in old if m['subject'] not in seen],
                   key=lambda m: m['subject']) + sorted(manifest, key=lambda m: m['subject']), indent=1))


# --------------------------------------------------------------------- stage 2: score --
def score():
    import joblib
    from ablation_shift import percentile_log_sd, scale_features, v2_predict
    from cnn_challenger import night_probabilities, rebuild_free, robust_scale, CLIP
    from cnn_posthoc import fit_trans_prior
    from external_eval import yasa_stages

    people = test_people()
    frozen = joblib.load(ROOT / 'results/v2/frozen_model.joblib')
    proto = json.loads((ROOT / 'protocol.json').read_text())['records']
    fit = [dict(np.load(ROOT / 'data/features' / f"{r['subject']}.npz")) for r in proto if r['split'] == 'fit']
    ref_q75 = float(np.median([percentile_log_sd(z, 75) for z in fit]))

    import cnn_challenger as cc
    cc.TWOCHANNEL = False
    freeze = json.loads((ROOT / 'results/cnn/cnn_freeze_record.json').read_text())
    params = rebuild_free(ROOT / 'results/cnn/cnn_weights.json')
    weight, temperature = freeze['selected_sequence_weight'], freeze['temperature']
    trans, prior = fit_trans_prior(Path('/mnt/user-data/uploads/goldilocks_cnn_cache'))

    out = {}
    for name in PAIRS:
        target = [dict(np.load(CACHE / f'{sub}_{name}_v2.npz')) for sub in people]
        gain = float(np.exp(ref_q75 - np.median([percentile_log_sd(z, 75) for z in target])))
        preds = {m: {} for m in ['v2', 'v2_gain_q75', 'cnn', 'yasa']}
        for sub, z in zip(people, target):
            preds['v2'][sub] = v2_predict(frozen, z).tolist()
            zz = dict(z)
            zz['X'] = scale_features(z['X'], gain)
            preds['v2_gain_q75'][sub] = v2_predict(frozen, zz).tolist()
            c = np.load(CACHE / f'{sub}_{name}.npz')
            x = c['X'].astype('float32')
            good = c['good'].astype(bool)
            med, mad = robust_scale(x, good)
            x = np.clip((x - med) / mad, -CLIP, CLIP)
            p = night_probabilities(params, x, good, c['onset'].astype(float), trans, prior, weight, temperature)
            preds['cnn'][sub] = p.argmax(axis=1).astype(int).tolist()
            ya = np.load(CACHE / f'{sub}_yasa.npz')
            preds['yasa'][sub] = yasa_stages(ya[YASA_CH[name]].astype('float64'), float(ya['fs']),
                                             YASA_CH[name], len(z['y'])).tolist()
            print(json.dumps({'input': name, 'scored': sub}), flush=True)
        out[name] = {'gain_q75': gain, 'predictions': preds}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'predictions.json').write_text(json.dumps(out))


# -------------------------------------------------------------------- stage 3: report --
def metrics(y, good, pred):
    from sklearn.metrics import cohen_kappa_score, f1_score, recall_score
    m = good & (y < 5) & (pred >= 0)
    return {'kappa': float(cohen_kappa_score(y[m], pred[m])),
            'macro_f1': float(f1_score(y[m], pred[m], labels=list(range(5)), average='macro', zero_division=0)),
            'wake_recall': float(recall_score(y[m], pred[m], labels=[0], average='macro', zero_division=0)),
            'tst_error_minutes': abs(float(np.sum((pred[m] > 0) & (pred[m] < 5)) * .5)
                                     - float(np.sum(y[m] > 0) * .5))}


def paired(diffs, rng):
    d = np.array(diffs, float)
    draws = d[rng.integers(0, len(d), size=(RESAMPLES, len(d)))].mean(axis=1)
    p = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return {'mean': float(d.mean()), 'ci95': [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            'p_two_sided': float(min(1.0, p)), 'people': len(d)}


def holm(pairs):
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(sorted(pairs.items(), key=lambda kv: kv[1])):
        prev = max(prev, min(1.0, (len(pairs) - i) * p))
        out[k] = prev
    return out


def report():
    from shift_check import check
    people = test_people()
    pred = json.loads((OUT / 'predictions.json').read_text())
    hist = json.loads((ROOT / 'results/v2/historical_boas_predictions.json').read_text())
    cnn_boas = json.loads((ROOT / 'results/cnn/cnn_predictions.json').read_text())
    yasa_boas = json.loads((ROOT / 'results/yasa/yasa_predictions.json').read_text())['historical_boas']
    rng = np.random.default_rng(SEED)

    per = {'headband': {}, 'psg_frontal': {}, 'psg_central': {}}
    for sub in people:
        r = hist[sub]
        y, good = np.array(r['reference']), np.array(r['good'], bool)
        per['headband'][sub] = {'v2': metrics(y, good, np.array(r['model'])),
                                'cnn': metrics(y, good, np.array(cnn_boas[sub])),
                                'yasa': metrics(y, good, np.array(yasa_boas[sub]))}
        for name in PAIRS:
            z = np.load(CACHE / f'{sub}_{name}_v2.npz')
            yy, gg = z['y'], z['good'].astype(bool)
            assert np.array_equal(yy, y), sub
            per[name][sub] = {m: metrics(yy, gg, np.array(pred[name]['predictions'][m][sub]))
                              for m in ['v2', 'v2_gain_q75', 'cnn', 'yasa']}

    # Robustness: the headband's quality check keeps fewer epochs than the PSG's on some nights, so
    # the primary comparison is not epoch-for-epoch. Repeat it on the epochs good in both inputs.
    matched = {'headband': {}, 'psg_frontal': {}}
    for sub in people:
        r = hist[sub]
        y = np.array(r['reference'])
        both = np.array(r['good'], bool) & np.load(CACHE / f'{sub}_psg_frontal_v2.npz')['good'].astype(bool)
        matched['headband'][sub] = {'v2': metrics(y, both, np.array(r['model'])),
                                    'cnn': metrics(y, both, np.array(cnn_boas[sub])),
                                    'yasa': metrics(y, both, np.array(yasa_boas[sub]))}
        matched['psg_frontal'][sub] = {m: metrics(y, both, np.array(pred['psg_frontal']['predictions'][m][sub]))
                                       for m in ['v2', 'cnn', 'yasa']}
    matched_change = {m: paired([matched['psg_frontal'][s][m]['kappa'] - matched['headband'][s][m]['kappa']
                                 for s in people], rng) for m in ['v2', 'cnn', 'yasa']}
    matched_epochs = {'shared_epochs': int(sum(
        (np.array(hist[s]['good'], bool) & np.load(CACHE / f'{s}_psg_frontal_v2.npz')['good'].astype(bool)).sum()
        for s in people)),
        'means': {k: {m: float(np.mean([matched[k][s][m]['kappa'] for s in people])) for m in matched[k][people[0]]}
                  for k in matched},
        'paired_kappa_change': matched_change}

    means = {k: {m: {s: float(np.mean([per[k][sub][m][s] for sub in people]))
                     for s in ['kappa', 'macro_f1', 'wake_recall', 'tst_error_minutes']}
                 for m in per[k][people[0]]} for k in per}

    primary, raw_p = {}, {}
    for m in ['v2', 'cnn']:
        primary[m] = paired([per['psg_frontal'][s][m]['kappa'] - per['headband'][s][m]['kappa'] for s in people], rng)
        raw_p[m] = primary[m]['p_two_sided']
    corrected = holm(raw_p)
    for m in primary:
        primary[m]['p_holm'] = corrected[m]
    yasa_change = paired([per['psg_frontal'][s]['yasa']['kappa'] - per['headband'][s]['yasa']['kappa']
                          for s in people], rng)
    placement = {m: paired([per['psg_central'][s][m]['kappa'] - per['psg_frontal'][s][m]['kappa'] for s in people], rng)
                 for m in ['v2', 'cnn', 'yasa']}
    calibration = paired([per['psg_frontal'][s]['v2_gain_q75']['kappa'] - per['psg_frontal'][s]['v2']['kappa']
                          for s in people], rng)

    env = json.loads((ROOT / 'results/shift_guard/envelope.json').read_text())
    guard = {}
    for name in PAIRS:
        rows = [check(np.load(CACHE / f'{sub}_{name}_v2.npz'), env) | {'recording': sub} for sub in people]
        guard[name] = {'flags_fired': {f: int(sum(r['flags'][f] for r in rows)) for f in rows[0]['flags']},
                       'recordings': rows}

    half_dodh = {'v2': 0.275, 'cnn': 0.216}
    verdicts = {
        'P1_both_drop': {m: ('supported' if primary[m]['ci95'][1] < 0 else 'not supported') for m in primary},
        'P2_drop_at_least_half_of_dodh': {m: ('supported' if -primary[m]['mean'] >= half_dodh[m] else 'not supported')
                                          for m in primary},
        'P3_yasa_does_not_drop': 'supported' if yasa_change['ci95'][0] > -0.05 else 'not supported',
        'P4_guard_fires': ('supported' if guard['psg_frontal']['flags_fired']['amplitude'] >= 15 else 'not supported'),
    }
    result = {'status': 'CONFIRMATORY for the four pre-registered predictions; the PSG signals were '
                        'unopened, the PSG labels were already this project\'s reference',
              'people': people, 'resamples': RESAMPLES, 'seed': SEED,
              'means': means, 'primary_paired_kappa_change': primary, 'yasa_paired_kappa_change': yasa_change,
              'placement_central_minus_frontal': placement, 'gain_calibration_change': calibration,
              'gains_q75': {k: pred[k]['gain_q75'] for k in PAIRS}, 'guard': guard,
              'matched_epochs_check': matched_epochs,
              'verdicts': verdicts, 'per_person': per}
    (OUT / 'boas_psg_result.json').write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ['matched_epochs_check', 'primary_paired_kappa_change', 'yasa_paired_kappa_change',
                                             'placement_central_minus_frontal', 'gain_calibration_change',
                                             'gains_q75', 'verdicts']}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(sys.argv[2])
    else:
        {'score': score, 'report': report}[sys.argv[1]]()
