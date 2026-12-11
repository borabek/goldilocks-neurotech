"""Arm C of the pre-registration: REM sleep behaviour disorder and healthy sleepers in CAP.

Written and pushed before any CAP file was downloaded. The frozen models only, through the same
code path the other external datasets use. CAP carries one frontal bipolar derivation per record,
so the two-channel input is that channel twice, which is exactly the per-channel-and-average path
the CNN already uses elsewhere and leaves v2's features unchanged.

Usage:
    python analysis/rbd_arm.py predict <cap compact dir> <boas cache>
    python analysis/rbd_arm.py report
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'src', ROOT / 'analysis'):
    sys.path.insert(0, str(p))

OUT = ROOT / 'results/rbd_arm'
CACHE = Path('/tmp/goldilocks_rbd')
MODELS = ['v2', 'v2_gain_q75', 'cnn', 'yasa']
STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
RESAMPLES, SEED = 10_000, 20261211
GATE = {'rem_recall': 0.60, 'kappa': 0.50}      # fixed in PREREGISTRATION.md, Arm C


def epochs(path):
    """A CAP compact file to the 256 Hz v2 input, the 64 Hz CNN input, the mask and the labels."""
    from external_eval import quality
    z = np.load(path, allow_pickle=False)
    sig, fs = z['signals'].astype('float64'), float(z['fs'])
    assert fs == 250, (path, fs)
    n = sig.shape[1] // 7500
    one = sig[:, :n * 7500].reshape(1, n, 7500).transpose(1, 0, 2)
    ep = np.concatenate([one, one], axis=1)      # the single derivation, scored as both channels
    return {'v2': resample_poly(np.nan_to_num(ep), up=128, down=125, axis=-1),
            'cnn': resample_poly(np.nan_to_num(ep), up=32, down=125, axis=-1),
            'good': quality(ep), 'n': n, 'raw': sig,
            'y': z['hypnogram'][:n].astype('int8'), 'meta': json.loads(str(z['meta']))}


def trans_prior(boas_cache):
    """The CNN's smoother needs the fitting people's label statistics.

    They are a fixed function of those labels and are committed as
    results/live/transition_prior.json, written by the same fit_trans_prior this would call. When
    the BOAS cache is on the machine the statistics are recomputed from it; when it is not, the
    saved copy is used and the choice is recorded in the arm's output, because an analysis should
    say which of the two it ran on.
    """
    from pathlib import Path as _P
    if boas_cache and any(_P(boas_cache).glob('*.npz')):
        from cnn_posthoc import fit_trans_prior
        return (*fit_trans_prior(boas_cache), 'recomputed from the BOAS cache')
    from live_inference import load_trans_prior
    return (*load_trans_prior(), 'results/live/transition_prior.json')


def predict(compact_dir, boas_cache):
    import joblib
    import cnn_challenger as cc
    from pipeline import epoch_features
    from ablation_shift import percentile_log_sd, scale_features, v2_predict
    from cnn_challenger import night_probabilities, rebuild_free, robust_scale, CLIP
    from external_eval import yasa_stages
    from shift_check import check as guard_check

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    frozen = joblib.load(ROOT / 'results/v2/frozen_model.joblib')
    proto = json.loads((ROOT / 'protocol.json').read_text())['records']
    fit = [dict(np.load(ROOT / 'data/features' / f"{r['subject']}.npz")) for r in proto if r['split'] == 'fit']
    ref_q75 = float(np.median([percentile_log_sd(z, 75) for z in fit]))
    freeze = json.loads((ROOT / 'results/cnn/cnn_freeze_record.json').read_text())
    params = rebuild_free(ROOT / 'results/cnn/cnn_weights.json')
    trans, prior, prior_source = trans_prior(boas_cache)
    cc.TWOCHANNEL = False

    files = sorted(Path(compact_dir).glob('*.npz'))
    records = []
    for f in files:
        rec = f.stem
        records.append(rec)
        if (OUT / f'{rec}.json').exists():
            continue
        e = epochs(f)
        assert len(e['y']) == e['n'], (rec, len(e['y']), e['n'])
        np.savez(CACHE / f'{rec}_v2.npz', X=epoch_features(e['v2'], 256), good=e['good'],
                 onset=np.arange(e['n']) * 30.0)
        np.savez_compressed(CACHE / f'{rec}.npz', X=e['cnn'].astype('float16'), y=e['y'],
                            good=e['good'], onset=np.arange(e['n']) * 30.0)
        np.savez(CACHE / f'{rec}_yasa.npz', signal=e['raw'][0, :e['n'] * 7500].astype('float32'),
                 fs=250.0, channel=e['meta']['derivation'])
        (CACHE / f'{rec}_meta.json').write_text(json.dumps(e['meta']))
        print(json.dumps({'prepared': rec, 'group': e['meta']['group'], 'epochs': e['n']}), flush=True)
        del e

    # The gain correction is label-free and calibrated per dataset, as everywhere else in this project.
    target = {rec: dict(np.load(CACHE / f'{rec}_v2.npz')) for rec in records}
    gain = float(np.exp(ref_q75 - np.median([percentile_log_sd(z, 75) for z in target.values()])))
    for rec in records:
        if (OUT / f'{rec}.json').exists():
            continue
        z = target[rec]
        preds = {'v2': v2_predict(frozen, z).tolist()}
        zz = dict(z)
        zz['X'] = scale_features(z['X'], gain)
        preds['v2_gain_q75'] = v2_predict(frozen, zz).tolist()
        c = np.load(CACHE / f'{rec}.npz')
        x, g = c['X'].astype('float32'), c['good'].astype(bool)
        med, mad = robust_scale(x, g)
        x = np.clip((x - med) / mad, -CLIP, CLIP)
        p = night_probabilities(params, x, g, c['onset'].astype(float), trans, prior,
                                freeze['selected_sequence_weight'], freeze['temperature'])
        preds['cnn'] = p.argmax(axis=1).astype(int).tolist()
        ya = np.load(CACHE / f'{rec}_yasa.npz')
        preds['yasa'] = yasa_stages(ya['signal'].astype('float64'), float(ya['fs']),
                                    str(ya['channel']), len(z['good'])).tolist()
        meta = json.loads((CACHE / f'{rec}_meta.json').read_text())
        (OUT / f'{rec}.json').write_text(json.dumps(
            {'record': rec, 'group': meta['group'], 'meta': meta, 'predictions': preds,
             'reference': c['y'].tolist(), 'good': z['good'].astype(int).tolist(),
             'gain_q75': gain, 'guard': guard_check(z),
             'transition_prior': prior_source}))
        print(json.dumps({'scored': rec, 'group': meta['group']}), flush=True)


def per_record():
    rows = []
    for f in sorted(OUT.glob('*.json')):
        if f.name in ('summary.json', 'inventory.json'):
            continue
        d = json.loads(f.read_text())
        y = np.array(d['reference'])
        keep = (y >= 0) & np.array(d['good'], dtype=bool)
        if keep.sum() < 60:                      # under half an hour of scored, clean signal
            rows.append({'record': d['record'], 'group': d['group'], 'excluded': 'too few epochs'})
            continue
        r = {'record': d['record'], 'group': d['group'], 'epochs': int(keep.sum()),
             'guard': d['guard'], 'age': d['meta'].get('age'), 'sex': d['meta'].get('sex'),
             'derivation': d['meta']['derivation']}
        for m in MODELS:
            p = np.array(d['predictions'][m])[keep]
            t = y[keep]
            r[m] = {'kappa': float(cohen_kappa_score(t, p, labels=range(5))),
                    'macro_f1': float(f1_score(t, p, labels=range(5), average='macro', zero_division=0)),
                    'wake_recall': float(recall_score(t, p, labels=[0], average='macro', zero_division=0)),
                    'rem_recall': float(recall_score(t, p, labels=[4], average='macro', zero_division=0)),
                    'confusion': confusion_matrix(t, p, labels=range(5)).tolist()}
        rows.append(r)
    return rows


def boot(values, rng):
    v = np.asarray(values, dtype=float)
    draws = v[rng.integers(0, len(v), size=(RESAMPLES, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def two_sample(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    draws = (a[rng.integers(0, len(a), size=(RESAMPLES, len(a)))].mean(axis=1)
             - b[rng.integers(0, len(b), size=(RESAMPLES, len(b)))].mean(axis=1))
    return {'difference': float(a.mean() - b.mean()),
            'lo': float(np.percentile(draws, 2.5)), 'hi': float(np.percentile(draws, 97.5)),
            'p_two_sided': float(2 * min((draws <= 0).mean(), (draws >= 0).mean()))}


def report():
    rng = np.random.default_rng(SEED)
    rows = [r for r in per_record() if 'excluded' not in r]
    excluded = [r for r in per_record() if 'excluded' in r]
    groups = {g: [r for r in rows if r['group'] == g] for g in ('control', 'rbd')}
    summary = {'seed': SEED, 'resamples': RESAMPLES, 'gate': GATE,
               'counts': {g: len(v) for g, v in groups.items()},
               'excluded': excluded, 'per_record': rows, 'by_group': {}, 'tests': {}}

    for g, rs in groups.items():
        if not rs:
            continue
        ages = [r['age'] for r in rs if r.get('age') is not None]
        summary['by_group'][g] = {'n': len(rs),
                                  'age': {'n_known': len(ages),
                                          'mean': float(np.mean(ages)) if ages else None},
                                  'guard': {k: sum(bool(r['guard']['flags'][k]) for r in rs)
                                            for k in ('long', 'amplitude', 'beta')},
                                  **{m: {k: boot([r[m][k] for r in rs], rng)
                                         for k in ('kappa', 'macro_f1', 'wake_recall', 'rem_recall')}
                                     for m in MODELS}}

    # The gate: does the measurement hold in the healthy sleepers at all?
    ctrl = summary['by_group'].get('control', {})
    passed = [m for m in ('v2', 'v2_gain_q75', 'cnn')
              if ctrl and ctrl[m]['rem_recall'][0] >= GATE['rem_recall'] and ctrl[m]['kappa'][0] >= GATE['kappa']]
    summary['gate_result'] = {'models_passing': passed, 'held': bool(passed)}

    if groups['rbd'] and groups['control']:
        for m in MODELS:
            summary['tests'][f'C3_{m}'] = two_sample([r[m]['kappa'] for r in groups['rbd']],
                                                     [r[m]['kappa'] for r in groups['control']], rng)
        a = summary['by_group']['rbd']['age']['mean']
        b = summary['by_group']['control']['age']['mean']
        summary['age_gap'] = None if a is None or b is None else round(a - b, 1)
        summary['c3_readable'] = bool(passed) and summary['age_gap'] is not None and abs(summary['age_gap']) <= 10

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({'counts': summary['counts'], 'gate': summary['gate_result'],
                      'age_gap': summary.get('age_gap')}, indent=1))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'predict':
        predict(sys.argv[2], sys.argv[3])
    elif mode == 'report':
        report()
    else:
        raise SystemExit(__doc__)
