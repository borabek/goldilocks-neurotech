"""Arm A of the stage 0 pre-registration: the population, with the recorder and the lab held fixed.

DOD-H (25 healthy volunteers) and DOD-O (55 apnoea patients) were recorded by the same group with
the same device and scored by five technologists under the same protocol. They do not, however,
share a montage: DOD-O carries no Fp derivations. So both cohorts are scored here on the two frontal
derivations they do share, F3_F4 and F3_M2, which means re-scoring DOD-H on channels its published
result did not use. That deviation and this channel choice were written into PREREGISTRATION.md
before any signal was scored.

The frozen models only: v2, v2 with the label-free q75 gain correction, the frozen plain CNN and
YASA 0.7.0, through the same code path `src/external_eval.py` uses.

Usage:
    python analysis/population_arm.py predict <scorers dir> <boas cache>
    python analysis/population_arm.py report
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'analysis'))

# OUTDIR lets the arm be re-run against a different reference source without touching the
# published results, so the two can be compared rather than one quietly replacing the other.
OUT = ROOT / os.environ.get('OUTDIR', 'results/population_arm')
CACHE = Path(os.environ.get('POPCACHE', '/tmp/goldilocks_population'))
COMPACT = {'dodh': ROOT / 'data/external_dodh/compact_common',
           'dodo': ROOT / 'data/external_dodo/compact'}
PAIR = ['F3_F4', 'F3_M2']          # the frontal derivations common to both cohorts
CENTRAL = 'C3_M2'                  # the one central derivation common to both
MODELS = ['v2', 'v2_gain_q75', 'cnn', 'yasa']
RESAMPLES, SEED = 10_000, 20261210


def reference(scorers_dir, cohort, record):
    """The DOD consensus and the epoch window it covers, by external_eval's rule."""
    from external_eval import DOD_LIGHTS_OFF, DOD_LIGHTS_ON, UNSCORED, consensus, rank_scorers
    base = Path(scorers_dir) / cohort
    hyps = {d.name: np.array(json.loads((d / f'{record}.json').read_text()))
            for d in sorted(base.iterdir()) if (d / f'{record}.json').exists()}
    assert len(hyps) == 5, (record, len(hyps))
    assert len({len(h) for h in hyps.values()}) == 1, record
    lo = max(int(np.where(h >= 0)[0][0]) for h in hyps.values())
    hi = len(next(iter(hyps.values()))) - max(int(np.where(h[::-1] >= 0)[0][0]) for h in hyps.values())
    lo, hi = max(lo, DOD_LIGHTS_OFF.get(record, 0)), min(hi, DOD_LIGHTS_ON.get(record, hi))
    trimmed = {s: h[lo:hi].tolist() for s, h in hyps.items()}
    order, _ = rank_scorers(trimmed)
    cons = np.array(consensus([trimmed[s] for s in order]))
    return np.where((cons >= 0) & (cons <= 4), cons, UNSCORED).astype('int8'), lo, hi


def epochs(path, channels):
    """250 Hz compact file to the 256 Hz v2 input, the 64 Hz CNN input and the quality mask."""
    from external_eval import quality
    z = np.load(path)
    names = [str(c) for c in z['channels']]
    picks = [names.index(c) for c in channels]
    sig, fs = z['signals'][picks].astype('float64'), float(z['fs'])
    assert fs == 250, (path, fs)
    n = sig.shape[1] // 7500
    ep = sig[:, :n * 7500].reshape(len(picks), n, 7500).transpose(1, 0, 2)
    return {'v2': resample_poly(np.nan_to_num(ep), up=128, down=125, axis=-1),
            'cnn': resample_poly(np.nan_to_num(ep), up=32, down=125, axis=-1),
            'good': quality(ep), 'n': n, 'raw': sig}


def predict(scorers_dir, boas_cache):
    import joblib
    import cnn_challenger as cc
    from pipeline import epoch_features
    from ablation_shift import percentile_log_sd, scale_features, v2_predict
    from cnn_challenger import night_probabilities, rebuild_free, robust_scale, CLIP
    from external_eval import yasa_stages

    OUT.mkdir(parents=True, exist_ok=True)
    frozen = joblib.load(ROOT / 'results/v2/frozen_model.joblib')
    proto = json.loads((ROOT / 'protocol.json').read_text())['records']
    fit = [dict(np.load(ROOT / 'data/features' / f"{r['subject']}.npz")) for r in proto if r['split'] == 'fit']
    ref_q75 = float(np.median([percentile_log_sd(z, 75) for z in fit]))
    freeze = json.loads((ROOT / 'results/cnn/cnn_freeze_record.json').read_text())
    params = rebuild_free(ROOT / 'results/cnn/cnn_weights.json')
    # The smoother's label statistics: recomputed from the BOAS cache when it is on the machine,
    # otherwise the committed copy, which the same function wrote. Recorded in the output.
    if boas_cache and any(Path(boas_cache).glob('*.npz')):
        from cnn_posthoc import fit_trans_prior
        trans, prior = fit_trans_prior(boas_cache)
        prior_source = 'recomputed from the BOAS cache'
    else:
        from live_inference import load_trans_prior
        trans, prior = load_trans_prior()
        prior_source = 'results/live/transition_prior.json'
    cc.TWOCHANNEL = False

    only = sys.argv[4] if len(sys.argv) > 4 else None
    for cohort, compact in COMPACT.items():
        for placement, channels in (('frontal', PAIR), ('central', [CENTRAL, CENTRAL])):
            if only and f'{cohort}_{placement}' != only:
                continue
            cache = CACHE / f'{cohort}_{placement}'
            cache.mkdir(parents=True, exist_ok=True)
            files = sorted(compact.glob('*.npz'))
            part = OUT / f'{cohort}_{placement}'
            part.mkdir(parents=True, exist_ok=True)
            records, labels = [], {}
            for f in files:
                rec = f.stem
                if not (Path(scorers_dir) / cohort / 'scorer_1' / f'{rec}.json').exists():
                    print(json.dumps({'skipped_no_scorers': rec}), flush=True)
                    continue
                records.append(rec)
                if (part / f'{rec}.json').exists():
                    continue
                e = epochs(f, channels)
                y, lo, hi = reference(scorers_dir, cohort, rec)
                # The distributed signal already covers exactly the scorer window [lo, hi): DOD-H
                # records start at lo = 0, DOD-O records do not. So epoch 0 of the signal is scorer
                # epoch lo, and the trimmed labels line up with the signal with no further offset.
                # Checked against the hypnogram stored in each record, which is that consensus.
                assert e['n'] == hi - lo, (rec, e['n'], lo, hi)
                sl = slice(0, e['n'])
                good, onset = e['good'][sl], np.arange(e['n']) * 30.0
                assert len(y) == len(good), (rec, len(y), len(good))
                np.savez(cache / f'{rec}_v2.npz', X=epoch_features(e['v2'][sl], 256), good=good, onset=onset)
                np.savez_compressed(cache / f'{rec}.npz', X=e['cnn'][sl].astype('float16'),
                                    y=y, good=good, onset=onset)
                np.savez(cache / f'{rec}_yasa.npz',
                         signal=e['raw'][0, :e['n'] * 7500].astype('float32'), fs=250.0,
                         channel=channels[0])
                labels[rec] = {'reference': y.tolist(), 'good': good.astype(int).tolist()}
                print(json.dumps({'prepared': rec, 'group': f'{cohort}_{placement}'}), flush=True)
                del e
            target = {rec: dict(np.load(cache / f'{rec}_v2.npz')) for rec in records}
            gain = float(np.exp(ref_q75 - np.median([percentile_log_sd(z, 75) for z in target.values()])))
            for rec in records:
                if (part / f'{rec}.json').exists():
                    continue
                z = target[rec]
                preds = {}
                preds['v2'] = v2_predict(frozen, z).tolist()
                zz = dict(z)
                zz['X'] = scale_features(z['X'], gain)
                preds['v2_gain_q75'] = v2_predict(frozen, zz).tolist()
                c = np.load(cache / f'{rec}.npz')
                x = c['X'].astype('float32')
                g = c['good'].astype(bool)
                med, mad = robust_scale(x, g)
                x = np.clip((x - med) / mad, -CLIP, CLIP)
                p = night_probabilities(params, x, g, c['onset'].astype(float), trans, prior,
                                        freeze['selected_sequence_weight'], freeze['temperature'])
                preds['cnn'] = p.argmax(axis=1).astype(int).tolist()
                ya = np.load(cache / f'{rec}_yasa.npz')
                preds['yasa'] = yasa_stages(ya['signal'].astype('float64'), float(ya['fs']),
                                            str(ya['channel']), len(z['good'])).tolist()
                (part / f'{rec}.json').write_text(json.dumps(
                    {'predictions': preds, 'reference': np.load(cache / f'{rec}.npz')['y'].tolist(),
                     'good': z['good'].astype(int).tolist(), 'gain_q75': gain, 'channels': channels,
                     'transition_prior': prior_source}))
                print(json.dumps({'scored': rec, 'group': f'{cohort}_{placement}'}), flush=True)
            print(json.dumps({'group_done': f'{cohort}_{placement}', 'records': len(records)}), flush=True)


def assemble():
    out = {}
    for group in ('dodh_frontal', 'dodo_frontal', 'dodh_central', 'dodo_central'):
        part = OUT / group
        files = sorted(part.glob('*.json'))
        preds = {m: {} for m in MODELS}
        labels = {}
        for f in files:
            d = json.loads(f.read_text())
            for m in MODELS:
                preds[m][f.stem] = d['predictions'][m]
            labels[f.stem] = {'reference': d['reference'], 'good': d['good']}
            gain, channels = d['gain_q75'], d['channels']
        out[group] = {'gain_q75': gain, 'channels': channels, 'predictions': preds, 'labels': labels}
    (OUT / 'predictions.json').write_text(json.dumps(out))
    print(json.dumps({'groups': {k: len(v['labels']) for k, v in out.items()}}, indent=1))


def metrics(y, good, pred):
    m = good & (y < 5) & (pred >= 0)
    sleep = lambda p: float(np.sum((p[m] > 0) & (p[m] < 5)) * 0.5)
    return {'kappa': float(cohen_kappa_score(y[m], pred[m])),
            'macro_f1': float(f1_score(y[m], pred[m], labels=list(range(5)), average='macro', zero_division=0)),
            'wake_recall': float(recall_score(y[m], pred[m], labels=[0], average='macro', zero_division=0)),
            'rem_recall': float(recall_score(y[m], pred[m], labels=[4], average='macro', zero_division=0)),
            'tst_error_minutes': abs(sleep(pred) - sleep(y))}


def boot_two_sample(a, b, rng):
    a, b = np.array(a, float), np.array(b, float)
    d = (a[rng.integers(0, len(a), size=(RESAMPLES, len(a)))].mean(axis=1)
         - b[rng.integers(0, len(b), size=(RESAMPLES, len(b)))].mean(axis=1))
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {'difference': float(a.mean() - b.mean()),
            'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            'p_two_sided': float(min(1.0, p)), 'n_healthy': len(a), 'n_patients': len(b)}


def report():
    from shift_check import check
    rng = np.random.default_rng(SEED)
    data = json.loads((OUT / 'predictions.json').read_text())
    per, means = {}, {}
    for group, d in data.items():
        per[group] = {}
        for rec, lab in d['labels'].items():
            y, good = np.array(lab['reference']), np.array(lab['good'], bool)
            per[group][rec] = {m: metrics(y, good, np.array(d['predictions'][m][rec])) for m in MODELS}
        means[group] = {m: {k: float(np.mean([per[group][r][m][k] for r in per[group]]))
                            for k in ['kappa', 'macro_f1', 'wake_recall', 'rem_recall', 'tst_error_minutes']}
                        for m in MODELS}

    def arm(h, o, key='kappa'):
        return {m: boot_two_sample([per[h][r][m][key] for r in per[h]],
                                   [per[o][r][m][key] for r in per[o]], rng) for m in MODELS}

    primary = arm('dodh_frontal', 'dodo_frontal')
    env = json.loads((ROOT / 'results/shift_guard/envelope.json').read_text())
    guard = {}
    for group in data:
        cohort, placement = group.rsplit('_', 1)
        cache = CACHE / group
        rows = [check(np.load(cache / f'{rec}_v2.npz'), env) for rec in per[group]]
        guard[group] = {f: int(sum(r['flags'][f] for r in rows)) for f in rows[0]['flags']} | \
                       {'recordings': len(rows)}

    # Exploratory, not pre-registered: the same 25 DOD-H recordings carry both the published FP
    # derivations and the common frontal pair, with the same labels and the same window, so the
    # derivation change can be measured paired, within person.
    pub_lab = json.loads((ROOT / 'results/external_dodh/predictions/labels_and_grid.json').read_text())
    pub_pred = json.loads((ROOT / 'results/external_dodh/predictions/predictions.json').read_text())
    derivation = {}
    for m in ['v2', 'v2_gain_q75', 'cnn', 'yasa']:
        d = []
        for rec in per['dodh_frontal']:
            y, good = np.array(pub_lab[rec]['reference']), np.array(pub_lab[rec]['good'], bool)
            fp = metrics(y, good, np.array(pub_pred[m][rec]))['kappa']
            d.append(per['dodh_frontal'][rec][m]['kappa'] - fp)
        d = np.array(d)
        draws = d[rng.integers(0, len(d), size=(RESAMPLES, len(d)))].mean(axis=1)
        derivation[m] = {'common_minus_fp': float(d.mean()),
                         'ci95': [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                         'p_two_sided': float(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))),
                         'people': len(d)}

    published = json.loads((ROOT / 'results/paper/benchmark.json').read_text())['table']['dodh']
    verdicts = {
        'A1_headband_models_drop': {m: ('supported' if primary[m]['ci95'][0] > 0 else 'not supported')
                                    for m in ['v2', 'cnn']},
        'A2_drop_at_least_0.10': {m: ('supported' if primary[m]['difference'] >= 0.10 else 'not supported')
                                  for m in ['v2', 'cnn']},
        'A3_yasa_drops_less': ('supported' if primary['yasa']['difference'] <
                               min(primary['v2']['difference'], primary['cnn']['difference'])
                               else 'not supported'),
        'A4_guard_fires_more_on_patients': (
            'supported' if guard['dodo_frontal']['amplitude'] / guard['dodo_frontal']['recordings'] >
            guard['dodh_frontal']['amplitude'] / guard['dodh_frontal']['recordings'] else 'not supported')}

    result = {'status': 'CONFIRMATORY for A1 to A4, pre-registered before DOD-O was opened',
              'channels': {'frontal': PAIR, 'central': [CENTRAL, CENTRAL]},
              'resamples': RESAMPLES, 'seed': SEED,
              'recordings': {g: len(per[g]) for g in per},
              'means': means,
              'primary_healthy_minus_patients_frontal': primary,
              'secondary_same_on_macro_f1': arm('dodh_frontal', 'dodo_frontal', 'macro_f1'),
              'secondary_same_on_rem_recall': arm('dodh_frontal', 'dodo_frontal', 'rem_recall'),
              'placement_frontal_minus_central': {
                  c: {m: boot_two_sample([per[f'{c}_frontal'][r][m]['kappa'] for r in per[f'{c}_frontal']],
                                         [per[f'{c}_central'][r][m]['kappa'] for r in per[f'{c}_central']], rng)
                      for m in MODELS} for c in ('dodh', 'dodo')},
              'as_published_dodh_on_fp_channels': {m: round(published[m]['kappa']['mean'], 4)
                                                   for m in ['v2', 'cnn', 'yasa']},
              'exploratory_derivation_paired_dodh': derivation,
              'gains_q75': {g: data[g]['gain_q75'] for g in data},
              'guard': guard, 'verdicts': verdicts, 'per_recording': per}
    (OUT / 'population_arm.json').write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != 'per_recording'}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'predict':
        predict(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'assemble':
        assemble()
    else:
        report()
