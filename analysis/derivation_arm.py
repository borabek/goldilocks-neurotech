"""Arm D: what the choice of derivation costs, with the nights, the labels and the model held fixed.

Each of the five derivations DOD-H and DOD-O share is scored on its own, in both cohorts, through
the same code path as every other external test. One derivation is placed in both channel slots,
which is the per-channel-and-average path the CNN already uses and leaves v2's features unchanged,
so the five conditions differ in nothing but which pair of wires the voltage was measured across.

Written before the signals finished downloading. See PREREGISTRATION.md, Arm D.

Usage:
    python analysis/derivation_arm.py predict <scorers dir> <boas cache> [cohort_derivation]
    python analysis/derivation_arm.py report
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'src', ROOT / 'analysis'):
    sys.path.insert(0, str(p))

from population_arm import COMPACT, reference          # the same cohorts and the same reference rule

OUT = ROOT / 'results/derivation_arm'
CACHE = Path('/tmp/goldilocks_derivation')
# Ordered by inter-electrode distance, as fixed in the pre-registration before any scoring.
DERIVATIONS = ['F3_F4', 'F3_M2', 'C3_M2', 'F3_O1', 'F4_O2']
DISTANCE_RANK = {'F3_F4': 0, 'F3_M2': 1, 'C3_M2': 1, 'F3_O1': 2, 'F4_O2': 2}
MODELS = ['v2', 'v2_gain_q75', 'cnn', 'yasa']
HUMAN_CEILING_LOW = 0.690                                # DOD-H, each scorer against the other four
RESAMPLES, SEED = 10_000, 20261211


def epochs_one(path, derivation):
    """A compact file and one derivation to the model inputs, that derivation in both slots."""
    from external_eval import quality
    z = np.load(path)
    names = [str(c) for c in z['channels']]
    if derivation not in names:
        return None
    sig, fs = z['signals'][[names.index(derivation)]].astype('float64'), float(z['fs'])
    assert fs == 250, (path, fs)
    n = sig.shape[1] // 7500
    one = sig[:, :n * 7500].reshape(1, n, 7500).transpose(1, 0, 2)
    ep = np.concatenate([one, one], axis=1)
    return {'v2': resample_poly(np.nan_to_num(ep), up=128, down=125, axis=-1),
            'cnn': resample_poly(np.nan_to_num(ep), up=32, down=125, axis=-1),
            'good': quality(ep), 'n': n, 'raw': sig}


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


def predict(scorers_dir, boas_cache, only=None):
    import joblib
    import cnn_challenger as cc
    from pipeline import epoch_features
    from ablation_shift import percentile_log_sd, scale_features, v2_predict
    from cnn_challenger import night_probabilities, rebuild_free, robust_scale, CLIP
    from external_eval import yasa_stages

    frozen = joblib.load(ROOT / 'results/v2/frozen_model.joblib')
    proto = json.loads((ROOT / 'protocol.json').read_text())['records']
    fit = [dict(np.load(ROOT / 'data/features' / f"{r['subject']}.npz")) for r in proto if r['split'] == 'fit']
    ref_q75 = float(np.median([percentile_log_sd(z, 75) for z in fit]))
    freeze = json.loads((ROOT / 'results/cnn/cnn_freeze_record.json').read_text())
    params = rebuild_free(ROOT / 'results/cnn/cnn_weights.json')
    trans, prior, prior_source = trans_prior(boas_cache)
    cc.TWOCHANNEL = False

    for cohort, compact in COMPACT.items():
        for deriv in DERIVATIONS:
            group = f'{cohort}_{deriv}'
            if only and group != only:
                continue
            part = OUT / group
            part.mkdir(parents=True, exist_ok=True)
            cache = CACHE / group
            cache.mkdir(parents=True, exist_ok=True)
            records = []
            for f in sorted(Path(compact).glob('*.npz')):
                rec = f.stem
                if not (Path(scorers_dir) / cohort / 'scorer_1' / f'{rec}.json').exists():
                    continue
                records.append(rec)
                if (part / f'{rec}.json').exists() or (cache / f'{rec}_v2.npz').exists():
                    continue
                e = epochs_one(f, deriv)
                if e is None:
                    records.pop()
                    print(json.dumps({'missing_derivation': rec, 'group': group}), flush=True)
                    continue
                y, lo, hi = reference(scorers_dir, cohort, rec)
                assert e['n'] == hi - lo, (rec, e['n'], lo, hi)
                onset = np.arange(e['n']) * 30.0
                np.savez(cache / f'{rec}_v2.npz', X=epoch_features(e['v2'], 256), good=e['good'], onset=onset)
                np.savez_compressed(cache / f'{rec}.npz', X=e['cnn'].astype('float16'), y=y,
                                    good=e['good'], onset=onset)
                np.savez(cache / f'{rec}_yasa.npz', signal=e['raw'][0, :e['n'] * 7500].astype('float32'),
                         fs=250.0, channel=deriv)
                del e

            if not records:
                continue
            target = {r: dict(np.load(cache / f'{r}_v2.npz')) for r in records if (cache / f'{r}_v2.npz').exists()}
            gain = float(np.exp(ref_q75 - np.median([percentile_log_sd(z, 75) for z in target.values()])))
            for rec in records:
                if (part / f'{rec}.json').exists():
                    continue
                z = target[rec]
                preds = {'v2': v2_predict(frozen, z).tolist()}
                zz = dict(z)
                zz['X'] = scale_features(z['X'], gain)
                preds['v2_gain_q75'] = v2_predict(frozen, zz).tolist()
                c = np.load(cache / f'{rec}.npz')
                x, g = c['X'].astype('float32'), c['good'].astype(bool)
                med, mad = robust_scale(x, g)
                x = np.clip((x - med) / mad, -CLIP, CLIP)
                p = night_probabilities(params, x, g, c['onset'].astype(float), trans, prior,
                                        freeze['selected_sequence_weight'], freeze['temperature'])
                preds['cnn'] = p.argmax(axis=1).astype(int).tolist()
                ya = np.load(cache / f'{rec}_yasa.npz')
                preds['yasa'] = yasa_stages(ya['signal'].astype('float64'), 250.0, deriv, len(z['good'])).tolist()
                (part / f'{rec}.json').write_text(json.dumps(
                    {'predictions': preds, 'reference': c['y'].tolist(),
                     'good': z['good'].astype(int).tolist(), 'gain_q75': gain, 'derivation': deriv,
                     'transition_prior': prior_source}))
                print(json.dumps({'scored': rec, 'group': group}), flush=True)
            print(json.dumps({'group_done': group, 'records': len(records)}), flush=True)


def scores():
    """Per record, per group, the four metrics for each model."""
    out = {}
    for group_dir in sorted(OUT.glob('*_*')):
        if not group_dir.is_dir():
            continue
        rows = {}
        for f in sorted(group_dir.glob('*.json')):
            d = json.loads(f.read_text())
            y = np.array(d['reference'])
            keep = (y >= 0) & np.array(d['good'], dtype=bool)
            if keep.sum() < 60:
                continue
            t = y[keep]
            rows[f.stem] = {m: {
                'kappa': float(cohen_kappa_score(t, np.array(d['predictions'][m])[keep], labels=range(5))),
                'macro_f1': float(f1_score(t, np.array(d['predictions'][m])[keep], labels=range(5),
                                           average='macro', zero_division=0)),
                'rem_recall': float(recall_score(t, np.array(d['predictions'][m])[keep], labels=[4],
                                                 average='macro', zero_division=0)),
                'wake_recall': float(recall_score(t, np.array(d['predictions'][m])[keep], labels=[0],
                                                  average='macro', zero_division=0))} for m in MODELS}
        if rows:
            out[group_dir.name] = rows
    return out


def paired(a, b, rng):
    """Paired person-level bootstrap on records scored under both conditions."""
    keys = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in keys], float)
    draws = d[rng.integers(0, len(d), size=(RESAMPLES, len(d)))].mean(axis=1)
    return {'n': len(keys), 'difference': float(d.mean()),
            'lo': float(np.percentile(draws, 2.5)), 'hi': float(np.percentile(draws, 97.5)),
            'p_two_sided': float(2 * min((draws <= 0).mean(), (draws >= 0).mean()))}


def holm(tests):
    order = sorted(tests, key=lambda k: tests[k]['p_two_sided'])
    n = len(order)
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (n - i) * tests[k]['p_two_sided']))
        tests[k]['p_holm'] = running
    return tests


def report():
    rng = np.random.default_rng(SEED)
    sc = scores()
    cohorts = sorted({g.split('_', 1)[0] for g in sc})
    summary = {'seed': SEED, 'resamples': RESAMPLES, 'derivations': DERIVATIONS,
               'human_ceiling_low': HUMAN_CEILING_LOW, 'by_group': {}, 'spread': {},
               'pairwise': {}, 'D2': {}, 'D3': {}, 'D4': {}, 'D5': {}}

    for g, rows in sc.items():
        summary['by_group'][g] = {'n': len(rows), **{m: {
            k: float(np.mean([r[m][k] for r in rows.values()]))
            for k in ('kappa', 'macro_f1', 'rem_recall', 'wake_recall')} for m in MODELS}}

    for cohort in cohorts:
        present = [d for d in DERIVATIONS if f'{cohort}_{d}' in sc]
        if len(present) < 2:
            continue
        for m in MODELS:
            per = {d: {r: v[m]['kappa'] for r, v in sc[f'{cohort}_{d}'].items()} for d in present}
            means = {d: float(np.mean(list(per[d].values()))) for d in present}
            common = sorted(set.intersection(*(set(per[d]) for d in present)))
            # D1: the spread, bootstrapped over the records scored under every derivation.
            mat = np.array([[per[d][r] for d in present] for r in common], float)
            draws = mat[rng.integers(0, len(common), size=(RESAMPLES, len(common)))].mean(axis=1)
            spread = draws.max(axis=1) - draws.min(axis=1)
            summary['spread'][f'{cohort}_{m}'] = {
                'n': len(common), 'best': max(means, key=means.get), 'worst': min(means, key=means.get),
                'spread': float(mat.mean(axis=0).max() - mat.mean(axis=0).min()),
                'lo': float(np.percentile(spread, 2.5)), 'hi': float(np.percentile(spread, 97.5)),
                'means': means}
            tests = {f'{a}_vs_{b}': paired(per[a], per[b], rng) for a, b in combinations(present, 2)}
            summary['pairwise'][f'{cohort}_{m}'] = holm(tests)
            # D3: does the score rise with inter-electrode distance?
            rho, p = spearmanr([DISTANCE_RANK[d] for d in present], [means[d] for d in present])
            summary['D3'][f'{cohort}_{m}'] = {'rho': float(rho), 'p': float(p)}
            # D5: is the best derivation still below the human ceiling?
            best = max(means, key=means.get)
            bv = np.array(list(per[best].values()), float)
            bd = bv[rng.integers(0, len(bv), size=(RESAMPLES, len(bv)))].mean(axis=1)
            summary['D5'][f'{cohort}_{m}'] = {
                'best': best, 'mean': float(bv.mean()), 'lo': float(np.percentile(bd, 2.5)),
                'hi': float(np.percentile(bd, 97.5)),
                'below_ceiling': bool(np.percentile(bd, 97.5) < HUMAN_CEILING_LOW)}
        # D4: do the model families rank the derivations the same way?
        for a, b in (('v2', 'cnn'), ('v2_gain_q75', 'cnn'), ('v2', 'yasa')):
            ma = [summary['by_group'][f'{cohort}_{d}'][a]['kappa'] for d in present]
            mb = [summary['by_group'][f'{cohort}_{d}'][b]['kappa'] for d in present]
            rho, p = spearmanr(ma, mb)
            summary['D4'][f'{cohort}_{a}_vs_{b}'] = {'rho': float(rho), 'p': float(p)}

    # D2: is the derivation ordering the same in the two cohorts?
    if len(cohorts) == 2:
        c1, c2 = cohorts
        for m in MODELS:
            shared = [d for d in DERIVATIONS if f'{c1}_{d}' in sc and f'{c2}_{d}' in sc]
            if len(shared) < 3:
                continue
            rho, p = spearmanr([summary['by_group'][f'{c1}_{d}'][m]['kappa'] for d in shared],
                               [summary['by_group'][f'{c2}_{d}'][m]['kappa'] for d in shared])
            summary['D2'][m] = {'derivations': shared, 'rho': float(rho), 'p': float(p)}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'derivation_arm.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({'groups': {g: v['n'] for g, v in summary['by_group'].items()},
                      'spread': {k: round(v['spread'], 3) for k, v in summary['spread'].items()}}, indent=1))


if __name__ == '__main__':
    if sys.argv[1] == 'predict':
        predict(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif sys.argv[1] == 'report':
        report()
    else:
        raise SystemExit(__doc__)
