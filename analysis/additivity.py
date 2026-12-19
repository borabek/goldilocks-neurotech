"""Do the isolated factors add up to the whole drop, and do they interact?

The paper says four factors do not account for the distance between a headband and an unseen
clinical dataset. It never shows the sum, which is the first thing a reader would ask for. This
computes it, and then asks the question behind it: if the factors do not add, is that because
something is missing, or because the factors are not independent of each other?

Descriptive and not pre-registered. Every input is a result already published in this repository,
and the arithmetic was done after those results were known, which is the weakest footing a number
here can have. It is reported as a re-analysis, not as a finding of its own.

    python analysis/additivity.py
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/additivity'
RESAMPLES, SEED = 10_000, 20261219
DERIVATIONS = ['F3_F4', 'F3_M2', 'C3_M2', 'F3_O1', 'F4_O2']


def load(p):
    return json.loads((ROOT / p).read_text())


def half_width(lo, hi):
    """A 95% interval's half-width as a standard error, which assumes it is roughly symmetric."""
    return (hi - lo) / (2 * 1.96)


def per_record_spread():
    """Each record's own spread across the five derivations, per cohort and model."""
    from sklearn.metrics import cohen_kappa_score
    out = {}
    for cohort in ('dodh', 'dodo'):
        per = {}
        for deriv in DERIVATIONS:
            d = OUT.parent / 'derivation_arm' / f'{cohort}_{deriv}'
            if not d.is_dir():
                continue
            for f in sorted(d.glob('*.json')):
                rec = json.loads(f.read_text())
                y = np.array(rec['reference'])
                keep = (y >= 0) & np.array(rec['good'], dtype=bool)
                if keep.sum() < 60:
                    continue
                for m, pred in rec['predictions'].items():
                    k = float(cohen_kappa_score(y[keep], np.array(pred)[keep], labels=range(5)))
                    per.setdefault(m, {}).setdefault(f.stem, {})[deriv] = k
        for m, recs in per.items():
            spreads = [max(v.values()) - min(v.values()) for v in recs.values()
                       if len(v) == len(DERIVATIONS)]
            if spreads:
                out[f'{cohort}_{m}'] = spreads
    return out


def main():
    rng = np.random.default_rng(SEED)
    psg = load('results/boas_psg/boas_psg_result.json')
    pop = load('results/population_arm/population_arm.json')
    der = load('results/derivation_arm/derivation_arm.json')
    bench = load('results/paper/benchmark.json')['table']

    summary = {'seed': SEED, 'resamples': RESAMPLES, 'pre_registered': False, 'models': {}}
    for name, bench_key in (('v2', 'v2'), ('cnn', 'cnn_context_sqrtbalanced')):
        p = psg['primary_paired_kappa_change'][name]
        pl = pop['placement_frontal_minus_central']['dodh'][name]
        po = pop['primary_healthy_minus_patients_frontal'][name]
        sp = der['spread'][f'dodh_{name}']
        factors = {
            'recorder': (abs(p['mean']), half_width(*p['ci95'])),
            'derivation': (abs(sp['spread']), half_width(sp['lo'], sp['hi'])),
            'position': (abs(pl['difference']), half_width(*pl['ci95'])),
            'population': (abs(po['difference']), half_width(*po['ci95'])),
        }
        total = sum(v for v, _ in factors.values())
        # Independent errors is an assumption, and a generous one: the four come from overlapping
        # recordings and the same frozen models, so the real interval is probably wider.
        se = float(np.sqrt(sum(s ** 2 for _, s in factors.values())))
        gap = bench['boas'][bench_key]['kappa']['mean'] - bench['dodh'][bench_key]['kappa']['mean']
        summary['models'][name] = {
            'factors': {k: {'size': v, 'se': s} for k, (v, s) in factors.items()},
            'sum_of_sizes': total, 'sum_se': se,
            'sum_lo': total - 1.96 * se, 'sum_hi': total + 1.96 * se,
            'whole_drop': gap, 'unexplained': gap - total,
            'share_explained': total / gap if gap else None,
            'largest_factor': max(factors, key=lambda k: factors[k][0]),
        }

    # Are the factors independent of each other? The derivation is the one measured in both
    # cohorts, so it is the one place this project can look.
    spreads = per_record_spread()
    summary['derivation_by_cohort'] = {}
    for m in ('v2', 'v2_gain_q75', 'cnn', 'yasa'):
        a, b = spreads.get(f'dodh_{m}'), spreads.get(f'dodo_{m}')
        if not a or not b:
            continue
        a, b = np.array(a), np.array(b)
        draws = (a[rng.integers(0, len(a), size=(RESAMPLES, len(a)))].mean(axis=1)
                 - b[rng.integers(0, len(b), size=(RESAMPLES, len(b)))].mean(axis=1))
        summary['derivation_by_cohort'][m] = {
            'healthy_mean_spread': float(a.mean()), 'patient_mean_spread': float(b.mean()),
            'n_healthy': len(a), 'n_patients': len(b),
            'difference': float(a.mean() - b.mean()),
            'lo': float(np.percentile(draws, 2.5)), 'hi': float(np.percentile(draws, 97.5)),
            'p_two_sided': float(2 * min((draws <= 0).mean(), (draws >= 0).mean()))}

    # A record's own spread is the largest of five noisy numbers minus the smallest, so it is
    # biased upward, and the bias grows as records get shorter. Only the difference between cohorts
    # is interpreted, and only because their records are about the same length.
    lengths = {}
    for cohort in ('dodh', 'dodo'):
        ns = []
        for f in sorted((OUT.parent / 'derivation_arm' / f'{cohort}_F3_M2').glob('*.json')):
            r = json.loads(f.read_text())
            y = np.array(r['reference'])
            ns.append(int(((y >= 0) & np.array(r['good'], dtype=bool)).sum()))
        lengths[cohort] = {'records': len(ns), 'mean_scored_epochs': float(np.mean(ns)),
                           'median': float(np.median(ns)), 'min': int(np.min(ns)), 'max': int(np.max(ns))}
    summary['record_lengths'] = lengths
    summary['spread_bias_note'] = (
        'Per-record spread is max minus min over five derivations and is biased upward by noise. '
        'The two cohorts average ' + f"{lengths['dodh']['mean_scored_epochs']:.0f} and "
        f"{lengths['dodo']['mean_scored_epochs']:.0f} scored epochs, so the bias is comparable and "
        'the between-cohort difference is the only quantity read from it.')

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'additivity.json').write_text(json.dumps(summary, indent=1) + '\n')
    for name, d in summary['models'].items():
        print(f"{name}: factors sum to {d['sum_of_sizes']:.3f} "
              f"[{d['sum_lo']:.3f}, {d['sum_hi']:.3f}] against a drop of {d['whole_drop']:.3f} "
              f"-> {100 * d['share_explained']:.0f}% explained, largest is {d['largest_factor']}")
    for m, d in summary['derivation_by_cohort'].items():
        print(f"derivation spread {m}: healthy {d['healthy_mean_spread']:.3f} vs patients "
              f"{d['patient_mean_spread']:.3f}, difference {d['difference']:+.3f} "
              f"[{d['lo']:+.3f}, {d['hi']:+.3f}], p {d['p_two_sided']:.3f}")


if __name__ == '__main__':
    main()
