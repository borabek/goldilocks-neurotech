"""The human ceiling in both DOD cohorts: each scorer against the consensus of the other four.

The paper already quotes this for DOD-H, where it is the line the models are measured against. It
was never computed for DOD-O, so the patient cohort's model scores had no comparator of their own,
and the population result was being read against a healthy-cohort ceiling. This computes both from
the same pinned scorer files, with the same rule, so the two are comparable.

Descriptive, and not pre-registered: no threshold is set and no prediction is being tested. It is
reported as an extension, and the write-up says so.

    python analysis/human_ceiling.py [scorers dir]
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from external_eval import dod_reference

OUT = ROOT / 'results/human_ceiling'
RESAMPLES, SEED = 10_000, 20261216
MIN_EPOCHS = 100


def interval(values, rng):
    v = np.asarray(values, dtype=float)
    draws = v[rng.integers(0, len(v), size=(RESAMPLES, len(v)))].mean(axis=1)
    return {'mean': float(v.mean()), 'lo': float(np.percentile(draws, 2.5)),
            'hi': float(np.percentile(draws, 97.5)), 'n': len(v)}


def cohort(scorers_dir, name, rng):
    base = Path(scorers_dir) / name
    records = sorted(p.stem for p in (base / 'scorer_1').glob('*.json'))
    per_scorer, per_record = {}, []
    for rec in records:
        _, ceiling = dod_reference(str(base), rec)
        ks = []
        for scorer, d in ceiling.items():
            a, b = np.asarray(d['scorer']), np.asarray(d['reference'])
            keep = (a >= 0) & (b >= 0)
            if keep.sum() < MIN_EPOCHS:
                continue
            k = float(cohen_kappa_score(b[keep], a[keep], labels=range(5)))
            per_scorer.setdefault(scorer, []).append(k)
            ks.append(k)
        if ks:
            per_record.append(float(np.mean(ks)))
    out = {'records': len(per_record),
           'per_scorer': {s: interval(v, rng) for s, v in sorted(per_scorer.items())},
           'mean_over_records': interval(per_record, rng)}
    out['lowest_scorer'] = min(v['mean'] for v in out['per_scorer'].values())
    out['highest_scorer'] = max(v['mean'] for v in out['per_scorer'].values())
    return out


def main():
    scorers = sys.argv[1] if len(sys.argv) > 1 else '_ext/dreem-learning-evaluation/scorers'
    rng = np.random.default_rng(SEED)
    summary = {'seed': SEED, 'resamples': RESAMPLES,
               'scorer_source': 'Dreem-Organization/dreem-learning-evaluation @ 1e4c142d',
               'rule': 'each scorer against the consensus of the other four, same as the paper',
               'pre_registered': False,
               'cohorts': {name: cohort(scorers, name, rng) for name in ('dodh', 'dodo')}}
    a = summary['cohorts']['dodh']['mean_over_records']
    b = summary['cohorts']['dodo']['mean_over_records']
    summary['dodh_minus_dodo'] = {'difference': a['mean'] - b['mean'],
                                  'intervals_overlap': not (a['lo'] > b['hi'] or b['lo'] > a['hi'])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'human_ceiling.json').write_text(json.dumps(summary, indent=1) + '\n')
    for name, c in summary['cohorts'].items():
        m = c['mean_over_records']
        print(f"{name}: {c['records']} records, per scorer {c['lowest_scorer']:.3f}-{c['highest_scorer']:.3f}, "
              f"mean {m['mean']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]")


if __name__ == '__main__':
    main()
