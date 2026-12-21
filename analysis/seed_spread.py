"""How far the training seed alone moves the plain CNN, over twenty seeds instead of five.

The paper's main warning is that with data and recipe fixed, the training seed moves external wake
recall much further than it moves headband kappa. That claim was made on the five seeds registered
in the addendum of 28 November 2026, which is enough to show the effect exists and too few to say
how large it is. Fifteen further seeds were trained on 20 December 2026 under the identical recipe,
and this script reports the spread over all twenty.

Nothing is selected here: every seed trained is included, and the five original ones keep the
values already published. The method is the one in analysis/prereg_v2_seeds.py, reusing its
per-person scoring so that a new seed is scored exactly as an old one was.

Usage: python analysis/seed_spread.py --boas-cache B --ext-cache E
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'src', ROOT / 'analysis'):
    sys.path.insert(0, str(p))
import prereg_v2_eval as pe  # noqa: E402
import prereg_v2_seeds as ps  # noqa: E402
from cnn_posthoc import fit_trans_prior  # noqa: E402

REGISTERED = [20261108, 20261109, 20261110, 20261111, 20261112]
ADDED = [20261201 + i for i in range(15)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boas-cache', required=True)
    ap.add_argument('--ext-cache', required=True)
    args = ap.parse_args()
    pe.cc.TWOCHANNEL = False

    trans, prior = fit_trans_prior(args.boas_cache)
    ext = json.loads((ROOT / 'results/v2/external_predictions.json').read_text())
    items = [(s, Path(args.ext_cache) / f'{s}.npz', np.array(ext[s]['reference'])) for s in sorted(ext)]
    first = json.loads((ROOT / 'results/prereg_v2/prereg_v2_results.json').read_text())['per_person']

    rows = {}
    for seed in REGISTERED + ADDED:
        name = f'cnn_seed{seed}'
        boas = json.loads((ROOT / 'results' / name / 'cnn_metrics.json').read_text())['cnn_results']['kappa']
        if seed == REGISTERED[0]:
            # the first registered seed is the frozen plain CNN, already scored by prereg_v2_eval
            per = [{k: r[k] for k in ('recording', 'kappa', 'wake_recall')} for r in first['sleep_edf']['cnn']]
        else:
            per = ps.per_person(name, 'cnn', items, trans, prior)
        wake = float(np.nanmean([r['wake_recall'] for r in per]))
        rows[name] = {'seed': seed, 'boas_kappa': boas, 'sleep_edf_wake_recall': wake,
                      'set': 'registered' if seed in REGISTERED else 'added 2026-12-20'}
        print(f'{name}  BOAS kappa {boas:.4f}   Sleep-EDF wake recall {wake:.4f}', flush=True)

    def spread(keys, field):
        v = [rows[f'cnn_seed{s}'][field] for s in keys]
        return {'n': len(v), 'min': min(v), 'max': max(v), 'range': max(v) - min(v),
                'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1))}

    out = {'what': ('Spread of the plain CNN over training seeds, data and recipe fixed. The five '
                    'registered seeds are the published set; fifteen more were trained on '
                    '2026-12-20 under the identical recipe to measure the spread rather than to '
                    'find one. Every seed trained is reported.'),
           'per_seed': rows,
           'registered_five': {f: spread(REGISTERED, f) for f in ('boas_kappa', 'sleep_edf_wake_recall')},
           'all_twenty': {f: spread(REGISTERED + ADDED, f) for f in ('boas_kappa', 'sleep_edf_wake_recall')}}
    out['rule'] = {
        'statement': 'Sleep-EDF wake recall range >= 0.10 and BOAS kappa range < 0.02, over all twenty',
        'holds': bool(out['all_twenty']['sleep_edf_wake_recall']['range'] >= 0.10
                      and out['all_twenty']['boas_kappa']['range'] < 0.02)}
    (ROOT / 'results/paper/seed_spread.json').write_text(json.dumps(out, indent=1) + '\n')
    print()
    print(json.dumps({'registered_five': out['registered_five'],
                      'all_twenty': out['all_twenty'], 'rule': out['rule']}, indent=1))


if __name__ == '__main__':
    main()
