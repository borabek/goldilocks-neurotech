"""How far the training seed alone moves the plain CNN, over twenty seeds instead of five.

The paper's main warning is that with data and recipe fixed, the training seed moves external wake
recall much further than it moves headband kappa. That claim was made on the five seeds registered
in the addendum of 28 November 2026, which is enough to show the effect exists and too few to say
how large it is. Fifteen further seeds were trained on 20 December 2026 under the identical recipe,
and this script reports the spread over all twenty.

Nothing is selected here: every seed is included, and the five original ones keep the values already
published. The method is the one in analysis/prereg_v2_seeds.py, reusing its per-person scoring so
that a new seed is scored exactly as an old one was.

Every row is a 10-pass model. The first version of this script paired the first seed's 10-pass
headband kappa with the wake recall of the frozen 25-pass CNN of the same seed, which is a different
model; its wake recall now comes from results/prereg_v2_1/seeds_matched_passes.json.

Usage: python analysis/seed_spread.py --boas-cache B --ext-cache E     (score, then summarise)
       python analysis/seed_spread.py --from-saved                     (summarise the saved rows)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'src', ROOT / 'analysis'):
    sys.path.insert(0, str(p))

REGISTERED = [20261108, 20261109, 20261110, 20261111, 20261112]
ADDED = [20261201 + i for i in range(15)]
OUT = ROOT / 'results/paper/seed_spread.json'
RESAMPLES, BOOT_SEED = 10000, 20261221


def matched_first_seed():
    d = json.loads((ROOT / 'results/prereg_v2_1/seeds_matched_passes.json').read_text())
    return d['mean_wake_recall'][f'cnn_seed{REGISTERED[0]}']['sleep_edf']


def score_rows(args):
    import prereg_v2_eval as pe
    import prereg_v2_seeds as ps
    from cnn_posthoc import fit_trans_prior
    pe.cc.TWOCHANNEL = False

    trans, prior = fit_trans_prior(args.boas_cache)
    ext = json.loads((ROOT / 'results/v2/external_predictions.json').read_text())
    items = [(s, Path(args.ext_cache) / f'{s}.npz', np.array(ext[s]['reference'])) for s in sorted(ext)]

    rows = {}
    for seed in REGISTERED + ADDED:
        name = f'cnn_seed{seed}'
        boas = json.loads((ROOT / 'results' / name / 'cnn_metrics.json').read_text())['cnn_results']['kappa']
        if seed == REGISTERED[0]:
            wake = matched_first_seed()
        else:
            per = ps.per_person(name, 'cnn', items, trans, prior)
            wake = float(np.nanmean([r['wake_recall'] for r in per]))
        rows[name] = {'seed': seed, 'boas_kappa': boas, 'sleep_edf_wake_recall': wake,
                      'set': 'registered' if seed in REGISTERED else 'added 2026-12-20'}
        print(f'{name}  BOAS kappa {boas:.4f}   Sleep-EDF wake recall {wake:.4f}', flush=True)

    return rows


def summarise(rows):
    def spread(keys, field):
        v = [rows[f'cnn_seed{k}'][field] for k in keys]
        return {'n': len(v), 'min': min(v), 'max': max(v), 'range': max(v) - min(v),
                'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1))}

    fields = ('boas_kappa', 'sleep_edf_wake_recall')
    five = {f: spread(REGISTERED, f) for f in fields}
    twenty = {f: spread(REGISTERED + ADDED, f) for f in fields}

    def rule(s):
        return bool(s['sleep_edf_wake_recall']['range'] >= 0.10 and s['boas_kappa']['range'] < 0.02)

    seeds = REGISTERED + ADDED
    b = np.array([rows[f'cnn_seed{k}']['boas_kappa'] for k in seeds])
    w = np.array([rows[f'cnn_seed{k}']['sleep_edf_wake_recall'] for k in seeds])
    tau, p_tau = kendalltau(b, w)
    rho, p_rho = spearmanr(b, w)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(b), size=(RESAMPLES, len(b)))
    taus = np.array([kendalltau(b[i], w[i])[0] for i in idx])

    def at(i):
        return {'seed': int(seeds[i]), 'boas_kappa': float(b[i]), 'sleep_edf_wake_recall': float(w[i])}

    def rel(v):
        return {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)),
                'cv_pct': float(100 * v.std(ddof=1) / v.mean())}

    return {
        'what': ('Spread of the plain CNN over training seeds, data, recipe and training length (10 '
                 'passes) fixed. The five registered seeds are the published set; fifteen more were '
                 'trained on 2026-12-20 to measure the spread rather than to find one. One of the '
                 'fifteen, 20261201, had been trained once before on another machine under newer '
                 'library versions; that run was discarded to keep one environment and the seed was '
                 'retrained with the rest. See PREREGISTRATION.md, addendum of 23 December 2026.'),
        'per_seed': rows, 'registered_five': five, 'all_twenty': twenty,
        'rule': {
            'registered_text': ("28 November 2026 addendum: \"The paper's statement that the seed alone "
                                'moves external wake recall stands if the five-seed range of Sleep-EDF '
                                'wake recall is at least 0.10 while the BOAS kappa range stays below '
                                '0.02; otherwise the statement is weakened in the text to match."'),
            'scored_over': 'the five registered seeds, as the rule is written',
            'sleep_edf_wake_recall_range': five['sleep_edf_wake_recall']['range'],
            'boas_kappa_range': five['boas_kappa']['range'], 'holds': rule(five),
            'same_rule_over_twenty': {
                'note': 'Not what was registered; recorded as the reading of the wider sample.',
                'sleep_edf_wake_recall_range': twenty['sleep_edf_wake_recall']['range'],
                'boas_kappa_range': twenty['boas_kappa']['range'], 'holds': rule(twenty),
                'boas_range_ratio': twenty['boas_kappa']['range'] / five['boas_kappa']['range']}},
        'seed_level_ranking': {
            'question': ('Across twenty seeds of one recipe, does the headband score predict the '
                         'external one? Exploratory.'),
            'n_seeds': len(b), 'resamples': RESAMPLES, 'bootstrap_seed': BOOT_SEED,
            'kendall_tau': float(tau), 'kendall_p': float(p_tau),
            'tau_ci95': [float(np.nanpercentile(taus, 2.5)), float(np.nanpercentile(taus, 97.5))],
            'spearman_rho': float(rho), 'spearman_p': float(p_rho),
            'relative_spread': {'boas_kappa': rel(b), 'sleep_edf_wake_recall': rel(w)},
            'best_and_worst': {'highest_boas': at(int(b.argmax())), 'lowest_boas': at(int(b.argmin()))}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boas-cache')
    ap.add_argument('--ext-cache')
    ap.add_argument('--from-saved', action='store_true')
    args = ap.parse_args()
    if args.from_saved:
        rows = json.loads(OUT.read_text())['per_seed']
        rows[f'cnn_seed{REGISTERED[0]}']['sleep_edf_wake_recall'] = matched_first_seed()
    elif args.boas_cache and args.ext_cache:
        rows = score_rows(args)
    else:
        ap.error('give --boas-cache and --ext-cache, or --from-saved')
    out = summarise(rows)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('registered_five', 'all_twenty', 'rule', 'seed_level_ranking')}, indent=1))


if __name__ == '__main__':
    main()
