"""How the shift guard (src/shift_check.py) behaves on every test recording. Exploratory: the guard
was written after the results it is judged on.

For BOAS test, Sleep-EDF, DOD-H and HMC: how often each check fires, and for v2 and the plain CNN,
how many large sleep-time errors (> 60 min) the guard stops and how many good figures (<= 30 min) it
throws away. A withheld figure counts as stopped; "only after the detector" counts as shown, with
the error the model makes without the detector, so that line is a worst case.

Usage: python analysis/shift_guard_eval.py --boas-cache B --ext-cache E --new-cache N
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'analysis'))
import benchmark as bm  # noqa: E402
from claim_gating import cohorts  # noqa: E402
from shift_check import check  # noqa: E402

COHORT_TO_DS = {'boas_test': 'boas', 'sleep_edf': 'sleep_edf', 'dodh': 'dodh', 'hmc': 'hmc'}
LARGE, GOOD = 60, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--boas-cache', required=True)
    ap.add_argument('--ext-cache', required=True)
    ap.add_argument('--new-cache', required=True)
    args = ap.parse_args()
    refs, preds = bm.cohorts()
    err = {}
    for ds in bm.DATASETS:
        err[ds] = {m: {r['recording']: r['tst_error_minutes'] for r in bm.per_person(refs[ds], preds[ds][m])}
                   for m in ['v2', 'cnn']}
    out = {'status': 'EXPLORATORY: the guard was written after these results were known',
           'envelope': json.loads((ROOT / 'results/shift_guard/envelope.json').read_text()), 'cohorts': {}}
    for cohort, items in cohorts(args).items():
        ds = COHORT_TO_DS[cohort]
        rows = []
        for rec, feat, _, _ in items:
            v = check(dict(np.load(feat)))
            rows.append({'recording': rec, **{k: v[k] for k in ['hours', 'estimated_gain', 'beta_share', 'flags',
                                                                 'sleep_time_claim']},
                         'tst_error_minutes': {m: err[ds][m][rec] for m in ['v2', 'cnn']}})
        summary = {'recordings': len(rows),
                   'flags_fired': {f: int(sum(r['flags'][f] for r in rows)) for f in ['long', 'amplitude', 'beta']},
                   'in_training_conditions': int(sum(not any(r['flags'].values()) for r in rows))}
        for m in ['v2', 'cnn']:
            withheld = [r['sleep_time_claim'][m] == 'withheld' for r in rows]
            e = np.array([r['tst_error_minutes'][m] for r in rows])
            summary[m] = {'withheld': int(sum(withheld)),
                          'large_errors': int((e > LARGE).sum()),
                          'large_errors_stopped': int(sum(w and x > LARGE for w, x in zip(withheld, e))),
                          'good_figures': int((e <= GOOD).sum()),
                          'good_figures_withheld': int(sum(w and x <= GOOD for w, x in zip(withheld, e))),
                          'mean_error_shown': float(e[~np.array(withheld)].mean()) if not all(withheld) else None}
        out['cohorts'][cohort] = {'summary': summary, 'recordings': rows}
        print(cohort, json.dumps(summary), flush=True)
    (ROOT / 'results/shift_guard').mkdir(parents=True, exist_ok=True)
    (ROOT / 'results/shift_guard/shift_guard_eval.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
