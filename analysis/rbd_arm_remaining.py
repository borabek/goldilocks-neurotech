"""Arm C predictions C1, C2, C4 and C5, which report() in rbd_arm.py did not compute.

rbd_arm.py was written and committed before any CAP file was downloaded. Its report() computes the
gate and the C3 two-sample tests, but the pre-registration also states C1, C2, C4 and C5, and the
function does not evaluate them. That omission was found after the arm had run. This script reads
the arm's own saved per-record output and the committed DOD-H per-person metrics, and applies the
thresholds exactly as the pre-registration states them, with the same bootstrap and the same seed.
It computes nothing the plan did not already fix: no threshold, direction or comparison is chosen
here.

    python analysis/rbd_arm_remaining.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
from rbd_arm import SEED, RESAMPLES, boot, two_sample          # same method, same seed

OUT = ROOT / 'results/rbd_arm'
HEADBAND = ['v2', 'cnn']
C2_THRESHOLD = 0.40          # PREREGISTRATION.md, Arm C, C2
C4_SHARE = 0.50              # "more than half the CAP records"


def main():
    rng = np.random.default_rng(SEED)
    arm = json.loads((OUT / 'summary.json').read_text())
    rows = arm['per_record']
    groups = {g: [r for r in rows if r['group'] == g] for g in ('control', 'rbd')}
    dodh = json.loads((ROOT / 'results/external_dodh/metrics.json').read_text())['per_person']
    guard_dodh = json.loads((ROOT / 'results/shift_guard/shift_guard_eval.json').read_text())
    guard_dodh = guard_dodh['cohorts']['dodh']['summary']

    out = {'seed': SEED, 'resamples': RESAMPLES, 'computed_after_the_arm_ran': True, 'tests': {}}

    # C1: CAP controls against DOD-H, per model. Supported if CAP is worse and the interval excludes zero.
    for m in HEADBAND + ['v2_gain_q75', 'yasa']:
        cap = [r[m]['kappa'] for r in groups['control']]
        ref = [v['kappa'] for v in dodh[m].values()] if m in dodh else None
        if ref is None:
            out['tests'][f'C1_{m}'] = {'skipped': f'{m} has no per-person DOD-H record'}
            continue
        t = two_sample(cap, ref, rng)
        out['tests'][f'C1_{m}'] = {
            'cap_control_mean': float(np.mean(cap)), 'dodh_mean': float(np.mean(ref)),
            'cap_minus_dodh': t['difference'], 'lo': t['lo'], 'hi': t['hi'],
            'p_two_sided': t['p_two_sided'],
            'verdict': ('supported' if t['hi'] < 0 else
                        'contradicted, CAP scores higher' if t['lo'] > 0 else 'inconclusive')}

    # C2: REM recall wholly below 0.40 for v2 and the CNN, in both groups.
    for g in ('control', 'rbd'):
        for m in HEADBAND:
            ci = boot([r[m]['rem_recall'] for r in groups[g]], rng)
            out['tests'][f'C2_{m}_{g}'] = {
                'rem_recall': ci[0], 'lo': ci[1], 'hi': ci[2], 'threshold': C2_THRESHOLD,
                'verdict': 'supported' if ci[2] < C2_THRESHOLD else 'not supported'}

    # C4: the amplitude rule on CAP, against its share on DOD-H.
    fired = sum(bool(r['guard']['flags']['amplitude']) for r in rows)
    share = fired / len(rows)
    dodh_share = guard_dodh['flags_fired']['amplitude'] / guard_dodh['recordings']
    out['tests']['C4_amplitude'] = {
        'cap_fired': fired, 'cap_records': len(rows), 'cap_share': round(share, 3),
        'dodh_share': round(dodh_share, 3),
        'per_group': {g: {'fired': sum(bool(r['guard']['flags']['amplitude']) for r in rs),
                          'n': len(rs)} for g, rs in groups.items()},
        'verdict_over_half': 'supported' if share > C4_SHARE else 'not supported',
        'verdict_more_than_dodh': 'supported' if share > dodh_share else 'not supported'}

    # C5: YASA's change from DOD-H to the CAP controls against the headband models' changes.
    changes = {}
    for m in HEADBAND + ['yasa']:
        if m not in dodh:
            continue
        cap = float(np.mean([r[m]['kappa'] for r in groups['control']]))
        ref = float(np.mean([v['kappa'] for v in dodh[m].values()]))
        changes[m] = {'dodh': ref, 'cap_control': cap, 'change': cap - ref}
    drops = {m: -v['change'] for m, v in changes.items()}      # positive means it lost ground
    out['tests']['C5'] = {
        'changes': changes,
        'verdict': ('supported' if 'yasa' in drops and all(drops['yasa'] < drops[m] for m in HEADBAND
                                                           if m in drops)
                    else 'not supported'),
        'note': 'A negative drop is a gain. The prediction assumes every model loses ground from '
                'DOD-H to CAP; read the changes before the verdict.'}

    (OUT / 'remaining_predictions.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out['tests'], indent=1))


if __name__ == '__main__':
    main()
