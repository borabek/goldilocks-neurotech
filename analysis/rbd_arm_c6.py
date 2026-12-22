#!/usr/bin/env python3
"""C6 of the CAP arm: the confusion matrix per group, and the share of reference REM
epochs called N2 or wake.

Registered as descriptive, with no threshold, in the Arm C pre-registration. The paper
states that C6 is in the result files; this script is what puts it there. It reads the
per-record predictions the arm already saved and adds no new modelling choice.

Writes results/rbd_arm/c6_confusion.json.
"""
import json
import pathlib

import numpy as np

from rbd_arm import STAGES

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM = ROOT / 'results' / 'rbd_arm'
MODELS = ['v2', 'v2_gain_q75', 'cnn', 'yasa']
OUT = ARM / 'c6_confusion.json'


def main():
    records = sorted(p for p in ARM.glob('*.json')
                     if p.name not in {'summary.json', 'remaining_predictions.json',
                                       'duplicate_check.json', 'environment.json',
                                       OUT.name})
    groups = {}
    for p in records:
        d = json.loads(p.read_text())
        groups.setdefault(d['group'], []).append(d)

    report = {
        'what': ('C6, registered as descriptive with no threshold: the row-normalised confusion '
                 'matrix per group and the share of reference REM epochs called N2 or wake. '
                 'The gate of this arm closed, so none of this supports a claim about the '
                 'disorder; it is reported because it was registered. Recalls here are pooled '
                 'over epochs; the gate in summary.json averaged each person\'s own recall, so '
                 'the two sets of numbers differ by construction.'),
        'stages': STAGES,
        'groups': {},
    }

    for group in sorted(groups):
        recs = groups[group]
        entry = {'records': len(recs), 'models': {}}
        for model in MODELS:
            cm = np.zeros((len(STAGES), len(STAGES)), dtype=int)
            for d in recs:
                ref = np.asarray(d['reference'])
                pred = np.asarray(d['predictions'][model])
                good = np.asarray(d['good'], dtype=bool)
                keep = good & np.isin(ref, range(len(STAGES))) & np.isin(pred, range(len(STAGES)))
                for r, q in zip(ref[keep], pred[keep]):
                    cm[int(r), int(q)] += 1
            rows = cm.sum(axis=1)
            rem = STAGES.index('REM')
            rem_total = int(rows[rem])
            entry['models'][model] = {
                'epochs': int(cm.sum()),
                'confusion_counts': cm.tolist(),
                'confusion_row_normalised': [
                    [round(float(c) / r, 4) if r else None for c in row]
                    for row, r in zip(cm.tolist(), rows)
                ],
                'reference_rem_epochs': rem_total,
                'rem_called_n2_or_wake_share': (
                    round(float(cm[rem, STAGES.index('N2')] + cm[rem, STAGES.index('W')]) / rem_total, 4)
                    if rem_total else None),
                # Pooled over epochs, which is not how the gate measured REM recall: the gate
                # averaged each person's own recall. The two differ and neither is wrong; this
                # one belongs to the confusion matrix it is computed from.
                'rem_recall_epoch_pooled': round(float(cm[rem, rem]) / rem_total, 4) if rem_total else None,
            }
        report['groups'][group] = entry

    OUT.write_text(json.dumps(report, indent=1) + '\n')
    for group, e in report['groups'].items():
        print(f"{group} ({e['records']} records)")
        for m, s in e['models'].items():
            print(f"   {m:12s} REM->N2/W {s['rem_called_n2_or_wake_share']}  "
                  f"REM recall pooled {s['rem_recall_epoch_pooled']}  "
                  f"(n={s['reference_rem_epochs']})")
    print(f'\nwrote {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
