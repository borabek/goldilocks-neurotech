"""Age and sex of the CAP records Arm C scored.

The arm's report() looked for age and sex in the annotation headers, found none, and the write-ups
said the database carries none. It does: PhysioNet publishes them for every record in a separate
spreadsheet, gender-age.xlsx (capslpdb 1.0.0, ODC-BY), copied for the healthy and RBD records into
data/external_cap/demographics.csv. This script summarises the records the arm scored and applies the
registered age rule: a mean gap over ten years makes C3 an age-and-disorder difference.

Usage: python analysis/rbd_arm_ages.py      (writes results/rbd_arm/demographics.json)
"""
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARM = ROOT / 'results/rbd_arm'
LIMIT = 10


def main():
    people = {r['record']: r for r in csv.DictReader(open(ROOT / 'data/external_cap/demographics.csv'))}
    scored = sorted(p.stem for p in ARM.glob('*.json') if re.fullmatch(r'(n|rbd)\d+', p.stem))
    out = {'source': 'https://physionet.org/content/capslpdb/1.0.0/ gender-age.xlsx', 'groups': {}}
    for group, prefix in (('control', 'n'), ('rbd', 'rbd')):
        rs = [people[s] for s in scored if re.fullmatch(prefix + r'\d+', s)]
        age = np.array([int(r['age']) for r in rs])
        out['groups'][group] = {'n': len(rs), 'women': sum(r['sex'] == 'F' for r in rs),
                                'men': sum(r['sex'] == 'M' for r in rs), 'age_mean': float(age.mean()),
                                'age_min': int(age.min()), 'age_max': int(age.max())}
    gap = out['groups']['rbd']['age_mean'] - out['groups']['control']['age_mean']
    out['age_gap_years'] = gap
    out['registered_limit_years'] = LIMIT
    out['c3_confounded_with_age'] = bool(abs(gap) > LIMIT)
    (ARM / 'demographics.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
