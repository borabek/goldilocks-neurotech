"""Write paper/numbers.tex and paper/table1.tex from the result files.

Every number in a table, and the headline numbers in the text, is a \\val{group}{item}{field} macro
defined here from a JSON path, so the paper cannot drift from the results. scripts/verify_claims.py
expands these macros and checks the rest of the text.

Usage: python paper/make_numbers.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper'
DS = ['boas', 'sleep_edf', 'dodh', 'hmc']
DS_NAME = {'boas': 'BOAS', 'sleep_edf': 'Sleep-EDF', 'dodh': 'DOD-H', 'hmc': 'HMC'}
MODEL_NAME = {'yasa': 'YASA', 'v2': 'v2', 'cnn': 'CNN', 'cnn_balanced': 'CNN, balanced'}


def load(p):
    return json.loads((ROOT / p).read_text())


def get(obj, path):
    for k in path.split('/'):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def render_markdown(defs):
    """Fill every <file>.md.in template, so a figure in a markdown page is tied to a result field.

    The paper's figures go through \\val macros and cannot drift from the results. Figures typed by
    hand into a README or an abstract had no such tie, and the claim check could not supply one:
    with tens of thousands of numbers across the result files, a made-up three-decimal figure
    matches one of them about 96 times in 100, which scripts/verify_claims.py now measures and
    reports. A template closes that hole for the pages that carry the headline numbers: a
    {{group@item@field}} placeholder is replaced by the same value the paper's macro would print,
    and verify_claims re-renders every template and fails if a rendered page has drifted from it.
    """
    import re
    written = []
    for tpl in sorted([*ROOT.glob('**/*.md.in'), *ROOT.glob('site/*.html.in')]):
        if any(part in ('.git', 'node_modules') for part in tpl.parts):
            continue
        missing = []

        def sub(m):
            key = m.group(1)
            if key not in defs:
                missing.append(key)
                return m.group(0)
            return defs[key]

        out = re.sub(r'\{\{([a-zA-Z0-9_@.]+)\}\}', sub, tpl.read_text())
        if missing:
            raise SystemExit(f'{tpl}: no such value: ' + ', '.join(sorted(set(missing))))
        target = tpl.with_suffix('')
        header = ('<!-- Generated from ' + tpl.name + ' by paper/make_numbers.py. '
                  'Edit the template, not this file. -->\n')
        if target.suffix == '.html':          # a comment may not come before the doctype in every browser
            out = out.replace('<html lang="en">\n', '<html lang="en">\n' + header, 1)
            header = ''
        target.write_text(header + out)
        written.append(str(target.relative_to(ROOT)))
    if written:
        print('rendered', ', '.join(written))


def main():
    defs = {}

    def put(key, value, nd=3):
        defs[key] = f'{value:.{nd}f}' if isinstance(value, float) else str(value)

    bench = load('results/paper/benchmark.json')
    t = bench['table']
    for ds in DS:
        for m in t[ds]:
            for k in ['kappa', 'macro_f1', 'wake_f1', 'wake_recall', 'tst_error_minutes']:
                nd = 1 if k == 'tst_error_minutes' else 3
                put(f'{ds}@{m}@{k}', t[ds][m][k]['mean'], nd)
                put(f'{ds}@{m}@{k}_lo', t[ds][m][k]['ci95'][0], nd)
                put(f'{ds}@{m}@{k}_hi', t[ds][m][k]['ci95'][1], nd)
    for ds, r in bench['ranking']['datasets'].items():
        put(f'rank@{ds}@tau', r['kendall_tau_kappa'], 2)
        put(f'rank@{ds}@p', r['p_value'], 2)
        put(f'rank@{ds}@bestrank', r['boas_best_rank_here'], 0)

    for ds in ['dodh', 'hmc']:
        put(f'gain@{ds}@q75', load(f'results/external_{ds}/metrics.json')['gains']['gains']['q75'], 2)
    rx = load('results/paper/ranking_extended.json')
    put('rankx@all@models', len(rx['models']), 0)
    for ds, r in rx['ranking'].items():
        put(f'rankx@{ds}@tau', r['kendall_tau_kappa'], 2)
        put(f'rankx@{ds}@tau_lo', r['tau_ci95'][0], 2)
        put(f'rankx@{ds}@tau_hi', r['tau_ci95'][1], 2)
        put(f'rankx@{ds}@bestrank', r['boas_best_rank_here'], 0)
        put(f'rankx@{ds}@p', r['p_value'], 2)
        put(f'rankx@{ds}@yasadiff', r['yasa_minus_best_headband_kappa']['mean_difference'], 3)
        put(f'rankx@{ds}@yasadiff_lo', r['yasa_minus_best_headband_kappa']['ci95'][0], 3)
        put(f'rankx@{ds}@yasadiff_hi', r['yasa_minus_best_headband_kappa']['ci95'][1], 3)
    for k, v in rx['five_seeds']['ranges'].items():
        put(f'seeds@{k}@min', v['min'], 3 if k == 'boas_kappa' else 2)
        put(f'seeds@{k}@max', v['max'], 3 if k == 'boas_kappa' else 2)
    d4 = load('results/derivation_arm/derivation_arm.json')['D4']
    for pair in ('dodh_v2_vs_cnn', 'dodo_v2_vs_cnn'):
        put(f'der@{pair}@rho', d4[pair]['rho'], 2)
    c6 = load('results/rbd_arm/c6_confusion.json')
    for grp, e in c6['groups'].items():
        put(f'c6@{grp}@records', e['records'], 0)
        for m, st in e['models'].items():
            put(f'c6@{grp}@{m}_rem_to_n2w', st['rem_called_n2_or_wake_share'], 2)
            put(f'c6@{grp}@{m}_rem_epochs', st['reference_rem_epochs'], 0)
    ages = load('results/rbd_arm/demographics.json')
    put('rbd@age@gap', ages['age_gap_years'], 0)
    put('rbd@age@limit', ages['registered_limit_years'], 0)
    for grp, e in ages['groups'].items():
        put(f'rbd@age@{grp}_mean', e['age_mean'], 0)
        for f in ('women', 'men', 'n'):
            put(f'rbd@age@{grp}_{f}', e[f], 0)
    ss = load('results/paper/seed_spread.json')
    for grp, key in (('seeds5', 'registered_five'), ('seeds20', 'all_twenty')):
        for k, v in ss[key].items():
            dp = 3 if k == 'boas_kappa' else 2
            for f in ('min', 'max', 'range', 'mean', 'sd'):
                put(f'{grp}@{k}@{f}', v[f], dp if f != 'sd' else 3)
            put(f'{grp}@{k}@n', v['n'], 0)
    sr = ss['rule']['same_rule_over_twenty']
    put('seeds20@rule@boas_range_ratio', sr['boas_range_ratio'], 0)
    sl = ss['seed_level_ranking']
    put('seeds20@rank@tau', sl['kendall_tau'], 2)
    put('seeds20@rank@tau_lo', sl['tau_ci95'][0], 2)
    put('seeds20@rank@tau_hi', sl['tau_ci95'][1], 2)
    put('seeds20@rank@p', sl['kendall_p'], 2)
    for w in ('highest_boas', 'lowest_boas'):
        b = sl['best_and_worst'][w]
        put(f'seeds20@{w}@seed', b['seed'], 0)
        put(f'seeds20@{w}@boas_kappa', b['boas_kappa'], 3)
        put(f'seeds20@{w}@wake', b['sleep_edf_wake_recall'], 2)
    for k in ('boas_kappa', 'sleep_edf_wake_recall'):
        put(f'seeds20@{k}@cv', sl['relative_spread'][k]['cv_pct'], 0)
    bb = load('results/paper/bitbrain_attempt.json')
    put('bb@w@v2', bb['chosen_w_v2'], 1)
    for mask in ['all_scored', 'vendor_covered']:
        for m, s in bb['test'][mask].items():
            put(f'bb@{mask}@{m}', s['mean'])
            put(f'bb@{mask}@{m}_lo', s['ci95'][0])
            put(f'bb@{mask}@{m}_hi', s['ci95'][1])
    for k, s in bb['paired'].items():
        put(f'bb@paired@{k}', s['mean_difference'])
        put(f'bb@paired@{k}_lo', s['ci95'][0])
        put(f'bb@paired@{k}_hi', s['ci95'][1])

    psg = load('results/boas_psg/boas_psg_result.json')
    for inp, vals in psg['means'].items():
        for m, d in vals.items():
            for k in ['kappa', 'macro_f1', 'wake_recall', 'tst_error_minutes']:
                put(f'psg@{inp}_{m}@{k}', d[k], 1 if k == 'tst_error_minutes' else 3)
    for m, d in psg['primary_paired_kappa_change'].items():
        put(f'psg@{m}@change', d['mean'])
        put(f'psg@{m}@change_lo', d['ci95'][0])
        put(f'psg@{m}@change_hi', d['ci95'][1])
        put(f'psg@{m}@p_holm', d['p_holm'], 2)
    for k, d in [('yasa', psg['yasa_paired_kappa_change']), ('gaincal', psg['gain_calibration_change'])]:
        put(f'psg@{k}@change', d['mean'])
        put(f'psg@{k}@change_lo', d['ci95'][0])
        put(f'psg@{k}@change_hi', d['ci95'][1])
    for m, d in psg['placement_central_minus_frontal'].items():
        put(f'psg@place_{m}@change', d['mean'])
        put(f'psg@place_{m}@change_lo', d['ci95'][0])
        put(f'psg@place_{m}@change_hi', d['ci95'][1])
    for m, d in psg['matched_epochs_check']['paired_kappa_change'].items():
        put(f'psg@matched_{m}@change', d['mean'])
        put(f'psg@matched_{m}@change_lo', d['ci95'][0])
        put(f'psg@matched_{m}@change_hi', d['ci95'][1])
    put('psg@matched@epochs', psg['matched_epochs_check']['shared_epochs'], 0)
    put('psg@all@people', len(psg['people']), 0)
    put('psg@all@gain', psg['gains_q75']['psg_frontal'], 2)
    put('psg@guard@amplitude', psg['guard']['psg_frontal']['flags_fired']['amplitude'], 0)

    pop = load('results/population_arm/population_arm.json')
    for group, vals in pop['means'].items():
        for m, d in vals.items():
            for k in ['kappa', 'macro_f1', 'wake_recall', 'rem_recall', 'tst_error_minutes']:
                put(f'pop@{group}_{m}@{k}', d[k], 1 if k == 'tst_error_minutes' else 3)
    for m, d in pop['primary_healthy_minus_patients_frontal'].items():
        put(f'pop@{m}@change', d['difference'])
        put(f'pop@{m}@change_lo', d['ci95'][0])
        put(f'pop@{m}@change_hi', d['ci95'][1])
        put(f'pop@{m}@p', d['p_two_sided'], 2)
    for m, d in pop['exploratory_derivation_paired_dodh'].items():
        put(f'pop@deriv_{m}@change', d['common_minus_fp'])
        put(f'pop@deriv_{m}@change_lo', d['ci95'][0])
        put(f'pop@deriv_{m}@change_hi', d['ci95'][1])
        put(f'pop@deriv_{m}@p', d['p_two_sided'], 2)
    for cohort, md in pop['placement_frontal_minus_central'].items():
        for m, d in md.items():
            put(f'pop@place_{cohort}_{m}@change', d['difference'])
    for g, d in pop['guard'].items():
        put(f'pop@guard_{g}@amplitude', d['amplitude'], 0)
        put(f'pop@guard_{g}@recordings', d['recordings'], 0)
    put('pop@all@healthy', pop['recordings']['dodh_frontal'], 0)
    put('pop@all@patients', pop['recordings']['dodo_frontal'], 0)

    sc = load('results/scorer_decomposition/scorer_decomposition.json')
    for m, d in sc['B1_errors_concentrate_where_scorers_disagree'].items():
        put(f'sc@{m}@hard', d['error_when_three_or_fewer_agree']['mean'])
        put(f'sc@{m}@easy', d['error_when_all_five_agree']['mean'])
        put(f'sc@{m}@easy_pct', round(100 * d['error_when_all_five_agree']['mean']), 0)
        put(f'sc@{m}@ratio', d['ratio'], 1)
    for m, d in sc['B4_harder_against_one_human_than_their_consensus'].items():
        put(f'sc@{m}@individual', d['mean_kappa_vs_individual_scorers'])
        put(f'sc@{m}@consensus', d['kappa_vs_consensus'])
    for cohort, md in sc['B6_agreement_per_stage'].items():
        for stage, d in md.items():
            put(f'sc@{cohort}_{stage}@unanimous', d['unanimous_share'])
    for k in ['dodh', 'dodo']:
        put(f'sc@{k}@pairwise', sc['B5_humans_agree_less_on_patients']['mean_pairwise_kappa'][k]['mean'])

    # The whole external drop, so the decomposition's last row is tied to a result like the rest.
    add_file = ROOT / 'results/additivity/additivity.json'
    if add_file.exists():
        d = json.loads(add_file.read_text())
        for name, v in d['models'].items():
            put(f'add@{name}@sum', v['sum_of_sizes'])
            put(f'add@{name}@sum_lo', v['sum_lo'])
            put(f'add@{name}@sum_hi', v['sum_hi'])
            put(f'add@{name}@gap', v['whole_drop'])
            put(f'add@{name}@unexplained', v['unexplained'])
            put(f'add@{name}@share_pct', round(100 * v['share_explained']), 0)
        for m, v in d['derivation_by_cohort'].items():
            put(f'add@{m}@spread_healthy', v['healthy_mean_spread'])
            put(f'add@{m}@spread_patients', v['patient_mean_spread'])
            put(f'add@{m}@spread_diff', v['difference'])
            put(f'add@{m}@spread_lo', v['lo'])
            put(f'add@{m}@spread_hi', v['hi'])

    # Arm C, the RBD arm on CAP. The gate failed, so every number here is read through that.
    rbd_file = ROOT / 'results/rbd_arm/summary.json'
    if rbd_file.exists():
        d = json.loads(rbd_file.read_text())
        put('rbd@gate@rem_recall', d['gate']['rem_recall'], 2)
        put('rbd@gate@kappa', d['gate']['kappa'], 2)
        put('rbd@gate@passing', len(d['gate_result']['models_passing']), 0)
        for g, v in d['by_group'].items():
            put(f'rbd@{g}@n', v['n'], 0)
            put(f'rbd@{g}@amplitude_fired', v['guard']['amplitude'], 0)
            for m in ('v2', 'v2_gain_q75', 'cnn', 'yasa'):
                for k in ('kappa', 'rem_recall', 'macro_f1'):
                    lo, hi = v[m][k][1], v[m][k][2]
                    put(f'rbd@{g}_{m}@{k}', v[m][k][0])
                    put(f'rbd@{g}_{m}@{k}_lo', lo)
                    put(f'rbd@{g}_{m}@{k}_hi', hi)
        for name, v in d['tests'].items():
            put(f'rbd@{name.lower()}@change', v['difference'])
            put(f'rbd@{name.lower()}@change_lo', v['lo'])
            put(f'rbd@{name.lower()}@change_hi', v['hi'])
    skl_file = ROOT / 'results/v2/sklearn_version_check.json'
    if skl_file.exists():
        d = json.loads(skl_file.read_text())
        put('skl@check@people', d['people'], 0)
        put('skl@check@epochs', d['epochs_compared_rows'], 0)
        put('skl@check@differing', d['epochs_differing_rows'], 0)

    dup_file = ROOT / 'results/rbd_arm/duplicate_check.json'
    if dup_file.exists():
        d = json.loads(dup_file.read_text())
        put('rbd@dup@agreement', d['hypnogram_agreement_share'])
        put('rbd@dup@epochs', d['epochs_compared'], 0)
        put('rbd@dup@differing', d['hypnogram_epochs_differing_rows'], 0)
        put('rbd@dup@samples', d['samples'], 0)

    rem_file = ROOT / 'results/rbd_arm/remaining_predictions.json'
    if rem_file.exists():
        for name, v in json.loads(rem_file.read_text())['tests'].items():
            if name.startswith('C1_'):
                put(f'rbd@{name.lower()}@change', v['cap_minus_dodh'])
                put(f'rbd@{name.lower()}@change_lo', v['lo'])
                put(f'rbd@{name.lower()}@change_hi', v['hi'])
            if name == 'C4_amplitude':
                put('rbd@c4@cap_share_pct', round(100 * v['cap_share']), 0)
                put('rbd@c4@dodh_share_pct', round(100 * v['dodh_share']), 0)
            if name == 'C5':
                for m, c in v['changes'].items():
                    put(f'rbd@c5_{m}@change', c['change'])

    gap_table = json.loads((ROOT / 'results/paper/benchmark.json').read_text())['table']
    for name, key in (('v2', 'v2'), ('cnn', 'cnn')):
        put(f'gap@{name}@value',
            gap_table['boas'][key]['kappa']['mean'] - gap_table['dodh'][key]['kappa']['mean'])
        put(f'gap@{name}@boas', gap_table['boas'][key]['kappa']['mean'])
        put(f'gap@{name}@dodh', gap_table['dodh'][key]['kappa']['mean'])

    hc = ROOT / 'results/human_ceiling/human_ceiling.json'
    if hc.exists():
        d = json.loads(hc.read_text())
        for name, c in d['cohorts'].items():
            put(f'hc@{name}@low', c['lowest_scorer'])
            put(f'hc@{name}@high', c['highest_scorer'])
            put(f'hc@{name}@mean', c['mean_over_records']['mean'])
            put(f'hc@{name}@lo', c['mean_over_records']['lo'])
            put(f'hc@{name}@hi', c['mean_over_records']['hi'])
            put(f'hc@{name}@n', c['records'], 0)

    arm_d = ROOT / 'results/derivation_arm/derivation_arm.json'
    if arm_d.exists():
        d = json.loads(arm_d.read_text())
        for g, v in d['by_group'].items():
            for m, mv in v.items():
                if isinstance(mv, dict):
                    for k, x in mv.items():
                        put(f'der@{g}_{m}@{k}', x)
            put(f'der@{g}@n', v['n'], 0)
        for g, v in d['spread'].items():
            put(f'der@{g}@spread', v['spread'])
            put(f'der@{g}@spread_lo', v['lo'])
            put(f'der@{g}@spread_hi', v['hi'])
            defs[f'der@{g}@best'] = v['best'].replace('_', '-')
            defs[f'der@{g}@worst'] = v['worst'].replace('_', '-')
        for g, v in d['D2'].items():
            put(f'der@d2_{g}@rho', v['rho'], 2)
            put(f'der@d2_{g}@p', v['p'], 3)
        for g, v in d['D3'].items():
            put(f'der@d3_{g}@rho', v['rho'], 2)
            put(f'der@d3_{g}@p', v['p'], 3)
        for g, v in d['D5'].items():
            put(f'der@d5_{g}@mean', v['mean'])
            put(f'der@d5_{g}@lo', v['lo'])
            put(f'der@d5_{g}@hi', v['hi'])
            defs[f'der@d5_{g}@best'] = v['best'].replace('_', '-')

    lines = ['% Generated by paper/make_numbers.py from the result files. Do not edit by hand.',
             '\\makeatletter']
    for k in sorted(defs):
        lines.append(f'\\expandafter\\def\\csname val@{k}\\endcsname{{{defs[k]}}}')
    lines += ['\\makeatother',
              '\\newcommand{\\val}[3]{\\csname val@#1@#2@#3\\endcsname}']
    (OUT / 'numbers.tex').write_text('\n'.join(lines) + '\n')

    # Table 1
    rows = ['% Generated by paper/make_numbers.py. Do not edit by hand.',
            '\\begin{tabular}{llcccc}', '\\toprule',
            'Dataset & Model & Kappa & Macro-F1 & Wake F1 & Sleep-time error (min) \\\\', '\\midrule']
    for i, ds in enumerate(DS):
        for j, m in enumerate(bench['main_table_models']):
            cells = []
            for k in ['kappa', 'macro_f1', 'wake_f1', 'tst_error_minutes']:
                cells.append(f'\\val{{{ds}}}{{{m}}}{{{k}}} '
                             f'{{\\scriptsize[\\val{{{ds}}}{{{m}}}{{{k}_lo}}, \\val{{{ds}}}{{{m}}}{{{k}_hi}}]}}')
            name = DS_NAME[ds] if j == 0 else ''
            rows.append(f'{name} & {MODEL_NAME[m]} & ' + ' & '.join(cells) + ' \\\\')
        if i < len(DS) - 1:
            rows.append('\\midrule')
    rows += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'table1.tex').write_text('\n'.join(rows) + '\n')
    render_markdown(defs)
    print(len(defs), 'values written')


if __name__ == '__main__':
    main()
