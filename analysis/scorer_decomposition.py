"""Arm B of the stage 0 pre-registration: how much of the external gap belongs to the reference.

Five sleep technologists scored every DOD-H and DOD-O recording, and both sets of per-scorer
hypnograms are published in Dreem's `dreem-learning-evaluation` repository. That makes two things
measurable. On DOD-H, where this project already has model predictions, whether the models fail on
the epochs the humans also disagree about. On both cohorts, whether the humans agree less on apnoea
patients than on healthy sleepers, which would mean part of any model drop between the two belongs
to the reference rather than the model.

Hypotheses, thresholds and this analysis were fixed in PREREGISTRATION.md before it was run.

Usage:
    python analysis/scorer_decomposition.py <path to dreem-learning-evaluation/scorers>
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/scorer_decomposition'
STAGES = ['W', 'N1', 'N2', 'N3', 'REM']
MODELS = ['v2', 'cnn', 'yasa']
RESAMPLES, SEED = 10_000, 20261210


def load_scorers(scorer_dir, cohort):
    """{record: (5, n_epochs) int array}. -1 marks an epoch a scorer left unscored."""
    base = Path(scorer_dir) / cohort
    names = sorted(p.name for p in base.iterdir() if p.is_dir())
    assert len(names) == 5, names
    records = sorted(p.stem for p in (base / names[0]).glob('*.json'))
    out = {}
    for rec in records:
        hyps = [np.array(json.loads((base / n / f'{rec}.json').read_text()), dtype=int) for n in names]
        length = min(len(h) for h in hyps)
        out[rec] = np.stack([h[:length] for h in hyps])
    return out


def consensus_and_agreement(hyps):
    """Majority label per epoch and how many of the five scorers match it.

    Ties and epochs where fewer than three scorers gave a stage are marked unusable (-1).
    """
    n = hyps.shape[1]
    label, agree = np.full(n, -1), np.zeros(n, int)
    for i in range(n):
        votes = hyps[:, i]
        valid = votes[(votes >= 0) & (votes < 5)]
        if len(valid) < 3:
            continue
        counts = np.bincount(valid, minlength=5)
        top = counts.max()
        if (counts == top).sum() > 1:          # a tie has no majority label
            continue
        label[i] = int(counts.argmax())
        agree[i] = int(top)
    return label, agree


def pairwise_kappa(hyps):
    """Mean Cohen's kappa over the ten scorer pairs, on epochs both members of the pair scored."""
    ks = []
    for a, b in combinations(range(5), 2):
        m = (hyps[a] >= 0) & (hyps[a] < 5) & (hyps[b] >= 0) & (hyps[b] < 5)
        if m.sum() > 30:
            ks.append(cohen_kappa_score(hyps[a][m], hyps[b][m]))
    return float(np.mean(ks))


def boot_mean(values, rng):
    v = np.array(values, float)
    draws = v[rng.integers(0, len(v), size=(RESAMPLES, len(v)))].mean(axis=1)
    return {'mean': float(v.mean()), 'ci95': [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            'people': len(v)}


def boot_two_sample(a, b, rng):
    """Mean(a) - mean(b) for two independent groups of people."""
    a, b = np.array(a, float), np.array(b, float)
    da = a[rng.integers(0, len(a), size=(RESAMPLES, len(a)))].mean(axis=1)
    db = b[rng.integers(0, len(b), size=(RESAMPLES, len(b)))].mean(axis=1)
    d = da - db
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {'difference': float(a.mean() - b.mean()),
            'ci95': [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            'p_two_sided': float(min(1.0, p)), 'n_a': len(a), 'n_b': len(b)}


def holm(pairs):
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(sorted(pairs.items(), key=lambda kv: kv[1])):
        prev = max(prev, min(1.0, (len(pairs) - i) * p))
        out[k] = prev
    return out


def main(scorer_dir):
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    cohorts = {c: load_scorers(scorer_dir, c) for c in ('dodh', 'dodo')}

    # ---- per-recording scorer agreement, both cohorts (B5, B6) ----
    agreement, unanimity, per_stage = {}, {}, {}
    for cohort, recs in cohorts.items():
        agreement[cohort], unanimity[cohort] = {}, {}
        stage_hits = np.zeros((5, 2))                       # unanimous, usable, per stage
        for rec, hyps in recs.items():
            label, agree = consensus_and_agreement(hyps)
            usable = label >= 0
            agreement[cohort][rec] = pairwise_kappa(hyps)
            unanimity[cohort][rec] = float((agree[usable] == 5).mean())
            for s in range(5):
                m = usable & (label == s)
                stage_hits[s] += [(agree[m] == 5).sum(), m.sum()]
        per_stage[cohort] = {STAGES[s]: {'unanimous_share': float(stage_hits[s, 0] / max(stage_hits[s, 1], 1)),
                                         'epochs': int(stage_hits[s, 1])} for s in range(5)}

    b5 = {'mean_pairwise_kappa': {c: boot_mean(list(agreement[c].values()), rng) for c in cohorts},
          'unanimous_epoch_share': {c: boot_mean(list(unanimity[c].values()), rng) for c in cohorts},
          'dodh_minus_dodo': {
              'mean_pairwise_kappa': boot_two_sample(list(agreement['dodh'].values()),
                                                     list(agreement['dodo'].values()), rng),
              'unanimous_epoch_share': boot_two_sample(list(unanimity['dodh'].values()),
                                                       list(unanimity['dodo'].values()), rng)}}

    # ---- the models against the scorers, DOD-H only (B1 to B4) ----
    lab = json.loads((ROOT / 'results/external_dodh/predictions/labels_and_grid.json').read_text())
    pred = json.loads((ROOT / 'results/external_dodh/predictions/predictions.json').read_text())
    records = sorted(lab)
    assert set(records) <= set(cohorts['dodh']), 'record ids do not line up'

    split, unanimous_only, vs_scorer, stage_recall = {m: [] for m in MODELS}, {m: [] for m in MODELS}, \
        {m: [] for m in MODELS}, {m: np.zeros((5, 2)) for m in MODELS}
    for rec in records:
        hyps = cohorts['dodh'][rec]
        ref, good = np.array(lab[rec]['reference']), np.array(lab[rec]['good'], bool)
        label, agree = consensus_and_agreement(hyps)
        n = min(len(ref), len(label))
        ref, good, label, agree = ref[:n], good[:n], label[:n], agree[:n]
        base = good & (ref >= 0) & (ref < 5) & (label >= 0)
        hard, easy = base & (agree <= 3), base & (agree == 5)
        for m in MODELS:
            p = np.array(pred[m][rec])[:n]
            wrong = p != ref
            if hard.sum() > 20 and easy.sum() > 20:
                split[m].append([float(wrong[hard].mean()), float(wrong[easy].mean())])
                unanimous_only[m].append(float(wrong[easy].mean()))
            ks = [cohen_kappa_score(hyps[s][:n][base & (hyps[s][:n] >= 0) & (hyps[s][:n] < 5)],
                                    p[base & (hyps[s][:n] >= 0) & (hyps[s][:n] < 5)])
                  for s in range(5)]
            vs_scorer[m].append([float(np.mean(ks)),
                                 float(cohen_kappa_score(ref[base], p[base]))])
            for s in range(5):
                mm = base & (ref == s)
                stage_recall[m][s] += [(p[mm] == s).sum(), mm.sum()]

    b1 = {m: {'error_when_three_or_fewer_agree': boot_mean([x[0] for x in split[m]], rng),
              'error_when_all_five_agree': boot_mean([x[1] for x in split[m]], rng),
              'ratio': float(np.mean([x[0] for x in split[m]]) / max(np.mean([x[1] for x in split[m]]), 1e-9)),
              'verdict': 'supported' if np.mean([x[0] for x in split[m]]) >=
                         2 * np.mean([x[1] for x in split[m]]) else 'not supported'} for m in MODELS}
    b2 = {m: {'error_on_unanimous_epochs': boot_mean(unanimous_only[m], rng),
              'verdict': 'supported' if np.mean(unanimous_only[m]) >= 0.10 else 'not supported'}
          for m in ['v2', 'cnn']}
    stage_agree = [per_stage['dodh'][s]['unanimous_share'] for s in STAGES]
    b3 = {}
    for m in MODELS:
        rec_by_stage = [float(stage_recall[m][s][0] / max(stage_recall[m][s][1], 1)) for s in range(5)]
        rho = float(np.corrcoef(np.argsort(np.argsort(stage_agree)), np.argsort(np.argsort(rec_by_stage)))[0, 1])
        b3[m] = {'stage_recall': dict(zip(STAGES, [round(r, 3) for r in rec_by_stage])),
                 'spearman_with_human_agreement': rho,
                 'verdict': 'supported' if rho > 0.5 else 'not supported'}
    b4, raw_p = {}, {}
    for m in MODELS:
        d = [x[0] - x[1] for x in vs_scorer[m]]
        b4[m] = boot_mean(d, rng) | {
            'mean_kappa_vs_individual_scorers': float(np.mean([x[0] for x in vs_scorer[m]])),
            'kappa_vs_consensus': float(np.mean([x[1] for x in vs_scorer[m]])),
            'verdict': 'supported' if np.mean(d) < 0 else 'not supported'}
        draws = np.array(d)[rng.integers(0, len(d), size=(RESAMPLES, len(d)))].mean(axis=1)
        raw_p[m] = float(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean())))
    for m, p in holm(raw_p).items():
        b4[m]['p_holm'] = p

    result = {'status': 'CONFIRMATORY for B1 to B6, pre-registered 10 December 2026 before any was run',
              'resamples': RESAMPLES, 'seed': SEED,
              'scorer_source': 'Dreem-Organization/dreem-learning-evaluation, scorers/',
              'recordings': {c: len(v) for c, v in cohorts.items()},
              'B1_errors_concentrate_where_scorers_disagree': b1,
              'B2_errors_remain_where_scorers_are_unanimous': b2,
              'B3_stage_order_matches_human_agreement': b3,
              'B4_harder_against_one_human_than_their_consensus': b4,
              'B5_humans_agree_less_on_patients': b5,
              'B6_agreement_per_stage': per_stage,
              'per_recording_pairwise_kappa': agreement}
    (OUT / 'scorer_decomposition.json').write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ('per_recording_pairwise_kappa', 'B6_agreement_per_stage')}, indent=1))
    print(json.dumps(per_stage, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
