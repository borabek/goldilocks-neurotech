"""Build viewer v5: one self-contained HTML page (results/viewer/index.html) that shows every test
recording's hypnograms next to the shift guard's verdict, plus the ranking, seed and pre-registration
panels. Everything comes from result files in the repository; the page needs no network.

Usage: python src/make_viewer.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/viewer/index.html'
DS = [('boas', 'BOAS', 'Headband, held-out test people'), ('sleep_edf', 'Sleep-EDF', 'Fpz-Cz, 23-hour recordings (seen in development)'),
      ('dodh', 'DOD-H', 'Frontal PSG, healthy adults (pre-registered test)'), ('hmc', 'HMC', 'F4-M1, clinical sample (pre-registered test)')]
GUARD_COHORT = {'boas': 'boas_test', 'sleep_edf': 'sleep_edf', 'dodh': 'dodh', 'hmc': 'hmc'}


def load(p):
    return json.loads((ROOT / p).read_text())


def rle(seq, good):
    """Run-length string: stage digit (0 W, 1 N1, 2 N2, 3 N3, 4 REM) or '-' for unscored, then count."""
    s = ['-' if (not g or v < 0 or v > 4) else str(int(v)) for v, g in zip(seq, good)]
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(f'{s[i]}{j - i}')
        i = j
    return ' '.join(out)


def recordings():
    yasa = load('results/yasa/yasa_predictions.json')
    hist, ext = load('results/v2/historical_boas_predictions.json'), load('results/v2/external_predictions.json')
    cnn_boas, cnn_ext = load('results/cnn/cnn_predictions.json'), load('results/external_all/cnn_external_predictions.json')
    guard = load('results/shift_guard/shift_guard_eval.json')['cohorts']
    data = {}
    for ds, _, _ in DS:
        if ds == 'boas':
            src = {s: (r['reference'], r['good'], r['model'], cnn_boas[s], yasa['historical_boas'][s]) for s, r in hist.items()}
        elif ds == 'sleep_edf':
            src = {s: (r['reference'], r['good'], r['model'], cnn_ext[s], yasa['external'][s]) for s, r in ext.items()}
        else:
            lab = load(f'results/external_{ds}/predictions/labels_and_grid.json')
            pr = load(f'results/external_{ds}/predictions/predictions.json')
            src = {r: (v['reference'], v['good'], pr['v2'][r], pr['cnn'][r], pr['yasa'][r]) for r, v in lab.items()}
        g = {r['recording']: r for r in guard[GUARD_COHORT[ds]]['recordings']}
        rows = []
        for rec in sorted(src, key=lambda k: (len(k), k)):
            ref, good, v2, cnn, ya = (np.array(a) for a in src[rec])
            good = good.astype(bool) & (ref < 5)
            sleep = lambda p: int(np.sum(good & (p > 0) & (p < 5)) * 0.5)
            gr = g[rec]
            valid = ref < 5
            rows.append({'id': rec, 'n': int(len(ref)), 'scored': round(float(good.mean()), 3),
                         'mask': rle(good.astype(int), np.ones_like(good)),
                         'hyp': [rle(ref, valid), rle(v2, good), rle(cnn, good), rle(ya, good)],
                         'sleep': [sleep(ref), sleep(v2), sleep(cnn), sleep(ya)],
                         'hours': round(gr['hours'], 2), 'gain': round(gr['estimated_gain'], 2),
                         'beta': round(gr['beta_share'], 4), 'flags': gr['flags'], 'claim': gr['sleep_time_claim']})
        data[ds] = rows
    return data


def panels():
    b = load('results/paper/benchmark.json')
    g = load('results/boas_psg/boas_psg_result.json')
    models = ['yasa', 'v2', 'cnn', 'cnn_balanced']
    bench = {ds: {m: {k: round(b['table'][ds][m][k]['mean'], 3) for k in ['kappa', 'macro_f1', 'wake_recall', 'tst_error_minutes']}
                  for m in models} for ds, _, _ in DS}
    rank = {m: [round(b['table'][ds][m]['kappa']['mean'], 3) for ds, _, _ in DS] for m in b['ranking']['models'] + ['yasa']}
    rx = load('results/paper/ranking_extended.json')
    seeds = rx['five_seeds']['models']
    v = load('results/external_test_verdicts.json')['verdicts']
    verdicts = []
    for name, key in [('H1 macro-F1, v2 + gain vs v2', 'H1_macro_f1'), ('H1b sleep-time error and kappa', 'H1b_tst_and_kappa'),
                      ('H2 CNN wake recall', 'H2_cnn_wake')]:
        verdicts.append([name, v['dodh'][key]['verdict'], v['hmc'][key]['verdict']])
    env = load('results/shift_guard/envelope.json')
    g = load('results/boas_psg/boas_psg_result.json')
    psg = {'means': {k: {m: round(v['kappa'], 3) for m, v in d.items() if m in ('v2', 'cnn', 'yasa')}
                     for k, d in g['means'].items()},
           'change': {m: [round(d['mean'], 3), round(d['ci95'][0], 3), round(d['ci95'][1], 3)]
                      for m, d in (list(g['primary_paired_kappa_change'].items())
                                   + [('yasa', g['yasa_paired_kappa_change'])])},
           'place': {m: [round(d['mean'], 3), round(d['ci95'][0], 3), round(d['ci95'][1], 3)]
                     for m, d in g['placement_central_minus_frontal'].items()},
           'guard': g['guard']['psg_frontal']['flags_fired']['amplitude'],
           'people': len(g['people'])}
    pa = load('results/population_arm/population_arm.json')
    sc = load('results/scorer_decomposition/scorer_decomposition.json')
    da = load('results/derivation_arm/derivation_arm.json')
    ad = load('results/additivity/additivity.json')
    cell = lambda d, k='difference': [round(d[k], 3), round(d['ci95'][0], 3), round(d['ci95'][1], 3)]
    decomp = {
        'rows': [
            ['Recorder', cell(g['primary_paired_kappa_change']['v2'], 'mean'),
             cell(g['primary_paired_kappa_change']['cnn'], 'mean'), 'BOAS, same nights and labels'],
            ['Derivation, FP vs F3 pair', cell(pa['exploratory_derivation_paired_dodh']['v2'], 'common_minus_fp'),
             cell(pa['exploratory_derivation_paired_dodh']['cnn'], 'common_minus_fp'),
             'DOD-H, same nights, exploratory'],
            ['Derivation, widest of five', [da['spread']['dodh_v2']['spread'], da['spread']['dodh_v2']['lo'],
                                            da['spread']['dodh_v2']['hi']],
             [da['spread']['dodh_cnn']['spread'], da['spread']['dodh_cnn']['lo'], da['spread']['dodh_cnn']['hi']],
             'DOD-H, five derivations, registered'],
            ['Position', cell(pa['placement_frontal_minus_central']['dodh']['v2']),
             cell(pa['placement_frontal_minus_central']['dodh']['cnn']), 'DOD-H, frontal to central'],
            ['Population', cell(pa['primary_healthy_minus_patients_frontal']['v2']),
             cell(pa['primary_healthy_minus_patients_frontal']['cnn']), 'DOD-H against DOD-O'],
        ],
        'whole': [round(b['table']['boas']['v2']['kappa']['mean'] - b['table']['dodh']['v2']['kappa']['mean'], 3),
                  round(b['table']['boas']['cnn']['kappa']['mean'] - b['table']['dodh']['cnn']['kappa']['mean'], 3)],
        'unanimous_error': {m: round(d['error_on_unanimous_epochs']['mean'], 3)
                            for m, d in sc['B2_errors_remain_where_scorers_are_unanimous'].items()},
        'share': {m: round(100 * v['share_explained']) for m, v in ad['models'].items()}}
    return {'decomp': decomp, 'psg': psg, 'bench': bench, 'rank': rank, 'tau': {ds: round(rx['ranking'][ds]['kendall_tau_kappa'], 2) for ds in rx['ranking']},
            'tau8': {ds: round(b['ranking']['datasets'][ds]['kendall_tau_kappa'], 2) for ds in b['ranking']['datasets']},
            'seeds': {m: {k: round(x, 3) for k, x in s.items()} for m, s in seeds.items()},
            'verdicts': verdicts, 'envelope': env,
            'correction': ('Correction, 12 December 2026: two of the 25 DOD-H recordings were once scored against labels half an hour '
            'out of step with the signal. The numbers here are from the corrected run. DOD-O and the benchmark '
            'table were checked and are unaffected; see docs/CORRECTION_2026-12-12.md.')}


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Goldilocks viewer v5</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
/* VOICE clinical engineering datasheet; IDEA a polysomnography review station: one night at a time, the
   guard's verdict printed beside the trace; PICTURE the stacked hypnograms; COLOUR cobalt title strip,
   white sheet, black ink, one alarm red for withheld claims; TYPE Space Grotesk + Inter; LAYOUT title
   strip, dataset tabs, hypnograms left with verdict panel right, then evidence panels in a grid. */
:root{color-scheme:light dark;--bg:light-dark(#fff,#0a0d18);--ink:light-dark(#0b0d12,#e9ecf5);--mut:light-dark(#5b6170,#9aa3b8);
--line:light-dark(#d9deea,#252b3d);--zone:light-dark(#eef2ff,#121831);--cob:#1240e0;--red:#d7261b;--ok:light-dark(#0b7a43,#4cc38a)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
h1,h2,h3{font-family:"Space Grotesk",Inter,sans-serif;font-weight:600;line-height:1.08;margin:0}
.strip{background:var(--cob);color:#fff;padding:18px max(5vw,16px)}.strip h1{font-size:clamp(26px,4vw,40px);text-wrap:balance}
.strip p{margin:6px 0 0;max-width:70ch;opacity:.9}
.band{padding:clamp(20px,3vw,40px) max(5vw,16px);max-width:1240px;margin:0 auto}
.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}.tabs button,.recs button{font:inherit;cursor:pointer;border:1px solid var(--line);background:var(--bg);color:var(--ink);border-radius:8px;min-height:44px;padding:8px 14px}
.tabs button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
button:focus-visible,select:focus-visible{outline:3px solid var(--cob);outline-offset:2px}
.sub{color:var(--mut);margin:0 0 12px}
.main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:18px}@media(max-width:860px){.main{grid-template-columns:minmax(0,1fr)}}
.sheet{border:1px solid var(--line);border-radius:10px;padding:14px;background:var(--bg)}
.pick{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px}select{font:16px Inter,sans-serif;min-height:44px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);padding:6px 10px;max-width:100%}
.fig{position:relative;min-height:340px}.fig>svg{position:absolute;inset:0;width:100%;height:100%}
.verdict h3{font-size:20px;margin-bottom:6px}.pill{display:inline-block;border-radius:999px;padding:2px 10px;font-size:13px;font-weight:600}
.pill.ok{background:color-mix(in srgb,var(--ok) 16%,transparent);color:var(--ok)}.pill.no{background:color-mix(in srgb,var(--red) 14%,transparent);color:var(--red)}
.pill.wait{background:var(--zone);color:var(--ink)}
dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 12px;margin:10px 0;font-size:14px}dt{color:var(--mut)}dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.reasons{font-size:14px;margin:8px 0 0;padding-left:18px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:18px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
th{font-weight:600;color:var(--mut);font-size:13px}.scroll{overflow-x:auto}
.note{font-size:13px;color:var(--mut);margin-top:8px}
.foot{color:var(--mut);font-size:13px;border-top:1px solid var(--line)}
@media(prefers-reduced-motion:no-preference){.fig path{transition:opacity .2s}}
</style></head><body>
<header class="strip"><h1>Where the headband models break</h1>
<p>Every test recording, scored by v2, the plain CNN and YASA, with the shift guard's decision on whether its sleep-time figure should be shown at all.</p></header>
<main>
<section class="band">
<div class="tabs" id="tabs" role="group" aria-label="Dataset"></div>
<p class="sub" id="dsnote"></p>
<div class="main">
<div class="sheet"><div class="pick"><label for="rec">Recording</label><select id="rec"></select><span class="note" id="recnote"></span></div>
<div class="fig" id="hyp"><svg role="img" aria-label="Hypnograms for the selected recording"></svg></div>
<p class="note">Black: expert reference over the whole recording. Blue: model output, drawn only on scored epochs (shaded bands are epochs the quality check excluded). Rows run Wake, REM, N1, N2, N3 from top to bottom. Minutes are scored sleep, the quantity every metric in the paper uses.</p></div>
<aside class="sheet verdict" id="verdict" aria-live="polite"></aside>
</div></section>
<section class="band"><div class="grid">
<div class="sheet"><h3>Kappa on this dataset</h3><div class="scroll"><table id="bench"></table></div><p class="note">Mean over people, whole recording. From results/paper/benchmark.json.</p></div>
<div class="sheet"><h3>Headband rank does not carry over</h3><div class="fig" id="rank" style="min-height:260px"><svg role="img" aria-label="Kappa of each model on each dataset"></svg></div><p class="note" id="taunote"></p></div>
<div class="sheet"><h3>Same recipe, the five registered seeds</h3><div class="scroll"><table id="seeds"></table></div><p class="note">Plain CNN, 10 training passes, only the seed changed. Over all twenty seeds trained, headband kappa runs from 0.669 to 0.740 and Sleep-EDF wake recall from 0.07 to 0.46.</p></div>
<div class="sheet"><h3>Pre-registered verdicts</h3><div class="scroll"><table id="verd"></table></div><p class="note">Hypotheses fixed before DOD-H and HMC were opened (tag prereg-v1).</p></div>
<div class="sheet"><h3>What the gap is made of</h3><p class="note" id="correction"></p><div class="scroll"><table id="decomp"></table></div><p class="note" id="decompnote"></p></div>
<div class="sheet"><h3>Changing only the recorder</h3><div class="scroll"><table id="psg"></table></div><p class="note" id="psgnote"></p></div>
</div></section>
<section class="band foot"><p>Viewer v5, generated by <code>src/make_viewer.py</code> from the result files in the repository. Research software; not for clinical use. Guard envelope built from <span id="envsrc"></span>.</p></section>
</main>
<script>
{
const DATA = __DATA__;
const P = __PANELS__;
const DSN = __DS__;
const ROWS = ['Reference','v2','CNN','YASA'];
const LEVEL = {'0':4,'4':3,'1':2,'2':1,'3':0};
const NAMES = {'yasa':'YASA','v2':'v2','cnn':'CNN','cnn_balanced':'CNN, balanced'};
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let ds = DSN.some(d => d[0] === location.hash.slice(1)) ? location.hash.slice(1) : 'boas', idx = 0;
const tabs = document.getElementById('tabs'), sel = document.getElementById('rec'), svgH = document.querySelector('#hyp svg');
tabs.innerHTML = DSN.map(([k, n]) => `<button type="button" data-ds="${k}" aria-pressed="${k === ds}">${n}</button>`).join('');
tabs.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; ds = b.dataset.ds; idx = 0; render(); });
sel.addEventListener('change', () => { idx = +sel.value; drawHyp(); drawVerdict(); });
function decode(s) { const out = []; for (const t of s.split(' ')) { const c = t[0], n = +t.slice(1); out.push([c, n]); } return out; }
function drawHyp() {
  const r = DATA[ds][idx], W = svgH.clientWidth, H = svgH.clientHeight, lab = W < 520 ? 44 : 78, top = 6, rowH = (H - top - 22) / 4;
  const x = i => lab + (W - lab - 8) * i / r.n;
  let g = '', i0 = 0;
  for (const [c, n] of decode(r.mask)) { if (c === '0') g += `<rect x="${x(i0)}" y="${top}" width="${Math.max(x(i0 + n) - x(i0), .5)}" height="${H - top - 22}" fill="var(--zone)"/>`; i0 += n; }
  r.hyp.forEach((h, k) => {
    const y0 = top + k * rowH, y = lv => y0 + 4 + (rowH - 14) * (1 - lv / 4);
    g += `<line x1="${lab}" x2="${W - 8}" y1="${y0 + rowH - 6}" y2="${y0 + rowH - 6}" stroke="var(--line)"/>`;
    g += `<text x="0" y="${y0 + 14}" font-size="13" font-weight="600" fill="var(--ink)">${W < 520 && !k ? 'Ref.' : ROWS[k]}</text>`;
    g += `<text x="0" y="${y0 + 30}" font-size="12" fill="var(--mut)">${r.sleep[k]} min</text>`;
    let i = 0, d = '';
    for (const [c, n] of decode(h)) { if (c !== '-') { const yy = y(LEVEL[c]).toFixed(1); d += `M${x(i).toFixed(1)} ${yy}H${x(i + n).toFixed(1)}`; } i += n; }
    g += `<path d="${d}" stroke="${k ? 'var(--cob)' : 'var(--ink)'}" stroke-width="2" fill="none"/>`;
  });
  const hrs = r.n * 30 / 3600, step = hrs > 12 ? 4 : 2;
  for (let t = 0; t <= hrs; t += step) g += `<text x="${x(t * 120)}" y="${H - 4}" font-size="12" fill="var(--mut)" text-anchor="middle">${t} h</text>`;
  svgH.innerHTML = g;
}
function pill(c) { return c === 'shown' ? '<span class="pill ok">shown</span>' : c === 'withheld' ? '<span class="pill no">withheld</span>' : '<span class="pill wait">after detector</span>'; }
function drawVerdict() {
  const r = DATA[ds][idx], ok = !Object.values(r.flags).some(Boolean), e = P.envelope;
  const reasons = [];
  if (r.flags.long) reasons.push(`Recording is ${r.hours} h long; the models were trained on single nights.`);
  if (r.flags.amplitude) reasons.push(`Estimated gain ${r.gain} is outside the training range ${Math.exp(e.log_gain_range[0]).toFixed(2)} to ${Math.exp(e.log_gain_range[1]).toFixed(2)}.`);
  if (r.flags.beta) reasons.push(`16-30 Hz share ${r.beta} is below the training minimum ${e.beta_share_min.toFixed(4)}.`);
  document.getElementById('verdict').innerHTML = `<h3>${ok ? 'Inside training conditions' : 'Outside training conditions'}</h3>
  <dl><dt>v2 sleep time</dt><dd>${pill(r.claim.v2)}</dd><dt>CNN sleep time</dt><dd>${pill(r.claim.cnn)}</dd>
  <dt>Length</dt><dd>${r.hours} h</dd><dt>Epochs scored</dt><dd>${Math.round(r.scored * 100)}%</dd><dt>Estimated gain</dt><dd>${r.gain}</dd><dt>16-30 Hz share</dt><dd>${r.beta}</dd>
  <dt>Reference, scored sleep</dt><dd>${r.sleep[0]} min</dd><dt>v2 / CNN / YASA</dt><dd>${r.sleep[1]} / ${r.sleep[2]} / ${r.sleep[3]} min</dd></dl>
  ${reasons.length ? '<ul class="reasons">' + reasons.map(t => `<li>${esc(t)}</li>`).join('') + '</ul>' : '<p class="note">No check fired.</p>'}
  <p class="note">Label-free checks from src/shift_check.py. YASA is shown for comparison and is not guarded.</p>`;
}
function drawRank() {
  const s = document.querySelector('#rank svg'), W = s.clientWidth, H = s.clientHeight, L = 30, R = W < 520 ? 24 : 90, T = 10, B = 26;
  const x = i => L + (W - L - R) * i / 3, y = v => T + (H - T - B) * (1 - v / 0.8);
  let g = [0, 0.2, 0.4, 0.6, 0.8].map(v => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${L - 6}" y="${y(v) + 4}" font-size="11" text-anchor="end" fill="var(--mut)">${v}</text>`).join('');
  for (const [m, vals] of Object.entries(P.rank)) {
    const hi = m === 'yasa' || m === 'v2', col = m === 'yasa' ? 'var(--red)' : m === 'v2' ? 'var(--ink)' : 'var(--cob)';
    g += `<polyline points="${vals.map((v, i) => x(i) + ',' + y(v)).join(' ')}" fill="none" stroke="${col}" stroke-width="${hi ? 2.5 : 1}" opacity="${hi ? 1 : .45}"><title>${esc(NAMES[m] || m)}: ${vals.join(', ')}</title></polyline>`;
    if (hi && W >= 520) g += `<text x="${x(3) + 6}" y="${y(vals[3]) + 4}" font-size="12" fill="var(--ink)">${NAMES[m]}</text>`;
  }
  DSN.forEach(([k, n], i) => g += `<text x="${x(i)}" y="${H - 6}" font-size="12" text-anchor="middle" fill="var(--mut)">${n}</text>`);
  s.innerHTML = g;
}
function tables() {
  const b = P.bench[ds];
  document.getElementById('bench').innerHTML = '<tr><th>Model</th><th>Kappa</th><th>Macro-F1</th><th>Wake recall</th><th>Sleep-time error</th></tr>' +
    Object.entries(b).map(([m, v]) => `<tr><td>${NAMES[m]}</td><td>${v.kappa.toFixed(3)}</td><td>${v.macro_f1.toFixed(3)}</td><td>${v.wake_recall.toFixed(3)}</td><td>${v.tst_error_minutes.toFixed(1)} min</td></tr>`).join('');
}
function staticPanels() {
  document.getElementById('taunote').textContent = `Kendall's tau, BOAS kappa against external kappa, eight frozen models: Sleep-EDF ${P.tau8.sleep_edf}, DOD-H ${P.tau8.dodh}, HMC ${P.tau8.hmc}. Red is YASA, black v2, blue the CNN variants.`;
  document.getElementById('seeds').innerHTML = '<tr><th>Seed</th><th>BOAS kappa</th><th>Sleep-EDF wake</th><th>DOD-H wake</th><th>HMC wake</th></tr>' +
    Object.entries(P.seeds).map(([m, v]) => `<tr><td>${esc(m.replace('cnn_seed', ''))}</td><td>${v.boas_kappa.toFixed(3)}</td><td>${v.sleep_edf_wake_recall.toFixed(2)}</td><td>${v.dodh_wake_recall.toFixed(2)}</td><td>${v.hmc_wake_recall.toFixed(2)}</td></tr>`).join('');
  document.getElementById('verd').innerHTML = '<tr><th>Test</th><th>DOD-H</th><th>HMC</th></tr>' + P.verdicts.map(r => `<tr><td>${esc(r[0])}</td><td>${esc(r[1])}</td><td>${esc(r[2])}</td></tr>`).join('');
  document.getElementById('envsrc').textContent = P.envelope.built_from;
  const D = P.decomp, pm = v => `${v[0] > 0 ? '+' : ''}${v[0].toFixed(3)} <span style="color:var(--mut)">[${v[1].toFixed(3)}, ${v[2].toFixed(3)}]</span>`;
  document.getElementById('decomp').innerHTML = '<tr><th>Factor</th><th>v2</th><th>CNN</th><th>Measured on</th></tr>' +
    D.rows.map(r => `<tr><td>${esc(r[0])}</td><td>${pm(r[1])}</td><td>${pm(r[2])}</td><td style="text-align:left;color:var(--mut);font-size:13px">${esc(r[3])}</td></tr>`).join('') +
    `<tr><td><strong>All at once</strong></td><td><strong>${D.whole[0].toFixed(3)}</strong></td><td><strong>${D.whole[1].toFixed(3)}</strong></td><td style="text-align:left;color:var(--mut);font-size:13px">headband to DOD-H</td></tr>`;
  document.getElementById('correction').textContent = P.correction;
  document.getElementById('decompnote').textContent = `Change in mean per-person kappa with everything else held fixed; positive means the first condition scores higher. How far the parts go depends on the model: summed, they account for ${D.share.v2}% of the feature model's drop and ${D.share.cnn}% of the CNN's. The reference is not the missing piece either: where all five DOD-H technologists agree on the stage, v2 is still wrong ${Math.round(D.unanimous_error.v2 * 100)}% of the time and the CNN ${Math.round(D.unanimous_error.cnn * 100)}%.`;
  const q = P.psg, ci = v => `${v[0] > 0 ? '+' : ''}${v[0].toFixed(3)} [${v[1].toFixed(3)}, ${v[2].toFixed(3)}]`;
  document.getElementById('psg').innerHTML = '<tr><th>Model</th><th>Headband</th><th>PSG frontal</th><th>Paired change</th></tr>' +
    ['v2', 'cnn', 'yasa'].map(m => `<tr><td>${NAMES[m]}</td><td>${q.means.headband[m].toFixed(3)}</td><td>${q.means.psg_frontal[m].toFixed(3)}</td><td>${esc(ci(q.change[m]))}</td></tr>`).join('');
  document.getElementById('psgnote').textContent = `The same ${q.people} nights, scored from the PSG that BOAS recorded beside the headband: same people, same labels, same epoch grid, different amplifier and electrodes. The headband models do not move; YASA, trained on clinical PSG, gains. Moving to central electrodes costs the CNN ${q.place.cnn[0].toFixed(3)}. The amplitude guard fires on ${q.guard} of ${q.people} here, against 24 of 25 on DOD-H.`;
}
function render() {
  for (const b of tabs.querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.ds === ds);
  const d = DSN.find(v => v[0] === ds);
  document.getElementById('dsnote').textContent = d[2] + ' · ' + DATA[ds].length + ' recordings';
  sel.innerHTML = DATA[ds].map((r, i) => `<option value="${i}">${esc(r.id)}</option>`).join('');
  sel.value = idx;
  const flagged = DATA[ds].filter(r => Object.values(r.flags).some(Boolean)).length;
  document.getElementById('recnote').textContent = `${flagged} of ${DATA[ds].length} recordings outside training conditions`;
  drawHyp(); drawVerdict(); tables();
}
staticPanels(); render(); drawRank();
const roH = new ResizeObserver(drawHyp); roH.observe(svgH);
const roR = new ResizeObserver(drawRank); roR.observe(document.querySelector('#rank svg'));
}
</script></body></html>
"""


def main():
    html = (PAGE.replace('__DATA__', json.dumps(recordings(), separators=(',', ':')))
                .replace('__PANELS__', json.dumps(panels(), separators=(',', ':')))
                .replace('__DS__', json.dumps(DS)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(OUT, f'{len(html) / 1024:.0f} KB')


if __name__ == '__main__':
    main()
