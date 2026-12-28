"""Check that every figure shown in the presentation can be found in a saved result file.

The project's claim is that no number on a slide is typed by hand: `hackathon/tools/make_presentation.py` reads
them all from the result JSONs at build time. That is an easy thing to assert and a hard thing to
keep true, so this script tests it instead. It strips the markup out of the generated handout and
slides, pulls every number out of the remaining text, and looks for each one among the values
stored under results/. A figure that no result file supports is reported.

It also verifies SHA256SUMS.txt, so a file edited after the hashes were written is caught too.

What each check can and cannot do, stated plainly because a verifier that oversells itself is
worse than none. The figure check catches an *invented* number: one that matches no stored
metric at any sensible rounding. It does not reliably catch a *substituted* one. Tens of thousands
of legitimate metric values are stored across the result files (the report prints the count), so a
wrong figure at three decimals can coincide with some other real metric by chance; a deliberate swap of 0.661 for
0.761 passes this check for that reason. The hash check is what catches substitution: it fails
on any edit made after SHA256SUMS.txt was written. Run both, and rebuild the hashes only from a
clean `hackathon/tools/make_presentation.py` run.

Exit status is 0 when every figure is accounted for and the hashes match, 1 otherwise.

Usage:  python scripts/verify_claims.py [--verbose]
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Figures that are not measurements: cohort sizes, parameter counts, dates, the stage names N1-N3,
# and the small integers that appear in prose. Each is listed with the reason it is exempt, so the
# allowlist cannot quietly grow into a way of hiding a wrong number.
ALLOWED = {
    '20': 'people per cohort', '48': 'fitting people', '6': 'selection/calibration people',
    '5': 'stages, scorers', '30': 'seconds per epoch', '21': 'epochs of context',
    '44581': 'trunk parameters', '44': 'trunk parameters, grouped', '581': 'trunk parameters',
    '90': 'nominal interval target, per cent', '0.90': 'nominal interval target',
    '1': 'counting', '2': 'counting', '3': 'counting', '4': 'counting', '7': 'tests, models',
    '8': 'lanes, models', '9': 'counting', '10': 'counting', '11': 'counting', '13': 'ratio, rounded',
    '0': 'counting', '12': 'counting', '15': 'significant figures', '64': 'sampling rate',
    '1920': 'samples per epoch', '2026': 'year', '2020': 'year', '2000': 'year', '1.0': 'version',
    '0.7': 'YASA version', '19': 'subject ids', '00': 'subject ids', '256': 'resampled rate',
    '100': 'source rate', '473': 'per-person reference minutes', '1383': 'per-person model minutes',
    '910': 'per-person error minutes', '82.4': 'published per-stage average, cited',
    '89.9': 'published headline, cited', '0.852': 'comparable published figure, cited',
    '0.598': 'published N1 record, cited', '0.80': 'unreachable target, discussed',
    '0.70': 'N3 ceiling under this convention', '14': 'days of nasal evidence, cited',
    # The one figure on the handout that make_presentation.py does not read from a result file at
    # build time. It records a one-off clean-environment reproduction check and is written down in
    # README.md and the plan, not in results/. Listed here rather than quietly matched, so the
    # exception stays visible: if that check is ever rerun, this number has to be updated by hand.
    '294208': 'reproduction field count, recorded in README.md and the plan, not in results/',
    '52': 'differing fields in that same check', '2.6': 'largest relative difference, same check',
    # Inventory facts rather than measurements: counts of files and their sizes. Each is checkable
    # by listing the folder, which is why they are exempt from needing a result file behind them.
    '128': 'derived BOAS feature files in data/features/', '33': 'files in a hash manifest',
    '955': 'megabytes of original Sleep-EDF EDFs, not shipped', '3.4': 'gigabytes of raw EEG, not shipped',
    '571': 'files hashed', '575': 'files hashed', '576': 'files hashed', '102': 'figures this script checks',
}


METRIC_KEY = re.compile(
    r'kappa|macro_f1|weighted_f1|f1_|per_stage|accuracy|tst|sleep_time|error_minutes|mae|'
    r'log_loss|brier|ece|covered|coverage|width|spread|gain|temperature|minutes|'
    r'correlation|ratio|groups|people|epochs|seconds|seed|hours|tau|p_holm|p_two_sided|p_value|bootstrap_p|share|rows', re.I)


def result_values():
    """Headline metric values only.

    An earlier version of this script collected every number in every result file, including the
    per-person CSVs. That pool held over a million values, so almost any three-decimal figure
    matched something and the check passed a deliberately corrupted handout. A verifier that
    cannot fail proves nothing, so the pool is now restricted to values stored under a key that
    names a metric, which is what a slide actually quotes.
    """
    found = set()

    def add(x):
        found.add(f'{x}')
        for n in (0, 1, 2, 3):
            found.add(f'{round(float(x), n):.{n}f}')
            found.add(f'{round(float(x) * 100, n):.{n}f}')
            # The scanner reads digits only, so a figure printed with a minus sign arrives unsigned.
            found.add(f'{abs(round(float(x), n)):.{n}f}')

    def walk(o, key='', inherited=False):
        named = inherited or bool(METRIC_KEY.search(key or ''))
        if isinstance(o, dict):
            for k, v in o.items():
                # A summary stored as {'kappa': {'mean': ..., 'ci95': [...]}} names the metric one level
                # up; only those two generic child keys inherit it, so the pool does not balloon.
                walk(v, k, named and k in ('mean', 'ci95', 'mean_change', 'mean_difference'))
        elif isinstance(o, list):
            for v in o:
                walk(v, key, inherited)
        elif isinstance(o, bool):
            pass
        elif isinstance(o, (int, float)) and named:
            add(o)

    # Model parameter files are excluded. They hold tens of thousands of arbitrary floats, and a
    # figure quoted in a document should not count as supported because it happens to equal a
    # weight. This was not a hypothetical: two intervals in the README matched nothing but a
    # convolutional layer's weights, and the check passed them until these files were dropped.
    def is_parameters(path):
        return path.name in ('cnn_weights.json',) or path.name.endswith('_weights.json')

    for p in sorted(ROOT.glob('results/**/*.json')) + sorted(ROOT.glob('neurorelease/**/out/*.json')):
        if is_parameters(p):
            continue
        try:
            walk(json.loads(p.read_text()))
        except Exception:
            continue
    return found


def coincidence_rate(values, trials=4000, seed=20261211):
    """How often a made-up figure would also pass, which is what the pass rate has to be read against.

    Figures in the generated pages are tied to a result field by the macro that printed them. Figures
    typed by hand into a README, a model card or an abstract are not: they are matched against every
    number in every result file, and there are tens of thousands of those. So a three-decimal number
    in the range this project reports will often match something it has nothing to do with. This
    draws random figures in that range and reports the share of them the check would accept, so the
    verdict can be read for what it is rather than for what its name suggests.
    """
    rng = random.Random(seed)
    hit = 0
    for _ in range(trials):
        x = rng.uniform(-1, 1)
        for digits in (2, 3):
            if f'{x:.{digits}f}' in values:
                hit += 1
                break
    return round(hit / trials, 3)


def shown_numbers(html_path):
    """Numbers in the rendered text, with the markup and inline styles removed first."""
    text = html_path.read_text()
    # Remove the contents of style and script blocks first: stripping only the tags would leave
    # the CSS behind, and a line-height of 1.45 would then be read as a figure needing evidence.
    text = re.sub(r'(?is)<(style|script)\b.*?</\1>', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)          # drop tags, and with them every px and hex colour
    text = re.sub(r'&[a-z]+;', ' ', text)
    # Identifiers are not measurements: a DOI prefix (10.18112/...), the version or year that
    # follows an author list, and anything inside a doi: or URL token. Blank them before scanning
    # so they are never counted as figures that need a result behind them.
    text = re.sub(r'\b10\.\d{4,5}/\S*', ' ', text)
    text = re.sub(r'\bdoi:\S*', ' ', text)
    text = re.sub(r'https?://\S*', ' ', text)
    text = re.sub(r'\bet al\.\s*(19|20)\d\d', ' ', text)
    text = re.sub(r'\b[0-9a-f]{16,}\b', ' ', text)      # content hashes
    # Calendar dates and the year in a heading are not measurements either. Both rules are
    # deliberately narrow: a year is only dropped when a month name sits beside it, or when it
    # is in a markdown heading, where a venue's name carries one ("World Sleep 2027").
    months = ('January|February|March|April|May|June|July|August|September|October|November|December')
    text = re.sub(rf'\b(?:\d{{1,2}}\s+)?(?:{months})\s+(?:19|20)\d\d\b', ' ', text)
    text = re.sub(r'(?m)^(#{1,6} .*)$', lambda m: re.sub(r'\b(?:19|20)\d\d\b', ' ', m.group(1)), text)
    text = re.sub(r'(\d),(\d{3})\b', r'\1\2', text)       # 294,208 is one number, not two
    out = []
    for m in re.finditer(r'(?<![\w.])(\d+(?:\.\d+)?)(?![\w])', text):
        out.append((m.group(1), text[max(0, m.start() - 60):m.end() + 30].strip()))
    return out


def paper_numbers():
    """Numbers in the paper source after the \\val macros are replaced by their generated values."""
    paper = ROOT / 'paper'
    if not (paper / 'main.tex').exists():
        return []
    defs = dict(re.findall(r'\\csname val@([^\\]+)\\endcsname\{([^}]*)\}', (paper / 'numbers.tex').read_text()))
    text = '\n'.join((paper / n).read_text().split('\\begin{document}', 1)[1]
                     for n in ('main.tex', 'workshop.tex', 'embc.tex') if (paper / n).exists())
    text = text.replace('\\input{table1}', (paper / 'table1.tex').read_text())
    text = re.sub(r'(?<!\\)%.*', ' ', text)                               # comments
    text = re.sub(r'\\val\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}', lambda m: defs[f'{m[1]}@{m[2]}@{m[3]}'], text)
    text = re.sub(r'\\(cite|ref|label|url|input|includegraphics|bibliography|bibliographystyle|texttt)'
                  r'(\[[^\]]*\])?\{[^}]*\}', ' ', text)
    text = re.sub(r'\\begin\{tabular\}\{[^}]*\}', ' ', text)
    text = re.sub(r'\\(begin|end)\{[^}]*\}(\[[^\]]*\])?', ' ', text)
    text = re.sub(r'\\[a-zA-Z]+\*?', ' ', text)                          # remaining commands
    text = text.replace('$', ' ').replace('{', ' ').replace('}', ' ').replace('~', ' ')
    text = text.replace('--', ' ').replace(',', ' , ')
    text = re.sub(r'(\d) , (\d{3})\b', r'\1\2', text)                     # 10,000 is one number
    out = []
    for m in re.finditer(r'(?<![\w.])(\d+(?:\.\d+)?)(?![\w])', text):
        out.append((m.group(1), text[max(0, m.start() - 60):m.end() + 30].strip()))
    return out


def check_templates():
    """Every rendered markdown page must match what its template produces from the results now.

    A figure inside a {{group@item@field}} placeholder is tied to a result field the way the
    paper's macros are, so it cannot be wrong; this check is what stops the rendered copy from
    being edited by hand and quietly drifting away from the template again.
    """
    import subprocess
    stale = []
    before = {t.with_suffix(''): t.with_suffix('').read_text() if t.with_suffix('').exists() else None
              for t in sorted([*ROOT.glob('**/*.md.in'), *ROOT.glob('site/*.html.in')]) if '.git' not in t.parts}
    if not before:
        return []
    subprocess.run([sys.executable, str(ROOT / 'paper/make_numbers.py')],
                   cwd=ROOT, capture_output=True, check=True)
    for target, old_text in before.items():
        if target.read_text() != old_text:
            stale.append(str(target.relative_to(ROOT)))
    return stale


def check_hashes():
    manifest = ROOT / 'SHA256SUMS.txt'
    if not manifest.exists():
        return ['SHA256SUMS.txt is missing']
    bad = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        want, _, rel = line.partition('  ')
        p = ROOT / rel
        if not p.exists():
            bad.append(f'listed but missing: {rel}')
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != want:
            bad.append(f'changed since hashing: {rel}')
    return bad


# Claims a later result retired. Each is a phrase that must not appear in any outward text again,
# with the result that retired it. This list exists because the claim that four isolated factors
# account for "at most a fifth" of the drop survived in five documents for a week after the
# additivity result showed it is true of the feature model and false of the CNN. Every figure in
# those documents was correct; the sentence around them was not, and a checker that reads numbers
# cannot see that. Add a line here whenever a result overturns a form of words, not only a value.
RETIRED = [
    ('at most a fifth of',
     'results/additivity: 18% for the feature model but 74% for the CNN, so the share is a '
     'per-model claim and no single fraction states it'),
    ('do not add up to the drop',
     'same: true of the feature model, nearly false of the CNN'),
    ('parts do not add up to the whole',
     'same'),
    ('trying to account for, and do not',
     'same, in the Figure 5 caption: the phrase the first three entries catch was written three '
     'different ways, so a retired claim needs its wordings listed, not just its gist'),
    ('only the CNN\'s interval excludes zero',
     'results/population_arm after the 2026-12-12 correction: YASA\'s interval excludes zero too'),
    ('ceiling falls',
     'results/human_ceiling: the two cohorts\' intervals overlap, so no fall is shown'),
    ('carries an age', 'data/external_cap/demographics.csv: CAP publishes age and sex for every record '
     'in gender-age.xlsx; only the annotation headers lack them'),
    ('about a tenth of a kappa', 'results/population_arm: the population costs the CNN 0.132'),
    ('every headband model in both cohorts', 'results/derivation_arm: v2 with the gain correction does '
     'best on C3-M2 in DOD-O; the statement holds for v2 and the CNN'),
    ('came last on the headband', 'results/paper/benchmark.json: YASA is second to last on BOAS (0.532); '
     'the class-balanced CNN is last (0.479)'),
    ('worst model on the headband', 'same'),
    ('yasa, last on the headband', 'same, in the EMBC version'),
]

# Every .tex and .md in the repository is read, except the records whose job is to quote the
# retracted wording: the correction notes, the release notes, and this file. Listing the outward
# documents by hand was the earlier approach and it missed three, all under research_outputs/,
# where arm write-ups restate the project's overall findings and go stale with them.
# Files allowed to state a claim this project has since retracted, because recording the
# retraction is their job. hackathon/ is the November hackathon's own record: its "five seeds"
# are five seeds of the temporal head on a frozen trunk, a different experiment from the
# twenty-seed plain-CNN study, so the seed-scope check must not read it as a stale claim.
HISTORICAL = ('docs/CORRECTION_', 'RELEASE_NOTES_', 'PREREGISTRATION.md', 'scripts/verify_claims.py',
              'research_outputs/additivity/README.md', 'hackathon/')


def prose_files():
    for pattern in ('**/*.tex', '**/*.md', '**/*.md.in', 'site/*.html.in'):
        for p in sorted(ROOT.glob(pattern)):
            rel = str(p.relative_to(ROOT))
            if rel.startswith('.') or '/.' in rel:
                continue
            if any(rel.startswith(h) or rel == h for h in HISTORICAL):
                continue
            yield rel, p


def check_viewer_figures(values):
    """The viewers are deliverables with numbers in them, and prose_files() does not reach HTML.

    Only the text a reader sees is checked: script and style blocks are stripped first, or CSS
    line-heights and opacities would be read as results. A figure counts as supported if it
    appears anywhere in the saved results, which is the same bar the markdown pages meet.
    """
    bad = []
    seen = set()
    for v in values:
        try:
            seen.add(round(float(v), 3))
        except (TypeError, ValueError):
            continue
    num = re.compile(r'(?<![\w.<>/-])(\d\.\d{2,3})(?![\w%])')
    for html in sorted([*ROOT.glob('results/**/*.html'), *ROOT.glob('site/*.html')]):
        text = html.read_text(errors='replace')
        for block in ('script', 'style'):
            text = re.sub(rf'<{block}.*?</{block}>', ' ', text, flags=re.S | re.I)
        text = re.sub(r'<[^>]+>', ' ', text)
        for m in num.finditer(text):
            if round(float(m.group(1)), 3) not in seen:
                bad.append(f'{html.relative_to(ROOT)}: {m.group(1)}')
    return bad


def check_seed_scope():
    """The five-seed range is a true measurement, but quoting it alone implies a stability the
    twenty seeds withdrew. Any outward file that gives it must also carry the wider sample."""
    bad = []
    for rel, p in prose_files():
        text = p.read_text(errors='replace')
        says_five = ('seeds}{boas_kappa' in text or 'seeds@boas_kappa' in text
                     or re.search(r'\bfive[\s\n]+(?:seeds|copies)\b', text, re.I)
                     or re.search(r'\bfive of the 19\b', text, re.I))
        says_twenty = ('seeds20' in text
                       or re.search(r'\btwenty[\s\n]+seeds\b', text, re.I)
                       or re.search(r'\b20[\s\n]+seeds\b', text)
                       or re.search(r'\ball twenty\b', text, re.I))
        if says_five and not says_twenty:
            bad.append(rel)
    return bad


def check_retired():
    """Forms of words a later result overturned, which the figure check cannot see."""
    bad = []
    for rel, p in prose_files():
        text = ' '.join(p.read_text(errors='replace').split()).lower()
        for phrase, why in RETIRED:
            if phrase.lower() in text:
                bad.append({'file': rel, 'phrase': phrase, 'retired_by': why})
    return bad


def check_manifest_covers_everything():
    """A file the manifest does not list is a file nobody is checking.

    check_hashes() verifies the files SHA256SUMS.txt names. Until this check existed, a new file
    was simply absent from it and nothing said so, which is the quieter half of the same failure.
    """
    import subprocess
    r = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        return []
    tracked = {f for f in r.stdout.split() if f and f != 'SHA256SUMS.txt'}
    manifest = ROOT / 'SHA256SUMS.txt'
    if not manifest.exists():
        return ['SHA256SUMS.txt is missing']
    # removeprefix, not lstrip: lstrip('./') would eat the leading dot of .gitignore too.
    listed = {line.partition('  ')[2].removeprefix('./')
              for line in manifest.read_text().splitlines() if line.strip()}
    return sorted(f'tracked but not in the manifest: {f}' for f in tracked - listed)


def main():
    verbose = '--verbose' in sys.argv
    values = result_values()
    # Only generated documents are checked. The handout, the slides and README.md are all written
    # by scripts that read the result files, so every figure in them must trace back to one.
    # hackathon/START_HERE.md is written by hand on purpose and is not checked here; the
    # figures it quotes are the headline ones, which these three already cover.
    pages = [p for p in (ROOT / 'hackathon/handout/goldilocks_handout.html',
                         ROOT / 'hackathon/slides/goldilocks_support_slides.html',
                         ROOT / 'README.md') if p.exists()]
    pages += sorted((ROOT / 'docs/model_cards').glob('*.md'))   # hand-written, so worth checking too
    pages += sorted((ROOT / 'paper/abstracts').glob('*.md'))    # submission drafts quote figures too
    if not pages:
        print(json.dumps({'error': 'no generated presentation found; run hackathon/tools/make_presentation.py'}))
        return 1

    unsupported = []
    checked = 0
    sources = [(page.name, shown_numbers(page)) for page in pages] + [('paper/main.tex', paper_numbers())]
    for name, numbers in sources:
        for num, context in numbers:
            if num in ALLOWED or num.lstrip('0') in ALLOWED:
                continue
            checked += 1
            if num in values:
                continue
            stripped = num.rstrip('0').rstrip('.') if '.' in num else num
            if stripped in values:
                continue
            unsupported.append({'page': name, 'number': num, 'context': ' '.join(context.split())})

    stale = check_templates()
    hash_problems = check_hashes() + check_manifest_covers_everything()
    retired = check_retired()
    seed_scope = check_seed_scope()
    viewer_bad = check_viewer_figures(values)
    report = {
        'figures_checked': checked,
        'unsupported_figures': len(unsupported),
        'result_values_available': len(values),
        'coincidence_rate': coincidence_rate(values),
        'stale_rendered_pages': len(stale),
        'hash_problems': len(hash_problems),
        'retired_claims_found': len(retired),
        'five_seed_without_twenty': seed_scope,
        'viewer_figures_unsupported': viewer_bad,
        'verdict': ('every figure tied to a result field is correct by construction, every other '
                    'figure matches some saved value, the rendered pages are current and the hashes '
                    'match -- but see coincidence_rate: a loose match proves little on its own'
                    if not unsupported and not hash_problems and not stale and not retired
                    and not seed_scope and not viewer_bad
                    else 'see the lists below'),
    }
    print(json.dumps(report, indent=2))
    if unsupported:
        print('\nFigures with no matching result value:')
        for u in unsupported[:40]:
            print(f"  {u['page']}  {u['number']}   ...{u['context']}...")
    if retired:
        print('\nClaims a later result retired, still in the text:')
        for r in retired:
            print(f"  {r['file']}: \"{r['phrase']}\"\n      retired by {r['retired_by']}")
    if stale:
        print('\nRendered pages that no longer match their template:')
        for t in stale:
            print(' ', t, '-- run python paper/make_numbers.py and commit the result')
    if hash_problems:
        print('\nHash problems:')
        for h in hash_problems[:40]:
            print(f'  {h}')
    if verbose and not unsupported:
        print(f'\n{checked} figures checked against {len(values)} stored values.')
    if seed_scope or viewer_bad:
        print('\nFive-seed range quoted without the twenty:', seed_scope)
        print('Viewer figures with no saved result:', viewer_bad)
    # Everything the report lists has to be able to fail CI. Until 23 December 2026 the last three
    # were printed and then ignored here, so a retracted claim could come back with a green build.
    return 1 if (unsupported or hash_problems or stale or retired or seed_scope or viewer_bad) else 0


if __name__ == '__main__':
    sys.exit(main())

