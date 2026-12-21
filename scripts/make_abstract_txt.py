#!/usr/bin/env python3
"""Write submission/abstract.txt from the paper's own abstract, macros expanded.

arXiv's submission form caps the abstract at 1920 characters including spaces and
rejects anything longer, so this script fails loudly rather than writing an
over-length file. One abstract is kept, in main.tex; this is only its plain-text form.
"""
import re, sys, pathlib

LIMIT = 1920
ROOT = pathlib.Path(__file__).resolve().parent.parent

defs = dict(re.findall(r'\\csname val@([^\\]+?)\\endcsname\{([^}]*)\}',
                       (ROOT / 'paper/numbers.tex').read_text()))
body = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',
                 (ROOT / 'paper/main.tex').read_text(), re.S).group(1)

def macro(m):
    key = f'{m.group(1)}@{m.group(2)}@{m.group(3)}'
    if key not in defs:
        sys.exit(f'abstract uses an undefined macro: {key}')
    return defs[key]

GREEK = {r'\tau': 'tau', r'\kappa': 'kappa', r'\alpha': 'alpha', r'\beta': 'beta'}

def clean(p):
    p = re.sub(r'\\val\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}', macro, p)
    p = re.sub(r'\\cite\{[^}]*\}', '', p)
    for k, v in GREEK.items():
        p = p.replace(k, v)
    p = (p.replace(r'\%', '%').replace(r'\,', ' ').replace('--', '-')
          .replace(r'\emph{', '').replace(r'\textbf{', '').replace(r'\&', '&'))
    p = re.sub(r'\\[a-zA-Z]+', '', p)
    p = re.sub(r'[{}$]', '', p)
    return re.sub(r'\s+', ' ', p).strip()

paras = [c for c in (clean(p) for p in body.split('\n\n')) if c]
out = '\n\n'.join(paras) + '\n'
n = len(out)
if n > LIMIT:
    sys.exit(f'abstract is {n} characters; arXiv rejects anything over {LIMIT}. '
             f'Shorten the abstract in paper/main.tex by {n - LIMIT} characters.')
(ROOT / 'submission/abstract.txt').write_text(out)
print(f'submission/abstract.txt: {n} characters of {LIMIT}, {len(out.split())} words')
