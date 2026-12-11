"""Rechtschaffen and Kales sleep stages to the AASM five, and the CAP annotation files they live in.

The CAP Sleep Database is scored to R&K rules, which split deep sleep into S3 and S4 and carry a
movement-time stage. The correspondence used here is fixed in PREREGISTRATION.md, Arm C, and is the
standard one: S3 and S4 both become N3, movement time and anything unrecognised become unscored.

Collapsing S3 and S4 is not a judgement call, but it is still a rule change. AASM N3 is not defined
by the same amplitude criterion as R&K S3, so part of any N3 result from a mapped dataset belongs to
the mapping rather than to the model. That is said in the paper, not hidden in this module.

Stage codes follow the rest of the project: 0 wake, 1 N1, 2 N2, 3 N3, 4 REM, -1 unscored.
"""
import re

UNSCORED = -1

# R&K token to the project's stage code. Keys are compared uppercased with spaces and hyphens
# stripped, so "S 3", "s3" and "SLEEP-S3" all land on the same entry.
_RK = {
    'W': 0, 'S0': 0, 'WAKE': 0, 'AWAKE': 0,
    'S1': 1,
    'S2': 2,
    'S3': 3, 'S4': 3,
    'R': 4, 'REM': 4,
    'MT': UNSCORED, 'MVT': UNSCORED, 'MOVEMENT': UNSCORED,
    'UNSCORED': UNSCORED, 'NS': UNSCORED, '': UNSCORED,
}


def to_aasm(token):
    """One R&K stage token to a project stage code. Anything unrecognised is unscored, never guessed."""
    key = re.sub(r'[\s\-_]', '', str(token)).upper()
    if key.startswith('SLEEP'):
        key = key[5:]
    return _RK.get(key, UNSCORED)


def parse_seconds(clock):
    """'hh:mm:ss' or 'hh.mm.ss' to seconds past midnight. Returns None if it is not a clock time."""
    m = re.fullmatch(r'\s*(\d{1,2})[:.](\d{2})[:.](\d{2})\s*', str(clock))
    if not m:
        return None
    h, mi, s = (int(g) for g in m.groups())
    return None if h > 23 or mi > 59 or s > 59 else h * 3600 + mi * 60 + s


def parse_annotations(text):
    """CAP annotation text to a list of (seconds past midnight, stage code, duration seconds).

    The files are tab- or space-separated with a free-text header of varying length and a column
    row somewhere in it. Rather than trust a fixed layout, each line is read for a clock time and a
    stage token, and lines that carry neither are skipped. Only epoch-length sleep-stage rows are
    returned; the CAP A-phase event rows, which this project does not use, are dropped.
    """
    out, header = [], None
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = [c.strip() for c in re.split(r'\t|\s{2,}', line.strip()) if c.strip()]
        if len(cells) < 2:
            continue
        low = [c.lower() for c in cells]
        if header is None and any(c.startswith('sleep stage') for c in low):
            header = {c.split('[')[0].strip(): i for i, c in enumerate(low)}
            continue
        if header is None:
            continue
        def cell(name):
            i = header.get(name)
            return cells[i] if i is not None and i < len(cells) else ''
        secs = parse_seconds(cell('time'))
        if secs is None:
            continue
        event = cell('event')
        # A sleep-stage row is one whose event names a stage; CAP's A-phase rows do not.
        token = event if re.sub(r'[\s\-_]', '', event).upper().startswith('SLEEP') else None
        if token is None:
            continue
        stage = to_aasm(cell('sleep stage') or token)
        try:
            dur = float(cell('duration') or 30)
        except ValueError:
            dur = 30.0
        out.append((secs, stage, dur))
    return out


def hypnogram(rows, start_seconds, n_epochs, epoch_seconds=30):
    """Annotation rows to a per-epoch hypnogram on the recording's own epoch grid.

    Epochs no row covers stay unscored. A recording that crosses midnight is handled by letting the
    clock wrap forward, never backward: a time earlier than the start is read as the next day.
    """
    hyp = [UNSCORED] * n_epochs
    for secs, stage, dur in rows:
        offset = secs - start_seconds
        if offset < 0:
            offset += 24 * 3600
        first = int(round(offset / epoch_seconds))
        for k in range(first, first + max(1, int(round(dur / epoch_seconds)))):
            if 0 <= k < n_epochs:
                hyp[k] = stage
    return hyp
