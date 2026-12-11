"""Tests for the R&K mapping and the CAP annotation reader, written before any CAP file was opened."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from rk_mapping import UNSCORED, hypnogram, parse_annotations, parse_seconds, to_aasm


def test_stage_tokens_map_as_registered():
    assert [to_aasm(t) for t in ('W', 'S1', 'S2', 'S3', 'S4', 'R')] == [0, 1, 2, 3, 3, 4]
    assert to_aasm('SLEEP-S4') == 3 and to_aasm('sleep-rem') == 4 and to_aasm('S 2') == 2


def test_unknown_and_movement_are_unscored_never_guessed():
    for t in ('MT', 'MVT', '', 'S5', 'N2', '?', 'A1'):
        assert to_aasm(t) == UNSCORED, t


def test_clock_parsing_rejects_non_times():
    assert parse_seconds('21:57:12') == 21 * 3600 + 57 * 60 + 12
    assert parse_seconds('1.05.00') == 3900
    for bad in ('', 'Time', '25:00:00', '21:60:00', '12:30'):
        assert parse_seconds(bad) is None, bad


FIXTURE = """Patient: anonymous
Recording Date: 01/01/2000

Sleep Stage\tPosition\tTime [hh:mm:ss]\tEvent\tDuration[s]\tLocation
W\tLeft\t23:59:30\tSLEEP-S0\t30\tROC-LOC
S1\tLeft\t00:00:00\tSLEEP-S1\t30\tROC-LOC
S4\tLeft\t00:00:30\tSLEEP-S4\t30\tROC-LOC
R\tSupine\t00:01:00\tSLEEP-REM\t60\tROC-LOC
MT\tSupine\t00:02:00\tSLEEP-MT\t30\tROC-LOC
W\tSupine\t00:02:30\tMCAP-A1\t3\tC4-A1
"""


def test_only_stage_rows_are_read_and_a_phases_dropped():
    rows = parse_annotations(FIXTURE)
    assert [s for _, s, _ in rows] == [0, 1, 3, 4, UNSCORED]


def test_hypnogram_wraps_past_midnight_and_honours_duration():
    rows = parse_annotations(FIXTURE)
    hyp = hypnogram(rows, start_seconds=23 * 3600 + 59 * 60 + 30, n_epochs=7)
    assert hyp == [0, 1, 3, 4, 4, UNSCORED, UNSCORED]


def test_epochs_no_row_covers_stay_unscored():
    assert hypnogram([], start_seconds=0, n_epochs=4) == [UNSCORED] * 4
