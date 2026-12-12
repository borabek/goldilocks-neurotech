"""The guard that would have caught the half-hour label shift of 12 December 2026."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from external_eval import alignment_check


def night(seed=0, n=900):
    """A plausible hypnogram: long runs of a stage rather than independent epochs."""
    rng = np.random.default_rng(seed)
    out, stage = [], 0
    while len(out) < n:
        out += [stage] * int(rng.integers(8, 40))
        stage = int(rng.integers(0, 5))
    return np.array(out[:n], dtype='int8')


def test_aligned_readings_pass_and_return_their_agreement():
    y = night()
    noisy = y.copy()
    noisy[::20] = (noisy[::20] + 1) % 5          # a disagreeing epoch here and there
    k = alignment_check(noisy, y, 'rec')
    assert k > 0.8


def test_a_sixty_epoch_shift_is_caught():
    y = night(seed=1, n=1000)
    with pytest.raises(AssertionError, match='out of step'):
        alignment_check(y[60:], y[:-60], 'rec')


def test_the_message_names_the_record_and_the_lengths():
    y = night(seed=2, n=1000)
    with pytest.raises(AssertionError) as e:
        alignment_check(y[60:], y[:-60], 'abc123')
    assert 'abc123' in str(e.value) and '940' in str(e.value)


def test_unscored_epochs_are_ignored_not_counted_as_disagreement():
    y = night(seed=3)
    with_gaps = y.copy()
    with_gaps[100:300] = -1
    assert alignment_check(with_gaps, y, 'rec') > 0.9


def test_too_little_scored_signal_is_not_judged():
    y = night(seed=4, n=120)
    masked = y.copy()
    masked[50:] = -1
    assert np.isnan(alignment_check(masked, y, 'rec'))
