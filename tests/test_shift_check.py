"""Unit tests for the shift guard, on synthetic feature files."""
import numpy as np

from shift_check import LOG_SD, PER_CHANNEL, REL_BETA, check, statistics

ENV = {'q75_log_sd_median': 3.5, 'log_gain_range': [-0.5, 0.5], 'beta_share_min': 0.01, 'long_hours': 14.4}


def night(epochs=900, channels=2, log_sd=3.5, beta=0.05, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.01, size=(epochs, channels * PER_CHANNEL))
    for c in range(channels):
        X[:, c * PER_CHANNEL + LOG_SD] += log_sd
        X[:, c * PER_CHANNEL + REL_BETA] += beta
    return {'X': X, 'good': np.ones(epochs, bool)}


def test_a_normal_night_passes():
    v = check(night(), ENV)
    assert v['in_training_conditions']
    assert v['sleep_time_claim'] == {'v2': 'shown', 'cnn': 'shown'}


def test_small_signal_withholds_v2_only():
    v = check(night(log_sd=3.5 - np.log(4)), ENV)     # four times smaller, like DOD-H
    assert v['flags']['amplitude'] and not v['flags']['beta']
    assert v['sleep_time_claim']['v2'] == 'withheld'
    assert v['sleep_time_claim']['cnn'] == 'shown'
    assert abs(v['estimated_gain'] - 4) < 0.1


def test_low_beta_withholds_cnn_only():
    v = check(night(beta=0.002), ENV)
    assert v['flags']['beta'] and not v['flags']['amplitude']
    assert v['sleep_time_claim'] == {'v2': 'shown', 'cnn': 'withheld'}


def test_long_recording_needs_the_detector():
    v = check(night(epochs=2760), ENV)                 # 23 hours
    assert v['flags']['long']
    assert v['sleep_time_claim']['v2'] == 'only after the sleep-window detector'


def test_bad_epochs_are_ignored():
    z = night()
    z['X'][:100, LOG_SD] = 50.0
    z['good'][:100] = False
    assert abs(statistics(z)['q75_log_sd'] - 3.5) < 0.05
