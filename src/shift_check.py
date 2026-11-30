"""Shift guard: decide, without labels, whether a recording is inside the conditions the models were
trained on, and withhold the sleep-time figure when it is not.

It reads the per-epoch v2 feature file of one recording (14 features per channel, see
pipeline.epoch_features) and runs three checks against an envelope built from the BOAS fitting nights
only (no test people, no external data):

  length     recording longer than 14.4 h. The models were trained on single nights; on long
             recordings the sleep-time figure is only given after the sleep-window detector.
  amplitude  the recording's own label-free gain (75th percentile of epoch log standard deviation,
             matched to the BOAS fitting nights) is outside the range those nights cover.
             v2 depends on absolute amplitude, so its sleep-time figure is withheld.
  beta       the median 16-30 Hz share of power is below the range of the BOAS fitting nights.
             The CNNs use 16-30 Hz power as a wake cue, so their sleep-time figure is withheld.

The envelope is the 2.5th to 97.5th percentile of each statistic over the fitting nights, widened by
nothing. Every rule here was written after the results in the paper were known; the evaluation in
results/shift_guard/ is exploratory.

Usage:
  python src/shift_check.py envelope                    # rebuild results/shift_guard/envelope.json
  python src/shift_check.py check <features.npz> [...]  # verdict for one or more recordings, as JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENVELOPE = ROOT / 'results/shift_guard/envelope.json'
PER_CHANNEL = 14
LOG_SD, REL_BETA = 12, 10          # feature positions within a channel's 14
LONG_HOURS = 14.4                  # same cut-off as the sleep-window detector's length rule


def channel_cols(n_cols, index):
    return [c * PER_CHANNEL + index for c in range(n_cols // PER_CHANNEL)]


def statistics(z):
    """Label-free recording statistics from a v2 feature file (dict with X, good)."""
    X, good = np.asarray(z['X'], float), np.asarray(z['good']).astype(bool)
    if good.sum() == 0:
        raise ValueError('no usable epochs')
    q75 = float(np.percentile(X[good][:, channel_cols(X.shape[1], LOG_SD)].ravel(), 75))
    beta = float(np.median(X[good][:, channel_cols(X.shape[1], REL_BETA)].mean(axis=1)))
    return {'hours': len(X) * 30 / 3600, 'q75_log_sd': q75, 'beta_share': beta}


def build_envelope():
    rows = json.loads((ROOT / 'protocol.json').read_text())['records']
    fit = [r['subject'] for r in rows if r['split'] == 'fit']
    stats = [statistics(np.load(ROOT / 'data/features' / f'{s}.npz')) for s in fit]
    q = np.array([s['q75_log_sd'] for s in stats])
    centre = float(np.median(q))
    log_gain = centre - q                       # ln(gain) each fitting night would get
    beta = np.array([s['beta_share'] for s in stats])
    env = {'built_from': f'{len(fit)} BOAS fitting nights (protocol.json split "fit")',
           'q75_log_sd_median': centre,
           'log_gain_range': [float(np.percentile(log_gain, 2.5)), float(np.percentile(log_gain, 97.5))],
           'beta_share_min': float(np.percentile(beta, 2.5)),
           'long_hours': LONG_HOURS}
    ENVELOPE.parent.mkdir(parents=True, exist_ok=True)
    ENVELOPE.write_text(json.dumps(env, indent=2))
    return env


def check(z, env=None):
    """Verdict for one recording. Returns the statistics, which checks fired, and the claim per model."""
    env = env or json.loads(ENVELOPE.read_text())
    s = statistics(z)
    log_gain = env['q75_log_sd_median'] - s['q75_log_sd']
    lo, hi = env['log_gain_range']
    flags = {'long': s['hours'] > env['long_hours'],
             'amplitude': not (lo <= log_gain <= hi),
             'beta': s['beta_share'] < env['beta_share_min']}
    claim = {}
    for model, fired in [('v2', flags['amplitude']), ('cnn', flags['beta'])]:
        if fired:
            claim[model] = 'withheld'
        elif flags['long']:
            claim[model] = 'only after the sleep-window detector'
        else:
            claim[model] = 'shown'
    reasons = []
    if flags['long']:
        reasons.append(f"recording is {s['hours']:.1f} h long; the models were trained on single nights")
    if flags['amplitude']:
        reasons.append(f"estimated gain {np.exp(log_gain):.2f} is outside the training range "
                       f"{np.exp(lo):.2f}-{np.exp(hi):.2f}")
    if flags['beta']:
        reasons.append(f"16-30 Hz share {s['beta_share']:.4f} is below the training minimum {env['beta_share_min']:.4f}")
    return {**s, 'estimated_gain': float(np.exp(log_gain)), 'flags': flags, 'sleep_time_claim': claim,
            'reasons': reasons, 'in_training_conditions': not any(flags.values())}


def main(argv):
    if not argv or argv[0] not in ('envelope', 'check'):
        print(__doc__)
        return 2
    if argv[0] == 'envelope':
        print(json.dumps(build_envelope(), indent=2))
        return 0
    out = {Path(p).stem: check(dict(np.load(p))) for p in argv[1:]}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
