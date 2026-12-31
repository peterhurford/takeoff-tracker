"""Lab Acceleration: each lab's ECI frontier against its own earlier trend.

Every series is a lab's frontier on Epoch's ECI, dated at estimated training
finish, inference tiers left out (`_eci_pace_models`). Deterministic: no RNG.
"""

from datetime import datetime

import numpy as np

from tracker.models.eci import _eci_pace_models
from tracker.models.rsi_evidence import _metr_local_slope, _t80

_LA_LABS = ("Anthropic", "OpenAI", "Google", "SpaceXSI", "DeepSeek", "Moonshot", "Alibaba")

# The trend window opens here, the start of the 2024-25 average every pace on
# Takeoff is a multiple of; the average itself closes at `_LA_BASE_TO`.
_LA_FROM = datetime(2024, 1, 1)
_LA_BASE_TO = datetime(2026, 1, 1)

# A lab's series starts at its first model within this many ECI points of the
# best model any lab had released by then: a lab's small models before its
# first frontier attempt (Google's Gemma 7B, 22 points behind in Feb 2024) are
# catch-up, not pace, and would make 2024-25 read fast and today slow.
_LA_NEAR = 10.0

# Fewest earlier models a trend is fitted on.
_LA_MIN_PRIOR = 4

# The "new trend" bends off the prior one this long before the latest model.
_LA_BEND_YEARS = 1.0


def _la_years(d, ref):
    return (d - ref).days / 365.25


def _la_series(lab, internal=False, trained=True):
    """`lab`'s frontier from `_LA_FROM`, at training finish, inference tiers
    out, starting at its first model within `_LA_NEAR` of the best released by
    then: [{'date', 'eci', 'released', 'name', 'internal'}]."""
    every = sorted(_eci_pace_models("Frontier (any lab)", full_window=True, internal=False,
                                    trained=False), key=lambda m: m['date'])
    models = [m for m in _eci_pace_models(lab, full_window=True, internal=internal,
                                          trained=trained) if m['is_frontier']]
    out, started = [], False
    for m in models:
        if m['date'] < _LA_FROM:
            continue
        if not started:
            # Released by the model's own release (its training finish would
            # compare it with models out before it was).
            rel = m.get('released', m['date'])
            best = max((e['eci_score'] for e in every if e['date'] <= rel), default=-np.inf)
            started = m['eci_score'] >= best - _LA_NEAR
        if started:
            out.append({'date': m['date'], 'eci': m['eci_score'],
                        'released': m.get('released', m['date']),
                        'name': m['display_name'], 'internal': bool(m.get('internal'))})
    return out


def _la_vs_trend(series):
    """The latest model against a line fitted to the lab's earlier ones:
    {'latest', 'n', 'rate', 'rate_lo', 'rate_hi' (80% t-interval, points a
    year), 'gap' (points above the line), 'months' (that gap at the rate),
    'months_lo', 'months_hi' (the 90% prediction interval for a model on
    trend), 'new_rate' (prior rate + gap / `_LA_BEND_YEARS`), 'outside'},
    or None under `_LA_MIN_PRIOR` earlier models or a flat trend."""
    if len(series) < _LA_MIN_PRIOR + 1:
        return None
    *prior, last = series
    t = np.array([_la_years(m['date'], last['date']) for m in prior])
    y = np.array([m['eci'] for m in prior])
    n = len(t)
    slope, icpt = np.polyfit(t, y, 1)
    if slope <= 0:
        return None
    dof = n - 2
    s = float(np.sqrt(((y - (icpt + slope * t)) ** 2).sum() / dof))
    sxx = float(((t - t.mean()) ** 2).sum())
    se_slope = s / np.sqrt(sxx)
    # The latest model sits at t = 0, where the line reads `icpt`.
    half = _t90(dof) * s * np.sqrt(1 + 1 / n + t.mean() ** 2 / sxx)
    gap = last['eci'] - icpt
    to_months = 12 / slope
    k = _t80(dof)
    return {'latest': last, 'n': n, 'rate': float(slope),
            'rate_lo': float(slope - k * se_slope), 'rate_hi': float(slope + k * se_slope),
            'gap': float(gap), 'months': float(gap * to_months),
            'months_lo': float(-half * to_months), 'months_hi': float(half * to_months),
            'new_rate': float(slope + gap / _LA_BEND_YEARS),
            'outside': bool(abs(gap) > half)}


def _t90(dof):
    """Two-sided 90% Student-t quantile (0.95 one-sided), Cornish-Fisher
    to within 0.5% from 3 degrees of freedom."""
    z = 1.6449
    return z + (z ** 3 + z) / (4 * dof) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * dof ** 2)


def _la_pace(series):
    """{'base' (points a year, OLS over the series' models before
    `_LA_BASE_TO`), 'now' (`_metr_local_slope` at the latest model),
    'ratio'}, or None under three base models."""
    base = [m for m in series if m['date'] < _LA_BASE_TO]
    if len(base) < 3:
        return None
    t = np.array([_la_years(m['date'], base[0]['date']) for m in base])
    rate = float(np.polyfit(t, [m['eci'] for m in base], 1)[0])
    now = _metr_local_slope([m['date'] for m in series], [m['eci'] for m in series],
                            [series[-1]['date']])[0][0]
    return {'base': rate, 'now': now, 'ratio': now / rate}


def _la_rows(trained=True):
    """Every lab with a trend: [{'lab', 'series', 'trend', 'pace'}], the
    labs furthest ahead of their trend first; models at training finish, or
    with `trained` False at release."""
    rows = []
    for lab in _LA_LABS:
        series = _la_series(lab, trained=trained)
        trend = _la_vs_trend(series)
        if trend is not None:
            rows.append({'lab': lab, 'series': series, 'trend': trend,
                         'pace': _la_pace(series)})
    return sorted(rows, key=lambda r: -r['trend']['months'])


def _la_us_base():
    """The US frontier's 2024-25 average, points a year: the line every
    lab's pace is also set against, `_la_pace` on the US-best series."""
    return _la_pace(_la_series("US best"))['base']


def _la_anthropic_internal():
    """Anthropic's frontier with its internal models, as `_la_series`."""
    return _la_series("Anthropic", internal=True)

