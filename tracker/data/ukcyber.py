"""AISI narrow cyber tasks and the cyber range, and the lag of open models behind the frontier."""

from datetime import datetime, timedelta
import csv
import os

import numpy as np
import streamlit as st

from tracker.config import data_path
from tracker.stats import _logit, fit_line


# Average success rate on 70 of AISI's narrow cyber tasks. Unlike every other
# feed in this app, AISI publishes no numbers for this chart -- the values in
# aisi_cyber_narrow.csv were digitized from the published figure by pixel
# analysis. See the CSV header for calibration and validation details, and
# _UKC_PROVENANCE below for the caveat surfaced in the UI.
_UKC_PROVENANCE = (
    "Values digitized from AISI's published figure by pixel analysis — AISI releases "
    "no underlying numbers for this chart. Dates are inferred from marker positions, not "
    "published release dates. Calibration reproduces AISI's own printed lag annotations "
    "(4.3mo, 5.0mo) to within 0.1 month, and derived dates match known releases to within "
    "~1 day, but treat all values as approximate."
)

# The figure contains only closed-weight US models and open-weight Chinese
# models -- no US open-weight, no Chinese closed. Country and openness are
# therefore perfectly confounded, so the frontier is defined by weights
# (the published framing) rather than by country. The two Chinese models here
# are also the only open-weight ones, so "China" and "open-weight" name the same
# two points -- worth stating wherever the tab says "China". Folded into the
# fine-print caption.
_UKC_CONFOUND_PLAIN = (
    "\"China\" here means the two Chinese open-weight models in AISI's figure; it contains "
    "no US open-weight and no Chinese closed-weight models, so country and openness cannot "
    "be separated in this data."
)


def _ukc_mtime():
    p = data_path('aisi_cyber_narrow.csv')
    return os.path.getmtime(p)


@st.cache_data
def load_ukcyber(mtime=None):
    """Load digitized AISI narrow-cyber-task success rates.

    Returns models sorted by date, each flagged `is_frontier` if it set a new
    running-max success rate among closed-weight models.
    """
    csv_path = data_path('aisi_cyber_narrow.csv')
    with open(csv_path, 'r') as f:
        lines = [ln for ln in f if not ln.lstrip().startswith('#')]
    reader = csv.DictReader(lines)

    models = []
    for r in reader:
        score_str = (r.get('success_rate') or '').strip()
        date_str = (r.get('date') or '').strip()
        if not score_str or not date_str:
            continue
        try:
            score = float(score_str)
            date = datetime.strptime(date_str, '%Y-%m-%d')
        except (ValueError, TypeError):
            continue
        models.append({
            'name': (r.get('model') or '').strip(),
            'date': date,
            'cyber_score': score,
            'organization': (r.get('organization') or '').strip(),
            'country': (r.get('country') or '').strip(),
            'weights': (r.get('weights') or '').strip().lower(),
        })
    models.sort(key=lambda m: m['date'])

    # Frontier = running max among closed-weight models. Open-weight models are
    # the subject being measured against it, so they never define it.
    max_score = -float('inf')
    for m in models:
        if m['weights'] == 'closed' and m['cyber_score'] > max_score:
            max_score = m['cyber_score']
            m['is_frontier'] = True
        else:
            m['is_frontier'] = False

    return models


_UKC_TLO_STEPS = 32          # "The Last Ones" is a 32-step attack chain
_UKC_TLO_FILE = 'aisi_cyber_tlo.csv'


def _ukc_tlo_mtime():
    p = data_path(_UKC_TLO_FILE)
    return os.path.getmtime(p)


@st.cache_data
def load_ukcyber_tlo(mtime=None):
    """Load AISI/CAISI cyber-range ("The Last Ones") average steps completed.

    The long-horizon counterpart to `load_ukcyber()`: same institution and eval
    protocol, but it scores autonomous end-to-end attack execution instead of
    isolated skills, and it produces the wide end of AISI's "4 to 7 months"
    open-weight lag where the narrow tasks produce the narrow end.

    Deliberately returns the same shape as `load_ukcyber()`, with `cyber_score`
    carrying steps (0-32) rather than percent, so `_ukc_frontier_crossing()` and
    `ukc_lag_rows()` work on it unchanged. `steps` is kept as an alias for
    callers that want the unit to be explicit at the call site.
    """
    csv_path = data_path(_UKC_TLO_FILE)
    with open(csv_path, 'r') as f:
        lines = [ln for ln in f if not ln.lstrip().startswith('#')]
    reader = csv.DictReader(lines)

    models = []
    for r in reader:
        steps_str = (r.get('steps') or '').strip()
        date_str = (r.get('date') or '').strip()
        if not steps_str or not date_str:
            continue
        try:
            steps = float(steps_str)
            date = datetime.strptime(date_str, '%Y-%m-%d')
        except (ValueError, TypeError):
            continue
        models.append({
            'name': (r.get('model') or '').strip(),
            'date': date,
            'cyber_score': steps,
            'steps': steps,
            'organization': (r.get('organization') or '').strip(),
            'country': (r.get('country') or '').strip(),
            'weights': (r.get('weights') or '').strip().lower(),
        })
    models.sort(key=lambda m: m['date'])

    # Same frontier rule as the narrow tasks: running max over closed-weight
    # models only, since the open ones are the subject being measured.
    max_score = -float('inf')
    for m in models:
        if m['weights'] == 'closed' and m['cyber_score'] > max_score:
            max_score = m['cyber_score']
            m['is_frontier'] = True
        else:
            m['is_frontier'] = False

    return models


def ukc_tlo_lag_rows():
    """TLO models plus their lag rows, computed exactly as the narrow ones are.

    Shared by the headline callout and the cross-check section so the two can't
    drift apart on which frontier or lag convention they use.
    """
    tlo_all = load_ukcyber_tlo(_ukc_tlo_mtime())
    return tlo_all, ukc_lag_rows(tlo_all, [m for m in tlo_all if m['is_frontier']])


def ukc_open_only_on_tlo(narrow_lag_rows, tlo_lag_rows):
    """The newest open-weight model the cyber range has measured but the narrow
    tasks have not -- or None when the two suites cover the same models.

    Kimi K3 is the case this exists for. AISI/CAISI ran only a selective set on
    it (ExploitBench + the TLO range), not the 70-task narrow suite, so it has
    no point on the main chart and would otherwise not surface until the
    cross-check section at the very bottom of the tab. Returns None once the
    narrow suite catches up, so the callout is a data-coverage notice that
    disappears on its own rather than a permanent panel.

    Only reports a model newer than every open-weight model on the narrow
    chart: an *older* gap in TLO coverage is a curiosity, not a case of the
    headline chart being out of date.
    """
    narrow_names = {r['name'] for r in narrow_lag_rows}
    missing = [r for r in tlo_lag_rows if r['name'] not in narrow_names]
    if not missing:
        return None
    newest = max(missing, key=lambda r: r['date'])
    if narrow_lag_rows and newest['date'] <= max(r['date'] for r in narrow_lag_rows):
        return None
    return newest


def _ukc_frontier_match_for_score(frontier, score):
    """First closed-frontier model that matched or beat `score`.

    This is the *optimistic* end of the lag bracket -- see
    `_ukc_frontier_crossing`. AISI's published annotations use this convention,
    so it is also the calibration check on the digitization.

    Returns None if no frontier model reaches it (the model is ahead, not behind).
    """
    for m in frontier:
        if m['cyber_score'] >= score:
            return m
    return None


def _ukc_frontier_below_for_score(frontier, score):
    """Last closed-frontier model still *below* `score` (pessimistic bracket end)."""
    below = [m for m in frontier if m['cyber_score'] < score]
    return below[-1] if below else None


def _ukc_frontier_crossing(frontier, score):
    """Date the closed frontier reached `score`, interpolated between the two
    bracketing released models.

    Snapping to the next model up would equate scores that are far apart:
    DeepSeek-V4-Pro's 55.7% sits in a 10-point gap between GPT-5 (52.5%,
    Aug 2025) and Opus 4.5 (62.6%, Nov 2025). Calling it "as good as Opus 4.5"
    credits it with ~7 points it does not have and understates its lag by
    ~2.4 months. Interpolating places the crossing where the frontier plausibly
    passed that level instead.

    The honest caveat is that no model was released in that gap, so the crossing
    date is an estimate; `ukc_lag_rows` carries the bracketing models alongside
    it so the width of that uncertainty stays visible.

    Returns (crossing_date, below_model, above_model); crossing_date is None if
    the frontier never reaches the score.
    """
    above = _ukc_frontier_match_for_score(frontier, score)
    if above is None:
        return None, None, None
    below = _ukc_frontier_below_for_score(frontier, score)
    if below is None:
        # Score is at or under the first frontier point -- nothing to interpolate.
        return above['date'], None, above
    span = above['cyber_score'] - below['cyber_score']
    if span <= 0:
        return above['date'], below, above
    frac = (score - below['cyber_score']) / span
    crossing = below['date'] + timedelta(
        days=(above['date'] - below['date']).days * frac)
    return crossing, below, above


_UKC_DAYS_PER_MONTH = 30.44


def ukc_lag_rows(models, frontier):
    """Lag of each open-weight model behind the closed frontier.

    `lag_months` is the point estimate, from the interpolated crossing.
    `lag_lo`/`lag_hi` bracket it using the two models the score falls between:
    the lower bound credits the open model with matching the stronger model
    above it, the upper bound only credits it with beating the weaker model
    below. No model was released between them, so that width is real
    uncertainty rather than noise.
    """
    rows = []
    for m in models:
        if m['weights'] != 'open':
            continue
        crossing, below, above = _ukc_frontier_crossing(frontier, m['cyber_score'])
        if crossing is None:
            rows.append({**m, 'match_date': None, 'below_name': None,
                         'above_name': None, 'lag_days': None, 'lag_months': None,
                         'lag_lo': None, 'lag_hi': None})
            continue
        lag_days = (m['date'] - crossing).days
        rows.append({
            **m,
            'match_date': crossing,
            'below_name': below['name'] if below else None,
            'above_name': above['name'] if above else None,
            'lag_days': lag_days,
            'lag_months': lag_days / _UKC_DAYS_PER_MONTH,
            'lag_lo': (m['date'] - above['date']).days / _UKC_DAYS_PER_MONTH if above else None,
            'lag_hi': (m['date'] - below['date']).days / _UKC_DAYS_PER_MONTH if below else None,
        })
    return rows


_UKC_TARGET = 90.0


def ukc_target_eta(models, frontier, target=_UKC_TARGET):
    """When do open-weight models reach `target`% success?

    Modelled as the closed frontier's crossing date plus the measured
    open-weight lag -- the same frontier+lag structure the tab is built on,
    and the only approach the data supports. Fitting a trend through the
    open-weight points alone would extrapolate from two models released 53
    days apart; see `ukc_target_eta_direct` for that as a cross-check.

    Returns None if the frontier never reaches the target.
    """
    crossing, below, above = _ukc_frontier_crossing(frontier, target)
    if crossing is None:
        return None
    lags = [r['lag_months'] for r in ukc_lag_rows(models, frontier)
            if r['lag_months'] is not None]
    if not lags:
        return None
    lag_lo, lag_hi = min(lags), max(lags)
    return {
        'target': target,
        'frontier_date': crossing,
        'frontier_between': (below['name'] if below else None,
                             above['name'] if above else None),
        'lag_lo': lag_lo,
        'lag_hi': lag_hi,
        'date_lo': crossing + timedelta(days=lag_lo * _UKC_DAYS_PER_MONTH),
        'date_hi': crossing + timedelta(days=lag_hi * _UKC_DAYS_PER_MONTH),
    }


def ukc_target_eta_direct(models, target=_UKC_TARGET):
    """Cross-check: extrapolate the open-weight points themselves, in logit space.

    Deliberately not the headline -- with only two open-weight models this
    slope is very sensitive to either point. Useful only to check the
    lag-based estimate lands in the same season.
    """
    open_models = sorted([m for m in models if m['weights'] == 'open'],
                         key=lambda m: m['date'])
    if len(open_models) < 2:
        return None
    base = open_models[0]['date']
    days = np.array([(m['date'] - base).days for m in open_models], dtype=float)
    lg = _logit(np.array([m['cyber_score'] / 100 for m in open_models]))
    params = fit_line(days, lg)
    if params[1] <= 0:
        return None
    needed = (_logit(target / 100) - params[0]) / params[1]
    return base + timedelta(days=float(needed))
