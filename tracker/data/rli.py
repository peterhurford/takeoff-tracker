"""Remote Labor Index scores (hardcoded from the Scale leaderboard, the CAIS API and system cards reporting Scale's own run)."""

from datetime import datetime

import numpy as np
import streamlit as st

from tracker.stats import _logit, fit_line


# `date` is Epoch's catalogued release unless noted: the leaderboard's createdAt
# is when the entry was added, which lags release.
_RLI_RAW = [
    {"name": "Gemini 2.5 Pro", "date": "2025-03-25", "rli_score": 0.83},
    {"name": "Grok 4",         "date": "2025-07-01", "rli_score": 2.08},
    {"name": "GPT-5",          "date": "2025-08-07", "rli_score": 1.67},
    {"name": "Sonnet 4.5",     "date": "2025-09-20", "rli_score": 2.08},
    {"name": "Manus 1.5",      "date": "2025-10-20", "rli_score": 2.50},
    {"name": "Opus 4.5",       "date": "2025-11-15", "rli_score": 3.75},
    {"name": "Gemini 3 Pro",   "date": "2025-12-10", "rli_score": 1.25},
    {"name": "Manus 1.6",      "date": "2025-12-15", "rli_score": 2.92},
    {"name": "GPT-5.2",        "date": "2025-12-20", "rli_score": 2.50},
    {"name": "Opus 4.6",       "date": "2026-02-05", "rli_score": 4.17},
    {"name": "GPT-5.5",        "date": "2026-04-23", "rli_score": 6.25},
    {"name": "Opus 4.8",       "date": "2026-05-28", "rli_score": 8.33},
    {"name": "Fable 5",        "date": "2026-06-09", "rli_score": 15.83},
    {"name": "Gemini 3.7 Flash", "date": "2026-08-13", "rli_score": 5.00},  # dated to Google's announced release
    {"name": "Fable 5.1",       "date": "2026-09-01", "rli_score": 17.92},
    {"name": "GPT-6 Astra",     "date": "2026-09-03", "rli_score": 20.83},
    {"name": "Gemini 3.8 Flash", "date": "2026-09-02", "rli_score": 5.83},
    {"name": "Opus 5.5",        "date": "2026-09-22", "rli_score": 21.25},
    {"name": "Gemini 4 Argon",  "date": "2026-10-13", "rli_score": 17.08},
    {"name": "Fable 5.2",       "date": "2026-11-09", "rli_score": 41.25},
    {"name": "DeepSeek V4.1 Flash", "date": "2026-09-09", "rli_score": 9.58},  # Scale may have run the later 1017 checkpoint (Epoch: 2026-10-17)
    {"name": "Gemini 4 Carbon", "date": "2026-11-10", "rli_score": 20.00},
    {"name": "Gemini 4 Hydrogen", "date": "2026-11-12", "rli_score": 15.00},  # Scale only (11-29); not on CAIS
    {"name": "Gemini 4 Neon",   "date": "2026-11-18", "rli_score": 23.33},  # Scale (seen 12-03, createdAt 10-08); CAIS too (12-12)
    {"name": "Opus 5.6",        "date": "2026-12-21", "rli_score": 52.92},  # 127/240, Scale's run at Max effort, from the system card (8.14.1); on neither board yet
]


def _rli_start_interval(frontier, slope):
    """Where the RLI frontier stands at its newest record, as an 80% interval
    (lo, hi) in logit space: the blended anchor (the newest record and the one
    before it carried to its date at `slope` logit/day; uniform between them,
    as `_cc_frontier_anchor` starts ECI) plus the release scatter (the
    frontier's residual sd around its single-line fit), so a jump above trend
    neither sets the level alone nor falls outside it. Deterministic: its own
    seeded generator."""
    base = frontier[0]['date']
    days = np.array([(m['date'] - base).days for m in frontier], dtype=float)
    logit = _logit(np.array([m['rli_score'] / 100 for m in frontier]))
    if len(frontier) < 3:
        return logit[-1] - 0.1, logit[-1] + 0.1
    carried = logit[-2] + slope * (days[-1] - days[-2])
    mid, half = 0.5 * (logit[-1] + carried), 0.5 * abs(logit[-1] - carried)
    s1 = fit_line(days, logit)[1]
    res = logit - (np.mean(logit - s1 * days) + s1 * days)
    sd = float(np.sqrt((res ** 2).sum() / (len(days) - 2)))
    rng = np.random.default_rng(0)
    z = rng.uniform(mid - half, mid + half, 40_000) + rng.normal(0.0, sd, 40_000)
    lo, hi = np.quantile(z, [0.1, 0.9])
    return float(lo), float(hi)


def _rli_start_draws(pos_lo_pct, pos_hi_pct, dist, n):
    """`n` starting RLI levels in logit space, drawn across the 80% interval
    (pos_lo_pct, pos_hi_pct) in percent: normal in logit, or lognormal on
    logit + 10 for "Lognormal". The RLI and Employment tabs' linear fits
    both start here."""
    lo, hi = _logit(pos_lo_pct / 100), _logit(pos_hi_pct / 100)
    if dist == "Lognormal":
        off = 10  # shift so values are safely positive
        sigma = (np.log(hi + off) - np.log(lo + off)) / (2 * 1.282)
        mu = 0.5 * (np.log(lo + off) + np.log(hi + off))
        return np.random.lognormal(mu, max(sigma, 0), n) - off
    return np.random.normal(0.5 * (lo + hi), max((hi - lo) / (2 * 1.282), 0), n)


@st.cache_data
def load_rli_data():
    models = []
    for r in _RLI_RAW:
        models.append({
            'name': r['name'],
            'date': datetime.strptime(r['date'], '%Y-%m-%d'),
            'rli_score': r['rli_score'],
        })
    models.sort(key=lambda m: m['date'])

    # Frontier detection: running max
    max_score = -float('inf')
    for m in models:
        if m['rli_score'] > max_score:
            max_score = m['rli_score']
            m['is_frontier'] = True
        else:
            m['is_frontier'] = False

    return models
