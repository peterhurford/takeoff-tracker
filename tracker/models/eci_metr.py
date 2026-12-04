"""The ECI-to-METR horizon conversion, refit by `refit_eci_metr.py`."""

import csv

import numpy as np

from tracker import datasets
from tracker.config import data_path
from tracker.fmt import fmt_hrs


def _eci_metr_hover(eci_score):
    """Hover lines: the METR p50 and p80 horizons `_ECI_METR_FIT` gives this ECI score."""
    _, p50_lo, p50_hi = _eci_to_metr_p50_min(eci_score)
    _, p80_lo, p80_hi = _eci_to_metr_p80_min(eci_score)
    return (f"<br>METR p50: {fmt_hrs(p50_lo / 60)}\u2013{fmt_hrs(p50_hi / 60)}"
            f"<br>METR p80: {fmt_hrs(p80_lo / 60)}\u2013{fmt_hrs(p80_hi / 60)}")


# METR model keys whose Epoch ECI name differs; the rest match it case-insensitively.
_METR_ECI_ALIASES = {
    "gpt_3_5_turbo_instruct": "GPT-3.5 Turbo (Jun 2023)", "gpt_4": "GPT-4 (Mar 2023)",
    "gpt_4_1106_inspect": "GPT-4 Turbo (Nov 2023)", "gpt_4_turbo_inspect": "GPT-4 Turbo (Apr 2024)",
    "gpt_4o_inspect": "GPT-4o (May 2024)", "claude_3_opus_inspect": "Claude 3 Opus",
    "claude_3_5_sonnet_20240620_inspect": "Claude 3.5 Sonnet",
    "claude_3_5_sonnet_20241022_inspect": "Claude 3.5 Sonnet (October 2024)",
    "o1_preview": "o1-preview", "o1_inspect": "o1", "claude_3_7_sonnet_inspect": "Claude 3.7 Sonnet",
    "o3_inspect": "o3", "claude_4_opus_inspect": "Claude Opus 4",
    "claude_4_1_opus_inspect": "Claude Opus 4.1", "gpt_5_2025_08_07_inspect": "GPT-5",
    "gemini_3_pro": "Gemini 3 Pro", "claude_opus_4_5_inspect": "Claude Opus 4.5",
    "gpt_5_2": "GPT-5.2", "claude_opus_4_6_inspect": "Claude Opus 4.6",
    "gemini_3_1_pro": "Gemini 3.1 Pro", "gpt_5_4": "GPT-5.4",
}

# METR models since 2025 that Epoch does not score.
_METR_ECI_UNSCORED = ("gpt_5_1_codex_max_inspect",)

# log2(METR horizon, minutes) = a + b * ECI, one lab-neutral line per level:
# {level: (a, b, residual sd in doublings, models)}. Written by
# `python refit_eci_metr.py --write` from `_eci_metr_fit()`; a METR or ECI refresh
# that moves the fit fails `test_eci_metr_fit_matches_the_data` until rerun.
_ECI_METR_FIT = {'p50': (-22.288, 0.1979, 0.347, 29), 'p80': (-23.716, 0.1918, 0.515, 29)}


def _eci_metr_pairs(metr_rows=None, eci_path=None):
    """(METR row, ECI score) for every METR model Epoch scores, matched by
    `_METR_ECI_ALIASES` or name; 'th11_only' rows are left out, since TH1.1
    caps their horizons near 30h."""
    eci_path = eci_path or data_path('epoch_capabilities_index.csv')
    with open(eci_path) as f:
        scores = {r['Model version'].strip().lower(): float(r['ECI Score'])
                  for r in csv.DictReader(f) if r.get('ECI Score')}
    out = []
    for m in (datasets.metr_all() if metr_rows is None else metr_rows):
        e = scores.get(_METR_ECI_ALIASES.get(m['name'], m['name']).lower())
        if e is not None and m['suite'] != 'th11_only':
            out.append((m, e))
    return out


def _eci_metr_fit(metr_rows=None, eci_path=None):
    """`_ECI_METR_FIT` as the current data gives it: OLS of log2 minutes on ECI
    over `_eci_metr_pairs`, rounded as stored."""
    pairs = _eci_metr_pairs(metr_rows, eci_path)
    out = {}
    for level in ('p50', 'p80'):
        pts = [(e, m[level + '_min']) for m, e in pairs if m.get(level + '_min')]
        x = np.array([e for e, _ in pts])
        y = np.log2([v for _, v in pts])
        b, a = np.polyfit(x, y, 1)
        sd = float(np.std(y - (a + b * x), ddof=2))
        out[level] = (round(float(a), 3), round(float(b), 4), round(sd, 3), len(pts))
    return out


def _eci_to_metr_min(eci_score, level='p50'):
    """ECI score -> METR `level` horizon in minutes (central, lo, hi), lo/hi the
    fit's 80% residual band."""
    a, b, sd, _ = _ECI_METR_FIT[level]
    central = 2 ** (a + b * eci_score)
    k = 2 ** (1.2816 * sd)
    return central, central / k, central * k


def _eci_to_metr_p50_min(eci_score):
    return _eci_to_metr_min(eci_score, 'p50')


def _eci_to_metr_p80_min(eci_score):
    return _eci_to_metr_min(eci_score, 'p80')
