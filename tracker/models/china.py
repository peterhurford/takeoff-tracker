"""China against the US: effective compute, the ECI forecast, frontier gaps and per-company
buildout timing (docs/china-pacing.md)."""

from datetime import datetime, timedelta
import bisect
import csv
import os
import re

import numpy as np
import streamlit as st

from tracker import datasets
from tracker.config import _APP_SEED, DATA_DIR, data_path, N_SAMPLES
from tracker.stats import _seeded_rng, fit_line
from tracker.data.eci import _best_per_date, _eci_mtime, load_eci_frontier
from tracker.data.datacenters import _DAYS_2MO
from tracker.models.datacenters import (
    _CC_CN_COMPUTE_HI, _CC_CN_COMPUTE_LO, _DC_CN_ACCESS_ABROAD, _dc_country_groups,
    _dc_country_steps, _DC_CTY_CN, _DC_CTY_CN_ACCESS, _DC_CTY_CN_DOMESTIC, _dc_cty_fit,
    _DC_CTY_PLAN_HORIZON_DAYS, _DC_CTY_US, _dc_envelope, _DC_EXCLUDE_COMPANIES, _dc_logop_ticks,
    _dc_series_for_metric, _dc_site_country, _dc_timing_shift,
)
from tracker.models.china_sources import (
    _CN_SOURCES, _CN_SRC_IN_CHINA, _cn_src_mtime, _cn_src_projection, _cn_src_with_policy,
    load_china_compute_sources,
)
from tracker.models.world_compute import (
    _wc_central_shares, _wc_central_split, _WC_CN, _WC_LABELS, _wc_split_paths, _wc_stock_z,
    _wc_stocks,
)


# A model ships ~1mo after its training run finishes (post-training, evals,
# safety), calibrated to observed train-finish → announce gaps. Used both to
# date model runs and to expand a buildout milestone into its DC-online /
# training / model-out timeline.
_CC_RUN_COMPLETION_LAG = timedelta(days=30)


def _cn_smuggled_share(rows, in_china_only=True):
    """Smuggled share of a period's total, over the in-China sources or all."""
    keys = _CN_SRC_IN_CHINA if in_china_only else tuple(rows)
    tot = sum(rows[k][0] for k in keys)
    return rows["smuggled"][0] / tot if tot else 0.0


# China tab (slug `china`; was Compute/capabilities/diffusion, `computecap`)
_CC_RESET_KEYS = ["cc_run", "cc_end_year", "cc_company", "cc_vsus_log",
                  "cc_co_view"]
_CC_DEFAULTS = {"cc_run": "2-month run", "cc_end_year": 2029,
                "cc_company": "OpenAI", "cc_vsus_log": False,
                "cc_co_view": "Published numbers only"}

# Where this tab's time charts open, matching the Data Centers tab's default.
_CC_X_START = datetime(2025, 1, 1)
_CC_END_YEARS = [2027, 2028, 2029, 2030, 2031]

# Fixed segment boundaries for the frontier-compute growth breakdown. Each entry
# is (label, start, end); the last segment is the planned/under-construction tail.
_CC_SEGMENTS = [
    ("2021–2023", datetime(2021, 1, 1), datetime(2023, 7, 1)),
    ("2023 H2 – 2025 H1", datetime(2023, 7, 1), datetime(2025, 7, 1)),
    ("2025 H2 – today", datetime(2025, 7, 1), None),       # end filled with _today
    ("Planned 2026–2028", None, datetime(2029, 1, 1)),      # start filled with _today
]

_CC_PROJECTED = 'projected \u2192'


# ══════════════════════════════════════════════════════════════════════════
# Compute ⟷ ECI (bottom of Data Centers) and the China tab — does data-center FLOP predict ECI?
# ══════════════════════════════════════════════════════════════════════════
def _cc_logop_yaxis(fig, title):
    """Label a hand-built compute figure's log y-axis in log₁₀ operations.

    The Data Centers tab routes its charts through `_dc_layout(kind='flop')`;
    these figures build their axis inline, so they get the same treatment here:
    the plotted value stays the raw operation count and only the tick text is
    logged. Tick positions are read off whatever the traces actually cover, and
    no explicit range is set, so plotly keeps autoscaling.
    """
    vals = []
    for tr in fig.data:
        for y in (getattr(tr, 'y', None) or []):
            if isinstance(y, (int, float)) and np.isfinite(y) and y > 0:
                vals.append(y)
    ticks = (_dc_logop_ticks([np.log10(min(vals)) - 0.05,
                              np.log10(max(vals)) + 0.05], True)
             if vals else None)
    ax = dict(title_text=title, type='log', gridcolor='rgba(0,0,0,0.12)',
              tickfont=dict(color='#222'), title_font=dict(color='#222'))
    if ticks is not None:
        ax.update(tickmode='array', tickvals=ticks[0], ticktext=ticks[1])
    fig.update_yaxes(**ax)


def _cc_trainflop_frontier(dcs, cap_date, with_names=False,
                           key='train_flop', run_days=_DAYS_2MO):
    """Running-max frontier of train-FLOP across AI-lab sites.

    `key`/`run_days` pick the training-run window — the loader's 2-month
    'train_flop' (default) or 6-month 'train_flop_6mo' column, exactly the
    DC/Pacing tabs' metric pair. Returns [(date, flop), …] sorted by date,
    with every point shifted forward by one training run (a run on a site
    available at D only finishes at D+run), matching the Data Centers tab.
    Monotonic non-decreasing.

    Every company in _DC_EXCLUDE_COMPANIES is dropped here **unconditionally**,
    which is deliberately stricter than the Data Centers tab: that tab now
    charts the big neutral hosts (_dc_hidden_companies), because a chart of
    where the compute is should show a 3.7M-H100 site whoever the landlord is.
    This frontier is not that. It is the compute half of a compute-vs-capability
    comparison, so every point has to be attributable to a lab that ships
    models — and QTS and DayOne sites have no recorded tenant at all. Crediting
    their capacity to nobody would raise the frontier without any capability to
    match it, distorting the fitted rates and China's ETA downstream. The two
    frontiers therefore differ on purpose; the Data Centers tab says so.
    """
    series = _dc_series_for_metric(dcs, key, cap_date=cap_date)
    series = {n: v for n, v in series.items()
              if v['company'] not in _DC_EXCLUDE_COMPANIES}
    # The same milestone the DC tab's "Date points at" selector calls
    # "Training run finished": capacity online at D trains a model by D+run.
    shift = timedelta(days=_dc_timing_shift("Training run finished", run_days))
    series = {n: {'company': v['company'],
                  'pts': [(d + shift, val) for d, val in v['pts']]}
              for n, v in series.items()}
    env = _dc_envelope(series)
    out = []
    best = 0.0
    best_name = None
    best_date = None       # date the current record was set (a fixed expansion)
    for d, v, name, _co in env:
        if v is None or v <= 0:
            continue
        if v > best:
            best, best_name, best_date = v, name, d
        out.append((d, best, best_name, best_date) if with_names else (d, best))
    return out


def _cc_loglinear_slope(pts):
    """OLS slope of log10(value) on years for [(date, value>0), …].

    Returns (slope_oom_per_year, intercept, year0_datetime) or None if <2 points.
    """
    usable = [(d, v) for d, v in pts if v is not None and v > 0]
    if len(usable) < 2:
        return None
    d0 = usable[0][0]
    x = np.array([(d - d0).days / 365.25 for d, _ in usable])
    y = np.array([np.log10(v) for _, v in usable])
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept), d0


def _cc_segment_fits(frontier_pts, today):
    """Per-segment growth of the FLOP frontier.

    Returns a list of dicts: {label, start, end, n, slope_oom, mult, doubling_mo,
    fit_x:[d0,d1], fit_y:[v0,v1]} — one per _CC_SEGMENTS entry with ≥2 points.
    """
    fits = []
    for label, start, end in _CC_SEGMENTS:
        seg_start = start if start is not None else today
        seg_end = end if end is not None else today
        seg = [(d, v) for d, v in frontier_pts if seg_start <= d <= seg_end]
        fit = _cc_loglinear_slope(seg)
        if fit is None:
            continue
        slope, intercept, d0 = fit
        mult = 10.0 ** slope
        doubling_mo = (12.0 * np.log10(2) / slope) if slope > 0 else float('inf')
        # Two endpoints of the fit line for plotting.
        xs = [seg[0][0], seg[-1][0]]
        ys = [10.0 ** (intercept + slope * ((d - d0).days / 365.25)) for d in xs]
        fits.append({
            'label': label, 'start': xs[0], 'end': xs[1], 'n': len(seg),
            'slope_oom': slope, 'mult': mult, 'doubling_mo': doubling_mo,
            'fit_x': xs, 'fit_y': ys,
        })
    return fits


def _cc_decomp(rows):
    """Regress ECI on log10(training FLOP) and time; decompose frontier growth.

    Returns a dict of fit statistics, or None if too few models. `a_partial` is
    the time-controlled compute coefficient (ECI per 10× FLOP), `a_solo` is the
    compute-only coefficient, `b_time` is ECI/year holding compute fixed.
    `frontier_compute_oom` and `eci_frontier_slope` describe the running-max-ECI
    frontier subset.
    """
    if len(rows) < 10:
        return None
    d0 = rows[0]['date']
    lc = np.array([m['log10_flop'] for m in rows])
    eci = np.array([m['eci'] for m in rows])
    t = np.array([(m['date'] - d0).days / 365.25 for m in rows])

    def _ols(X, y):
        X1 = np.column_stack([X, np.ones(len(y))])
        beta, _, _, _ = np.linalg.lstsq(X1, y, rcond=None)
        yh = X1 @ beta
        ss_res = float(((y - yh) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
        return beta, r2

    beta_c, r2_c = _ols(lc, eci)                       # ECI ~ compute
    beta_t, r2_t = _ols(t, eci)                        # ECI ~ time
    beta_j, r2_j = _ols(np.column_stack([lc, t]), eci)  # ECI ~ compute + time

    # Frontier subset (running-max ECI) growth rates.
    fr = [m for m in rows if m.get('is_eci_frontier')]
    fr_compute_oom = None
    eci_frontier_slope = None
    if len(fr) >= 2:
        df0 = fr[0]['date']
        xf = np.array([(m['date'] - df0).days / 365.25 for m in fr])
        fr_compute_oom = float(np.polyfit(xf, np.array([m['log10_flop'] for m in fr]), 1)[0])
        eci_frontier_slope = float(np.polyfit(xf, np.array([m['eci'] for m in fr]), 1)[0])

    return {
        'n': len(rows),
        'a_solo': float(beta_c[0]), 'r2_compute': r2_c,
        'b_time_solo': float(beta_t[0]), 'r2_time': r2_t,
        'a_partial': float(beta_j[0]), 'b_time': float(beta_j[1]), 'r2_joint': r2_j,
        'corr_compute_time': float(np.corrcoef(lc, t)[0, 1]),
        'frontier_compute_oom': fr_compute_oom,
        'eci_frontier_slope': eci_frontier_slope,
        'n_frontier': len(fr),
        'flop_min': float(lc.min()), 'flop_max': float(lc.max()),
    }


# Iso-ECI capability bands used for the algorithmic-efficiency fits.
_CC_BANDS = [105, 115, 125]
_CC_BAND_HALFWIDTH = 4.0

# Iso-compute bands (log10 FLOP centers, ± half-dex) for the mirror-image view:
# hold the compute budget fixed and watch ECI climb over time.
_CC_COMPUTE_BANDS = [23.5, 24.5, 25.5]
_CC_CBAND_HALFWIDTH = 0.5


def _cc_efficiency(rows):
    """Algorithmic efficiency: how fast the compute for a *fixed* ECI falls.

    Fits the inverse regression log10(FLOP) = α·ECI + βₜ·t + c (compute as the
    outcome), so −βₜ is the order-of-magnitude/year reduction in compute needed
    to hold capability constant, and 1/α is ECI points per 10× compute. Also
    fits per-band iso-ECI lines for the chart. Returns None if too few models.
    """
    if len(rows) < 10:
        return None
    d0 = rows[0]['date']
    eci = np.array([m['eci'] for m in rows])
    t = np.array([(m['date'] - d0).days / 365.25 for m in rows])
    lc = np.array([m['log10_flop'] for m in rows])

    X = np.column_stack([eci, t, np.ones(len(rows))])
    beta, _, _, _ = np.linalg.lstsq(X, lc, rcond=None)
    yh = X @ beta
    ss_tot = float(((lc - lc.mean()) ** 2).sum())
    r2 = 1 - float(((lc - yh) ** 2).sum()) / ss_tot if ss_tot > 0 else float('nan')
    alpha = float(beta[0])
    g_inv = -float(beta[1])                 # OOM/yr, all-data inverse-regression

    bands = []
    band_slopes = []
    for center in _CC_BANDS:
        members = [m for m in rows if abs(m['eci'] - center) <= _CC_BAND_HALFWIDTH]
        if len(members) < 5:
            continue
        bx = np.array([(m['date'] - d0).days / 365.25 for m in members])
        by = np.array([m['log10_flop'] for m in members])
        s, b = np.polyfit(bx, by, 1)
        if s >= 0:                          # noisy edge band: skip the fit line
            continue
        xs = [members[0]['date'], members[-1]['date']]
        ys = [b + s * ((d - d0).days / 365.25) for d in xs]
        bands.append({'center': center, 'n': len(members), 'slope': float(s),
                      'fit_x': xs, 'fit_y': ys})
        band_slopes.append(-float(s))

    # Central estimate: average the all-data inverse fit with the band median,
    # which are the two non-dilution-inflated views. Report the spread too.
    band_med = float(np.median(band_slopes)) if band_slopes else g_inv
    g_central = (g_inv + band_med) / 2.0
    g_lo, g_hi = min(g_inv, band_med), max(g_inv, band_med)

    def _months(factor, g):
        return float(np.log10(factor) / g * 12) if g > 0 else float('inf')

    times = {f: {'central': _months(f, g_central),
                 'lo': _months(f, g_hi),     # more efficiency → fewer months
                 'hi': _months(f, g_lo)}
             for f in (2, 5, 10)}

    return {
        'n': len(rows), 'alpha': alpha, 'eci_per_oom': 1.0 / alpha if alpha else float('nan'),
        'g_inv': g_inv, 'band_median': band_med, 'g_central': g_central,
        'g_lo': g_lo, 'g_hi': g_hi, 'algo_mult': 10.0 ** g_central, 'r2': r2,
        'bands': bands, 'times': times,
    }


def _cc_iso_compute(rows):
    """Mirror of _cc_efficiency: hold compute fixed, watch ECI rise over time.

    Within each compute band (log10 FLOP ± half-dex) fits ECI = s·t + b, so s is
    ECI points/year of capability gain at a *constant* compute budget. Returns
    per-band fit lines plus the median rate, or None if too few models.
    """
    if len(rows) < 10:
        return None
    d0 = rows[0]['date']
    bands = []
    slopes = []
    for clog in _CC_COMPUTE_BANDS:
        mem = [m for m in rows if abs(m['log10_flop'] - clog) <= _CC_CBAND_HALFWIDTH]
        if len(mem) < 5:
            continue
        bx = np.array([(m['date'] - d0).days / 365.25 for m in mem])
        by = np.array([m['eci'] for m in mem])
        s, b = np.polyfit(bx, by, 1)
        if s <= 0:
            continue
        xs = [mem[0]['date'], mem[-1]['date']]
        ys = [b + s * ((d - d0).days / 365.25) for d in xs]
        bands.append({'center': clog, 'n': len(mem), 'slope': float(s),
                      'fit_x': xs, 'fit_y': ys})
        slopes.append(float(s))
    if not bands:
        return None
    return {'bands': bands, 'eci_per_yr': float(np.median(slopes)),
            'lo': float(min(slopes)), 'hi': float(max(slopes))}


def _cc_phys_share(g_recent, g_algo):
    """Physical compute's share of ECI growth at compute pace `g_recent` and algorithmic pace `g_algo` (OOM/yr)."""
    return g_recent / (g_recent + g_algo) if (g_recent + g_algo) else 0.0


def _cc_engine_shares(dec, eff, isoc, fits):
    """The two-engine split of frontier ECI growth: the paces it reads and
    physical compute's share at the low, central and high algorithmic rate.

    Algorithmic efficiency is bracketed by the two exchange-rate views, which
    disagree by ~2x (regression dilution): low = iso-ECI (`eff`), high =
    iso-compute (`isoc`) converted to OOM/yr at the neutral (geometric-mean)
    exchange rate; the central rate is their geometric mean.
    """
    eci_per_oom = eff['eci_per_oom']
    g_frontier = dec['frontier_compute_oom']          # frontier-model physical OOM/yr
    obs_slope = dec['eci_frontier_slope']             # observed frontier ECI pts/yr
    g_recent = fits[-2]['slope_oom'] if len(fits) >= 2 else g_frontier   # capacity now
    g_planned = fits[-1]['slope_oom'] if len(fits) >= 1 else g_recent    # capacity planned
    g_algo_lo = eff['g_central']                      # iso-ECI family, OOM/yr
    xr_neutral = (dec['a_partial'] * eci_per_oom) ** 0.5 if dec['a_partial'] > 0 else eci_per_oom
    g_algo_hi = (isoc['eci_per_yr'] / xr_neutral) if (isoc and xr_neutral > 0) else g_algo_lo
    if g_algo_hi < g_algo_lo:
        g_algo_lo, g_algo_hi = g_algo_hi, g_algo_lo
    g_algo_mid = (g_algo_lo * g_algo_hi) ** 0.5
    return dict(
        eci_per_oom=eci_per_oom, g_frontier=g_frontier, obs_slope=obs_slope,
        g_recent=g_recent, g_planned=g_planned, xr_neutral=xr_neutral,
        share_hi=_cc_phys_share(g_recent, g_algo_lo),     # compute-favorable
        share_mid=_cc_phys_share(g_recent, g_algo_mid),
        share_lo=_cc_phys_share(g_recent, g_algo_hi))     # algo-favorable


def _cc_iso_compute_rate(rows, country, halfwidth=0.4):
    """Empirical algorithmic rate for one country: ECI/yr at a *fixed* compute
    budget.

    China's training compute is nearly flat (it clusters tightly at ~10^24.6
    FLOP), so a joint ECI-on-compute+time OLS can't separate the compute and
    algorithm terms — they're collinear. Holding compute roughly constant by
    construction (a band around the country's median log10 FLOP) sidesteps that:
    the resulting ECI-vs-time slope is a clean read of capability gained per year
    at a constant compute budget — i.e. the algorithmic-efficiency rate. Returns
    (rate ECI/yr, n_models, median_log10_flop) or (None, 0, None) if too sparse.
    """
    sub = [m for m in rows if m.get('country') == country]
    if len(sub) < 8:
        return None, 0, None
    med = float(np.median([m['log10_flop'] for m in sub]))
    band = [m for m in sub if abs(m['log10_flop'] - med) <= halfwidth]
    if len(band) < 8:
        return None, 0, None
    d0 = min(m['date'] for m in band)
    x = np.array([(m['date'] - d0).days / 365.25 for m in band])
    y = np.array([m['eci'] for m in band])
    s, _ = np.polyfit(x, y, 1)
    return float(s), len(band), med


# Epoch's estimate of pure pretraining algorithmic efficiency (~doubling every
# 8-9 months) — the floor for frontier progress with no stronger teacher.
_CC_PRETRAIN_ALGO_OOM = 0.4

# How long the already-leaked methods stock keeps paying out after the leak
# is cut — the diffusion channel's absorption ramp.
_CC_DIFF_ABSORB_YRS = 1.0

# Frontier-grade compute screen (OOM below the running-max training run).
# Near-frontier ECI reached well below frontier compute is the distillation
# fingerprint itself — DeepSeek/Qwen/Kimi ride within ~5 ECI of the frontier
# at 10–100× less compute — so a capability margin alone lets the heaviest
# distillers into the "can't-distill" control.
_CC_FG_FLOP_MARGIN = 1.0


def _cc_frontier_grade_algo(cc_rows, eci_all, margin=5.0,
                            flop_margin=_CC_FG_FLOP_MARGIN):
    """The _cc_decomp regression on frontier-grade models only.

    Frontier-grade = within `margin` ECI of the running frontier at release
    AND trained within `flop_margin` OOM of the running-max training run —
    the subset least able to have leaned on a stronger teacher. `eci_all`
    must be the full-window series (`load_eci_frontier(full_window=True)`):
    the ECI tab's Feb-2024 cutoff would leave every earlier model with no
    frontier to compare against, and such rows are dropped here, never
    admitted (they used to be, which propped up a spurious two-way
    coefficient gradient). Returns {'a_partial', 'b_time', 'n'} or None.

    The distillation fingerprint that survives the fix is one-way: this
    refit's b_time runs ~2–3 ECI/yr below the all-model fit's (followers
    ride a teacher; the frontier cannot). a_partial does NOT rise —
    reasoning-era models reach the frontier at sub-frontier compute, so the
    frontier-grade compute slope is flatter than pooled, not steeper.
    """
    fr = sorted(eci_all, key=lambda m: m['date'])
    run_d, run_v, best = [], [], 0.0
    for m in fr:
        best = max(best, m['eci_score'])
        run_d.append(m['date'])
        run_v.append(best)
    if not run_d:
        return None

    def _fr_at(d):
        i = bisect.bisect_right(run_d, d) - 1
        return run_v[i] if i >= 0 else None

    rows_s = sorted(cc_rows, key=lambda m: m['date'])
    fd, fv, mx = [], [], -float('inf')
    for m in rows_s:
        mx = max(mx, m['log10_flop'])
        fd.append(m['date'])
        fv.append(mx)

    def _flopmax_at(d):
        return fv[bisect.bisect_right(fd, d) - 1]

    sub = []
    for r in rows_s:
        f = _fr_at(r['date'])
        if f is None:
            continue                    # predates the frontier series
        if (r['eci'] >= f - margin
                and r['log10_flop'] >= _flopmax_at(r['date']) - flop_margin):
            sub.append(r)
    dec = _cc_decomp(sub)
    if dec is None:
        return None
    return {'a_partial': float(dec['a_partial']),
            'b_time': float(dec['b_time']), 'n': len(sub)}


def _cc_cn_level_offset(cc_rows, halfwidth=0.5, min_each=6):
    """China's ECI premium at matched compute and date, in points.

    The country dummy in ECI ~ t + is_CN + log10(FLOP) over US+China models
    inside a band around China's median training compute, fit from the date
    both countries are present in the band. Competitive distillation shows
    up here as a *level* — points banked at a given compute budget — not as
    a faster iso-compute rate: the two countries' band slopes are
    statistically indistinguishable, so this offset is the measured size of
    the distillation edge. Returns (offset_pts, n) or None when either
    country is too thin in the band.
    """
    cn = [m for m in cc_rows if m.get('country') == 'China']
    us = [m for m in cc_rows if m.get('country') == 'United States of America']
    if len(cn) < min_each or len(us) < min_each:
        return None
    med = float(np.median([m['log10_flop'] for m in cn]))
    band = [m for m in cn + us if abs(m['log10_flop'] - med) <= halfwidth]
    b_cn = [m for m in band if m['country'] == 'China']
    b_us = [m for m in band if m['country'] != 'China']
    if len(b_cn) < min_each or len(b_us) < min_each:
        return None
    start = max(min(m['date'] for m in b_cn), min(m['date'] for m in b_us))
    band = [m for m in band if m['date'] >= start]
    b_cn = [m for m in band if m['country'] == 'China']
    b_us = [m for m in band if m['country'] != 'China']
    if len(b_cn) < min_each or len(b_us) < min_each:
        return None
    d0 = min(m['date'] for m in band)
    t = np.array([(m['date'] - d0).days / 365.25 for m in band])
    y = np.array([m['eci'] for m in band])
    c = np.array([1.0 if m['country'] == 'China' else 0.0 for m in band])
    lc = np.array([m['log10_flop'] for m in band])
    X = np.column_stack([t, c, lc, np.ones(len(band))])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[1]), len(band)


def _cc_cn_pace_band(cn_fr, r_central):
    """Pace-factor (lo, hi, obs) reality-checking a bottom-up rate against
    China's observed frontier slope over _CC_GAP_WINDOWS; obs is None when
    the observed slopes are unavailable. Shared by the CC China-crossing
    section and the Pacing tab's pause panel so the two can't disagree."""
    obs = [s for s in (_cc_frontier_eci_slope(cn_fr, cut)
                       for _, cut in _CC_GAP_WINDOWS) if s and s > 0]
    if obs and r_central > 0:
        return (min(0.85, min(obs) / r_central),
                max(1.15, max(obs) / r_central), obs)
    return 0.85, 1.15, None


def _cc_tight_fg(cc_rows, eci_all=None):
    """(fit, margin): the frontier-grade refit at margin 3 when it has the rows
    to fit, else at the default margin; fit is None when neither fits.
    `eci_all` defaults to the full-window frontier."""
    if eci_all is None:
        eci_all = load_eci_frontier(mtime=_eci_mtime(), full_window=True)
    fg = _cc_frontier_grade_algo(cc_rows, eci_all, margin=3.0)
    if fg:
        return fg, 3.0
    return _cc_frontier_grade_algo(cc_rows, eci_all), _cc_frontier_grade_algo.__defaults__[0]


def _cc_innovation_algo_band(cc_rows, eci_all=None):
    """(lo, hi) ECI/yr for algorithmic progress with no stronger teacher.

    The measured iso-compute rates include distillation, which a true frontier
    cannot use. Two near-frontier measurements bracket the rate: lo = the
    tight (±3) frontier-grade refit's time coefficient — still
    teacher-adjacent, so even the low end is generous — floored at the
    pretraining-efficiency prior × the frontier-grade exchange rate; hi = the
    top iso-compute band's own rate (internal-teacher distillation remains,
    hence an upper bound). None when the fits are unavailable. `eci_all`,
    when given, must be the full-window frontier series — the default load.
    """
    isoc = _cc_iso_compute(cc_rows)
    dec = _cc_decomp(cc_rows)
    if isoc is None or dec is None or not isoc.get('bands'):
        return None
    top = max(isoc['bands'], key=lambda b: b['center'])
    hi = float(top['slope'])
    if eci_all is None:
        eci_all = load_eci_frontier(mtime=_eci_mtime(), full_window=True)
    fg = _cc_tight_fg(cc_rows, eci_all)[0]
    a_ref = fg['a_partial'] if fg else dec['a_partial']
    lo = _CC_PRETRAIN_ALGO_OOM * a_ref
    if fg:
        lo = max(lo, fg['b_time'])
    return (min(lo, hi), max(lo, hi))


def _cc_pure_innovation_band(cc_rows, eci_all=None):
    """(lo, hi) ECI/yr for innovation alone — no distillation *and* no
    diffusion of others' methods: the pretraining-efficiency prior × the
    frontier-grade exchange rate, up to the no-external-distillation band's
    own floor (which still includes diffusion, hence the ceiling). None when
    the underlying fits are unavailable."""
    band = _cc_innovation_algo_band(cc_rows, eci_all)
    dec = _cc_decomp(cc_rows)
    if band is None or dec is None:
        return None
    if eci_all is None:
        eci_all = load_eci_frontier(mtime=_eci_mtime(), full_window=True)
    fg = _cc_tight_fg(cc_rows, eci_all)[0]
    a_ref = fg['a_partial'] if fg else dec['a_partial']
    lo = _CC_PRETRAIN_ALGO_OOM * a_ref
    hi = band[0]
    return (min(lo, hi), max(lo, hi))


def _cc_cn_channels(cc_rows, cn_fr, a_partial, g_lo=None, g_hi=None,
                    g_hist=None):
    """China's observed frontier growth split into channels, ECI/yr.

    `obs` (the frontier slope since `_CC_CALIB_SINCE`) = `compute` (a_partial
    x `g_hist`, the compute growth China had over that window,
    `_CC_CN_HIST_COMPUTE` by default) + `diffusion` (no-external-teacher band mid minus
    the pure-innovation band mid) + `distillation` (all-band iso-compute rate
    minus the top band's) + `innovation` (the residual). The China tab's
    drivers breakdown, Takeoff's China run and the Pacing tab's crossing sim read
    these, so the tabs size distillation alike. `pure`, `inno` and `algo` are
    the sim's bands re-centred on them, keeping the source bands' widths.
    `compute_fwd` is the same term at the forward band's mid (`g_lo`, `g_hi`):
    below `compute` when China's compute growth is slowing. None when a fit
    is unavailable.
    """
    g_lo = _CC_CN_COMPUTE_LO if g_lo is None else g_lo
    g_hi = _CC_CN_COMPUTE_HI if g_hi is None else g_hi
    obs = _cc_frontier_eci_slope(cn_fr, _CC_CALIB_SINCE)
    isoc = _cc_iso_compute(cc_rows)
    inno = _cc_innovation_algo_band(cc_rows)
    pure = _cc_pure_innovation_band(cc_rows)
    if not (obs and isoc and isoc.get('bands') and inno and pure):
        return None
    top = max(isoc['bands'], key=lambda b: b['center'])
    dist = max(isoc['eci_per_yr'] - top['slope'], 0.0)
    diff = max(0.5 * (inno[0] + inno[1]) - 0.5 * (pure[0] + pure[1]), 0.0)
    comp = a_partial * (_CC_CN_HIST_COMPUTE if g_hist is None else g_hist)
    innov = max(obs - comp - diff - dist, 0.0)
    nodist, algo = innov + diff, innov + diff + dist
    hw_p, hw_i = 0.5 * (pure[1] - pure[0]), 0.5 * (inno[1] - inno[0])
    return {
        'obs': obs, 'compute': comp, 'compute_fwd': a_partial * 0.5 * (g_lo + g_hi),
        'innovation': innov, 'diffusion': diff,
        'distillation': dist,
        'pure': (max(innov - hw_p, 0.0), min(innov + hw_p, nodist)),
        'inno': (max(nodist - hw_i, 0.0), nodist + hw_i),
        'algo': (algo - hw_i, algo, algo + hw_i),
    }


def _cc_quarter_ends(start, end):
    """Quarter-end dates strictly after `start` and through `end` (inclusive)."""
    out = []
    for yr in range(start.year, end.year + 1):
        for mo, dy in ((3, 31), (6, 30), (9, 30), (12, 31)):
            qd = datetime(yr, mo, dy)
            if qd > start and qd <= end:
                out.append(qd)
    return out


def _cc_country_frontier(models, country):
    """Running-max ECI frontier for one country, as [(date, score, name), …].

    `models` is the load_eci_frontier() list (each has 'country', 'eci_score',
    'date', 'display_name'). We recompute the running max *within* the country so
    each side's own frontier is independent of the other's.
    """
    grp = sorted((m for m in models if m.get('country') == country),
                 key=lambda m: m['date'])
    out = []
    best = -float('inf')
    for m in _best_per_date(grp, lambda m: m['eci_score']):
        if m['eci_score'] > best:
            best = m['eci_score']
            out.append((m['date'], m['eci_score'],
                        m.get('display_name') or m.get('name', '')))
    return out


def _cc_frontier_anchor(fr):
    """Where a country's projection starts, as (date, mid, half, name): the
    newest record's date and name, its level the mean of that record and the
    previous one carried to its date on the frontier's trend since
    `_CC_CALIB_SINCE`, `half` their half-difference. A record a hair above the
    last cannot erase the trend growth since, nor a jump above trend set the
    level alone; sims draw each path's start uniformly over mid ± half.
    Carrying every record forward instead would pick the biggest past jump
    (DeepSeek-R1, o1)."""
    d, e, name = fr[-1]
    rate = _cc_frontier_eci_slope(fr, _CC_CALIB_SINCE) if len(fr) >= 2 else None
    if rate is None:
        return d, e, 0.0, name
    d0, e0, _ = fr[-2]
    carried = e0 + rate * (d - d0).days / 365.25
    return d, 0.5 * (e + carried), 0.5 * abs(e - carried), name


def _cc_country_compute_frontier(rows, country):
    """Running-max *training-compute* frontier for one country, from the models
    that disclose FLOP, as [(date, log10_flop, eci, model_name), …].

    This is the largest disclosed training run to date on each side — the compute
    trajectory itself, the thing export controls actually constrain. Also returns
    the OLS growth rate (OOM/yr) over that frontier.
    """
    grp = sorted((m for m in rows if m.get('country') == country),
                 key=lambda m: m['date'])
    pts = []
    best = -float('inf')
    for m in grp:
        if m['log10_flop'] > best:
            best = m['log10_flop']
            pts.append((m['date'], m['log10_flop'], m['eci'],
                        m.get('name') or 'frontier model'))
    if len(pts) < 2:
        return pts, None
    b = pts[0][0]
    g = float(np.polyfit(
        np.array([(d - b).days / 365.25 for d, lf, s, n in pts]),
        np.array([lf for d, lf, s, n in pts]), 1)[0])
    return pts, g


def _eci_months_behind(us_fr, score, at_date):
    """Months `score` lags the US ECI frontier's linear trend, at `at_date`.

    `us_fr` is [(date, score, name), …] — a running-max US frontier. This is the
    same gap-in-time metric the ECI China tab reports, factored out so both
    places define it identically. Positive = behind the US trend; negative =
    ahead. Returns NaN if the US trend is flat/declining.
    """
    base = us_fr[0][0]
    days = np.array([(d - base).days for d, s, n in us_fr], dtype=float)
    scores = np.array([s for d, s, n in us_fr])
    intercept, slope = fit_line(days, scores)
    if slope <= 0:
        return float('nan')
    us_date = base + timedelta(days=float((score - intercept) / slope))
    return (at_date - us_date).days / 30.44


# Windows for the country frontier-slope sensitivity band. Central = the
# post-catch-up regime we commit to; the band spans the full record (China still
# closing the 2023 gap) to 2025-only (the US pulling ahead fastest).
_CC_GAP_WINDOWS = [
    ("full record", datetime(2023, 1, 1)),
    ("since 2024", datetime(2024, 1, 1)),
    ("2025 only", datetime(2025, 1, 1)),
]

# Forward compute-growth ranges per country, for the Chart-A cones.
#
# US is MEASURED: Epoch's data-center buildout (committed/under-construction) gives
# a data-backed range — the recent built pace (~3×/yr) down to the planned 2026–28
# pipeline (~2×/yr). Those segment slopes are read live from the DC data, so no
# US constant lives here.
#
# China is still a JUDGMENT call, but no longer unchecked. Epoch's catalogue now
# holds a handful of Chinese sites (VNET Ulanqab…) plus the China-accessible
# Johor sites, and the Data Centers tab's by-country panel projects
# them; _cc_country_pace_check() reads that same engine here. The band stays a
# hand-set constant rather than that fit because the two measure different
# things: the catalogue pace is *buildings* (and China-accessible is a from-zero
# ramp the DC tab itself flags as running hot), while this band is the growth of
# China's largest *coherent single-cluster training run* — capped by export
# controls on leading-edge chips and, more bindingly, on the networking to fuse
# dispersed chips into one run. Low end = controls bite / stockpiles deplete;
# high end = China sustains its most recent disclosed leg (~2×/yr). The band is
# kept at or below the catalogue's paces (CHINA_COMPUTE_JUDGMENTS.md records
# the evidence) — TestCcCnComputeBand pins that against
# the live data; if a refresh breaks it, retarget these deliberately. It is
# also mainland China's pace past the catalogued plans on the Data Centers and
# Pacing tabs (_dc_cty_pace), so moving it moves those projections too.
# China's largest-cluster compute growth over the calibration window (since
# 2024), which the channel split credits to compute: the catalogue's
# China-accessible fit at the Johor usable share (~x2.12/yr), matching its
# domestic-only fit (~x2.08). The forward band below is slower, so China
# decelerates. CHINA_COMPUTE_JUDGMENTS.md §8.
_CC_CN_HIST_COMPUTE = float(np.log10(2.12))


def _cc_country_pace_check(today):
    """Largest-site train-FLOP pace per country, from the DC tab's own engine.

    Runs _dc_country_steps + _dc_cty_fit exactly as the Data Centers tab's
    by-country panel does (no pooling, fit window clipped at the plan horizon,
    unfiltered site list — a landlord's hall is capacity in its country), and
    returns {label: fit-or-None} for the US, China-accessible and
    China-domestic series. Used to cross-check this tab's segment fits (US)
    and the hand-set _CC_CN_COMPUTE band (China) in captions and tests, so
    the two tabs can't silently disagree about either country's compute pace.
    Always the 2-month 'train_flop' column: the 6-month values are a constant
    multiple, so the fitted paces this returns are identical either way.
    """
    series = _dc_series_for_metric(datasets.dc_all(), 'train_flop')
    country_of = {dc['name']: _dc_site_country(dc) for dc in datasets.dc_all()}
    groups = _dc_country_groups(series, country_of, 'abroad')
    groups[_DC_CTY_CN_DOMESTIC] = [n for n in series
                                   if country_of.get(n) == _DC_CTY_CN]
    t_end = today + timedelta(days=_DC_CTY_PLAN_HORIZON_DAYS)
    return {label: _dc_cty_fit(_dc_country_steps(series, groups.get(label, []),
                                                 'site', {}), t_end=t_end)
            for label in (_DC_CTY_US, _DC_CTY_CN_ACCESS, _DC_CTY_CN_DOMESTIC)}


# China cluster-capacity estimate — largest *single cluster's* 2-month training
# FLOP, to match the US buildout line (which is the largest single site, not a
# national total). No Epoch buildout data for China, so this is a judgment
# (mid-2026):
#  • China's *total* fleet is large — mostly smuggled / third-country-routed
#    NVIDIA (H100/H800/H20/B200) plus a domestic Huawei Ascend fleet (~250–300k
#    usable 910C in 2026, HBM-capped; SemiAnalysis). But total compute ≠ one
#    cluster: smuggled chips arrive dispersed, and the networking gear to fuse
#    them into one coherent training run is itself export-controlled.
#  • So the binding constraint is the largest *single* coherent cluster. We anchor
#    capacity on China's largest *demonstrated* run and add only modest headroom:
#    being compute-constrained, China likely uses most of its biggest cluster per
#    run (unlike the US, whose runs sit ~10× below capacity on efficiency slack).
_CC_CN_CAPACITY_HEADROOM_OOM = 0.5    # ~3× above the largest demonstrated run


# _CC_RUN_COMPLETION_LAG (model release lag) is defined up by the 2-month-run
# constants, since both the Data Centers tab and this section use it.
def _cc_frontier_eci_slope(fr, cutoff):
    """OLS ECI/yr of a country's running-max frontier from `cutoff` onward."""
    pts = [(d, s) for d, s, n in fr if d >= cutoff]
    if len(pts) < 2:
        return None
    base = pts[0][0]
    return float(np.polyfit(
        np.array([(d - base).days / 365.25 for d, _ in pts]),
        np.array([s for _, s in pts]), 1)[0])


# Build-up ECI rates (algorithmic term + exchange rate x compute growth) are
# scaled to each country's observed frontier slope over this window, so every
# projected line fits its own history (`_cc_rate_calibration`).
_CC_CALIB_SINCE = _CC_GAP_WINDOWS[1][1]


def _cc_rate_calibration(fr, bottom_up):
    """Observed frontier ECI/yr since `_CC_CALIB_SINCE` / a build-up rate; 1.0
    when either is unavailable."""
    obs = _cc_frontier_eci_slope(fr, _CC_CALIB_SINCE)
    return obs / bottom_up if obs and bottom_up and bottom_up > 0 else 1.0


def _cc_us_compute_band(today, horizon, run_key='train_flop',
                        run_days=_DAYS_2MO):
    """(dc_fr, g_lo, g_hi): the lab-only train-FLOP frontier and US compute
    growth in OOM/yr, low = the planned pipeline's fit, high = the 2025 H2
    built one."""
    dc_fr = _cc_trainflop_frontier(datasets.dc_all(), horizon, with_names=True,
                                   key=run_key, run_days=run_days)
    fits = _cc_segment_fits([(d, v) for d, v, n, sd in dc_fr], today)
    g_hi = next((f['slope_oom'] for f in fits
                 if f['label'].startswith('2025 H2')), 0.47)
    g_lo = next((f['slope_oom'] for f in fits
                 if f['label'].startswith('Planned')), 0.27)
    return dc_fr, g_lo, g_hi


def _cc_frontier_level_sd(fr):
    """ECI scatter of a projection anchored on a frontier point: sqrt(2) x the
    residual SD of the frontier around its own trend since `_CC_CALIB_SINCE`,
    since both the anchor and the later point sit off the trend. 0.0 when too
    few points to fit."""
    pts = [(d, s) for d, s, n in fr if d >= _CC_CALIB_SINCE]
    if len(pts) < 4:
        return 0.0
    base = pts[0][0]
    x = np.array([(d - base).days / 365.25 for d, _ in pts])
    y = np.array([s for _, s in pts])
    resid = y - np.polyval(np.polyfit(x, y, 1), x)
    return float(np.sqrt(2.0) * resid.std(ddof=2))


def _cc_pooled_decomp(rows):
    """Pooled ECI decomposition from US+China models with disclosed FLOP.

    Joint OLS of ECI on log10(FLOP) and time, returning (a_partial, b_algo):
    a_partial = ECI per ×10 compute (the exchange rate), b_algo = ECI/yr at fixed
    compute (shared algorithmic progress, since methods/open weights diffuse).
    Compute and time are collinear, so the split is approximate. Returns
    (None, None) if too few models.
    """
    sub = [m for m in rows
           if m.get('country') in ('United States of America', 'China')]
    if len(sub) < 10:
        return None, None
    d0 = min(m['date'] for m in sub)
    lc = np.array([m['log10_flop'] for m in sub])
    t = np.array([(m['date'] - d0).days / 365.25 for m in sub])
    eci = np.array([m['eci'] for m in sub])
    beta, _, _, _ = np.linalg.lstsq(
        np.column_stack([lc, t, np.ones(len(sub))]), eci, rcond=None)
    return float(beta[0]), float(beta[1])


def _cc_vs_eci_slopes(cc_rows, us_fr, cn_fr, g_us, g_cn):
    """(US, China) mid ECI/yr for the China tab's US-vs-China trend: each
    country's a_partial·g + b_algo at its compute band `(g_lo, g_hi)`,
    scaled by `_cc_rate_calibration` to its own observed slope.

    The frontier-grade refit supplies (a_partial, b_algo): the all-model
    fit's b_time is inflated by distillation among followers, which the
    frontier cannot use; the pooled fit is the fallback when the refit is
    too thin.
    """
    g_us_lo, g_us_hi = g_us
    g_cn_lo, g_cn_hi = g_cn
    a_partial, b_algo = _cc_pooled_decomp(cc_rows)
    fgm = _cc_frontier_grade_algo(
        cc_rows, load_eci_frontier(mtime=_eci_mtime(), full_window=True))
    if fgm:
        a_partial, b_algo = fgm['a_partial'], fgm['b_time']
    k_us = _cc_rate_calibration(
        us_fr, b_algo + a_partial * 0.5 * (g_us_lo + g_us_hi))
    k_cn = _cc_rate_calibration(
        cn_fr, b_algo + a_partial * 0.5 * (g_cn_lo + g_cn_hi))
    us_eci_slo = k_us * (b_algo + a_partial * g_us_lo)
    us_eci_shi = k_us * (b_algo + a_partial * g_us_hi)
    cn_eci_slo = k_cn * (b_algo + a_partial * g_cn_lo)
    cn_eci_shi = k_cn * (b_algo + a_partial * g_cn_hi)
    return 0.5 * (us_eci_slo + us_eci_shi), 0.5 * (cn_eci_slo + cn_eci_shi)


# The breakdown's sources, in stack order: (key, label, colour). Compute's
# four take `_CN_SOURCES`' channel colours; copying is magentas, China's own
# research green, the early trend floor grey.
_CC_DRIVERS = (
    ("domestic", "Compute: domestic chips", "#E34948"),
    ("legal", "Compute: legal US sales", "#2A78D6"),
    ("smuggled", "Compute: smuggled", "#EDA100"),
    ("remote", "Compute: remote access abroad", "#6250D6"),
    ("own", "Own research", "#2E9E5B"),
    ("diffusion", "US methods diffusing", "#E58FB5"),
    ("distillation", "Distillation of US models", "#B4306E"),
    ("stolen", "US software stolen", "#7A1846"),
    ("weights", "US weights stolen", "#4A0E2B"),
    ("floor", "Today's trend held (first 6 months)", "#B0B0B0"),
)
_CC_DRIVER_GREY = ("smuggled", "remote")

# The projected bars average the scenarios whose total gain sits in this
# middle band of the run, so their sources add up to a typical total.
_CC_DRIVER_MID_Q = (0.4, 0.6)


def _cc_cn_chips_added(start, end):
    """H100e each channel (`_CN_SOURCES` keys) adds to China's compute between
    two dates: the stored and projected yearly flows
    (`load_china_compute_sources` + `_cn_src_projection`), each year's flow
    spread evenly over it, the last projected year's held past it."""
    data = load_china_compute_sources(_cn_src_mtime())
    flows = {**data["flow"], **_cn_src_projection(data)["flow"]}
    last = max(int(y) for y in flows)
    out = {k: 0.0 for k, _l, _c in _CN_SOURCES}
    for y in range(start.year, end.year + 1):
        y0, y1 = datetime(y, 1, 1), datetime(y + 1, 1, 1)
        frac = max((min(end, y1) - max(start, y0)).days, 0) / (y1 - y0).days
        row = flows.get(str(min(y, last)), {})
        for k in out:
            out[k] += frac * row.get(k, (0.0,))[0]
    return out


def _cc_cn_drivers(cn, today, ends):
    """China's ECI gain by source over each period (`TestCcCnDrivers`): first
    *measured*, `_CC_CALIB_SINCE` to today, each `_cc_cn_channels` rate times
    the years; then today to each date in `ends` under the takeoff (`cn`,
    `_cn_tk_run`), averaged over the scenarios whose total gain is in
    `_CC_DRIVER_MID_Q`, so the sources add to a typical total. Compute's ECI is
    split across the chip channels by each one's share of the chips added
    over the period (`_cc_cn_chips_added`), remote access included.

    Returns [(label, {driver key: ECI}, total)]; ends past the run are
    dropped."""
    ch = cn["cal"]["ch"]
    day = today.replace(hour=0, minute=0, second=0, microsecond=0)

    def split(compute, start, end):
        added = _cc_cn_chips_added(start, end)
        tot = sum(added.values()) or 1.0
        return {k: compute * v / tot for k, v in added.items()}
    t = (day - _CC_CALIB_SINCE).days / 365.25
    hist = {**split(ch["compute"] * t, _CC_CALIB_SINCE, day),
            "own": ch["innovation"] * t, "diffusion": ch["diffusion"] * t,
            "distillation": ch["distillation"] * t}
    out = [(f"{_CC_CALIB_SINCE:%b %Y}–today (measured)", hist, ch["obs"] * t)]
    years, src = cn["years"], cn["sources"]
    for end in ends:
        u = (end - day).days / 365.25
        if not 0 < u <= years[-1] + 1e-9:
            continue
        k = max(int(np.searchsorted(years, u, side="right")) - 1, 0)
        gain = cn["paths"][:, k] - cn["level"]
        lo, hi = np.quantile(gain, _CC_DRIVER_MID_Q)
        sel = (gain >= lo) & (gain <= hi)
        if not sel.any():
            sel = np.abs(gain - np.median(gain)) <= np.min(np.abs(gain - np.median(gain)))

        def m(name):
            return float(np.mean(src[name][sel, k])) if name in src else 0.0
        d = {**split(m("Compute"), day, end), "own": m("Own research"),
             "diffusion": m("US software leaked"), "distillation": m("Distillation"),
             "stolen": m("US software stolen"), "weights": m("Weights stolen"),
             "floor": m("Early trend floor")}
        out.append((f"Today–end-{end.year} (takeoff)", d, float(np.mean(gain[sel]))))
    return out


# The counterfactuals: each chip channel China gets from abroad, stopped
# today (`_cc_cn_chip_counterfactual`).
_CC_CHIP_CUTS = (("smuggled", "No more smuggled chips from today", {"smug_cut": 1.0}),
                 ("remote", "No remote access abroad from today", "remote_cut"))


def _cc_cn_setback_rate(years, log_r):
    """(yrs, OOM/yr per draw) -> OOM/yr per draw x yrs: each draw's training
    level, its constant rate plus `log_r` (natural log, on `years`), held from
    falling, so a drop stalls growth until the trend makes it up
    (`TestCcCnDrivers`)."""
    def rate(yrs, oom):
        lvl = np.asarray(oom, dtype=float)[:, None] * years[None, :] + log_r[None, :] / np.log(10)
        g = np.maximum(np.gradient(np.maximum.accumulate(lvl, axis=1), years, axis=1), 0.0)
        return np.array([np.interp(yrs, years, row) for row in g])
    return rate


def _cc_cn_target_years(anchor_eci, target, algo_lo, algo_mid, algo_hi,
                        a_partial, g_lo, g_hi, pace_lo=0.85, pace_hi=1.15,
                        release_gap_days=None, n=None):
    """Monte-Carlo years-from-anchor for China's ECI frontier to reach `target`.

    Uses the same two-engine model as Chart B above — a constant algorithmic term
    plus a compute term (`a_partial` ECI per ×10 compute × China's OOM/yr capacity
    growth) — so this section can't quietly disagree with the chart it sits under.
    Each trajectory samples:
      • the algorithmic rate, triangular over the US and China iso-compute fits
        (`algo_mid` is the mode — China's own measured rate is the direct estimate,
        the US rate is the no-distillation-edge alternative);
      • China's compute growth over `[g_lo, g_hi]` (the `_CC_CN_COMPUTE_*` range);
      • an overall pace factor over `[pace_lo, pace_hi]`, mode 1.0. The caller sets
        that range by reality-checking the bottom-up rate against China's *observed*
        frontier slope across the `_CC_GAP_WINDOWS` windows — the two engines are
        estimated off model-level fits and can land above the frontier's actual
        pace, and that disagreement is a real uncertainty the iso-compute spread
        alone (the two fits are within a point of each other) would hide.

    The rate is constant within a trajectory, so the smooth crossing time is
    analytic: (target − anchor) / rate. `release_gap_days` then adds the wait for a
    model to actually ship: the frontier is a step function that only moves on
    releases, so clearing the bar needs a release at or after the smooth crossing.
    Treating releases as roughly Poisson makes that wait Exponential with mean
    equal to the typical inter-release gap.

    Returns (years, rates) as length-n arrays; `years` is NaN wherever the sampled
    rate came out non-positive.
    """
    if n is None:
        n = N_SAMPLES
    lo, hi = min(algo_lo, algo_hi), max(algo_lo, algo_hi)
    if hi - lo < 1e-6:                      # single estimate: give it a little width
        pad = max(0.05 * abs(lo), 0.05)
        lo, hi = lo - pad, hi + pad
    mode = min(max(algo_mid, lo), hi)
    glo, ghi = min(g_lo, g_hi), max(g_lo, g_hi)
    if ghi - glo < 1e-6:
        glo, ghi = glo - 0.01, ghi + 0.01
    plo, phi = min(pace_lo, pace_hi), max(pace_lo, pace_hi)
    if phi - plo < 1e-6:
        plo, phi = plo - 0.05, phi + 0.05
    pmode = min(max(1.0, plo), phi)

    algo = np.random.triangular(lo, mode, hi, n)
    g = np.random.triangular(glo, 0.5 * (glo + ghi), ghi, n)
    pace = np.random.triangular(plo, pmode, phi, n)
    rates = pace * (algo + a_partial * g)
    years = np.where(rates > 0, (target - anchor_eci) / np.where(rates > 0, rates, 1.0),
                     np.nan)
    if release_gap_days and release_gap_days > 0:
        years = years + np.random.exponential(release_gap_days / 365.25, n)
    return years, rates


# The four rate terms of _cc_cn_crossing_sim, in the order they are summed.
_CC_CHANNELS = ('compute', 'innovation', 'diffusion', 'distillation')


def _cc_cn_crossing_sim(anchor_eci, target, *, us_anchor, us_rate, a_partial,
                        g_lo, g_hi, algo_lo, algo_mid, algo_hi,
                        inno_lo, inno_hi, pace_lo, pace_hi,
                        release_gap_days=None, n=None, horizon_yrs=12.0,
                        us_pause_level=None, pure_lo=None, pure_hi=None,
                        t_pause=None, diff_absorb_yrs=_CC_DIFF_ABSORB_YRS,
                        diff_keep=0.0, t_dist_stop=None, dist_keep=0.0, comp_dead=None,
                        comp_slow=None,
                        dist_teacher=None, channels=None, comp_shadow=None,
                        level_sd=0.0, level_ramp_yrs=0.5, anchor_spread=0.0,
                        us_path=None, speedup=None, speedup_follow=(0.0, 0.0),
                        speedup_scale=None, comp_cut=None, diff_flow=None,
                        dist_sched=None, theft_soft=None, theft_weights=None):
    """_cc_cn_target_years with a three-channel algorithmic engine.

        rate = pace · (a_partial·g + pure + diff·D(t)
                       + dist · min(1, gap/gap₀))

    Per sample: `nodist` ~ the [inno_lo, inno_hi] band (the rate with no
    *external* teacher, diffusion intact), `pure` ~ [pure_lo, pure_hi]
    (innovation alone), dist = algo − nodist, diff = nodist − pure. The
    distillation channel decays with the capability gap (you can't overtake
    your teacher; gap vs US(t) = us_anchor + us_rate·t, capped at
    `us_pause_level`); the diffusion channel decays only after a pause —
    D(t) ramps 1→0 over `diff_absorb_yrs` from `t_pause` (years, scalar or
    per-sample), the leaked stock being absorbed, down to `diff_keep` of its
    rate (0, the default, stops it). With `pure_lo=None` or
    `t_pause=None`, diffusion never decays and the law reduces to the
    two-channel model. `diff_flow(t)`, if given, multiplies diffusion at
    year `t`, on top of any `t_pause` ramp (the Pacing tab's paced-US leak).
    `t_dist_stop` (years, scalar) cuts the distillation
    channel abruptly at that time — an enforcement action (API-level
    controls), unlike absorption, so no ramp — leaving the other channels
    untouched; None keeps the gap-decay law alone. `dist_keep` is the
    share of the channel left after the cut (0, the default, stops it).
    `dist_sched(t)`, if given, multiplies the channel at year `t` on top of
    the cut (defenses that tighten over time).

    `theft_soft` (t, x, comp_gap, realloc, soft_share) steals the US's
    software from year `t` with share `x` of its compartments compromised:
    China jumps by x of the gap compute (`comp_gap` ECI) does not explain,
    plus `realloc` ECI for research compute moved into training; then on the
    stolen share x it moves at the faster of its own innovation, diffusion
    and distillation and the US's ECI/yr times `soft_share` (scalar or
    per-sample, the US's software share of its growth), so theft never
    slows China. An optional sixth element `sched(t)` scales the share
    compromised, and the reallocation lift, as defenses tighten. `theft_weights`
    (t, ongoing) lifts China to the US trained level at `t`, and every month
    after if `ongoing`. Stolen software lands in the `diffusion` channel,
    with the leak; stolen weights in a `theft` channel. `comp_dead` (start, end)
    in years zeroes the compute term inside that window — a level setback:
    capacity lost at `start` must be regrown (the window's length = lost
    OOM / regrowth pace) before further growth adds capability again.
    `comp_slow` (t_cut, comp_after) replaces the
    compute term from `t_cut` on — the slower pace left once a channel
    closes — so a cut dated years out doesn't retroactively slow the years
    before it.
    `dist_teacher` (scalar or per-sample) caps the level the distillation
    gap sees: the best *queryable* model when the true frontier is withheld,
    so distillation dries up at the teacher's level, below the bar.

    `us_path(grid)` -> (trained, released), each (n, len(grid)): a moving US
    frontier. China then crosses `trained` wherever it is (`target` is
    ignored), and the distillation gap reads `released` instead of
    `us_anchor + us_rate·t`.

    `speedup(e)` -> (n,) is the speed-up s AI gives research at China's
    current ECI `e` (what sped the US up there). China's extra growth is
    (s − 1)·[w·base + (1 − w)·rate] for `speedup_follow` = (w, base): w = 0
    scales China's own rate, w = 1 adds the US's AI-driven ECI/yr at that
    level (`base` the US trend rate), so takeoffs share their size, not only
    their timing. The extra is the `speedup` channel. `comp_cut(t)`, if
    given, is ECI/yr taken off the compute term (and its domestic shadow)
    at year `t`: the chip-supply levers, year by year. `speedup_scale(t)`, if
    given, multiplies that extra at year `t` (the compute China has to run
    its AI researchers on, against the no-lever path).

    Pass a dict as `channels` to have it filled with the four rate terms'
    *cumulative* ECI contributions, each an (n, len(grid)) array summing to
    `traj − anchor_eci` — what the Pacing tab's breakdown reads to say which
    channel closed the gap. Off by default: four more arrays of traj's size.
    `comp_shadow` (comp_cap, dead) adds a fifth, `compute_domestic`: the
    compute term recomputed with each sample's own pace capped at `comp_cap`
    and its own `dead` setback window — i.e. what compute would have
    contributed with domestic clusters alone. Capping the *same* sample
    (rather than redrawing) is what makes the difference a clean
    remote-access attribution: when the run already has no access abroad the
    cap never binds and the two coincide exactly. Held ≤ the actual term per
    step, so `compute − compute_domestic` can't go negative while a setback
    is being regrown.

    `level_sd` adds a per-sample level offset ~ N(0, level_sd), phased in
    linearly over `level_ramp_yrs`: the frontier moves in release-sized steps
    around its trend, which a rate spread alone cannot cover at short
    horizons. It shifts `traj` and the crossings, not the channels or the
    distillation gap. `anchor_spread` (`_cc_frontier_anchor`'s half) moves
    each path's start by U(-spread, spread) from t=0, gap included. With
    `channels`, both are recorded as one `level` entry so the channels still
    sum to `traj - anchor_eci`.

    Returns (years, grid_yrs, traj): crossing years incl. any release wait
    (NaN = not crossed within horizon), the monthly time grid, and the
    (n, len(grid)) capability paths.
    """
    n = n or N_SAMPLES
    algo, g, pace, nodist, pure = _cc_cn_engine_draws(
        n, algo_lo, algo_mid, algo_hi, g_lo, g_hi, pace_lo, pace_hi,
        inno_lo, inno_hi, pure_lo, pure_hi)
    rates = dict(
        pace=pace, comp=a_partial * g, pure=pure, diffu=nodist - pure,
        dist=algo - nodist, gap0=max(us_anchor - anchor_eci, 1e-6),
        tp=None if t_pause is None else np.asarray(t_pause),
        diff_keep=diff_keep, diff_absorb_yrs=diff_absorb_yrs,
        diff_flow=diff_flow, t_dist_stop=t_dist_stop, dist_keep=dist_keep,
        dist_sched=dist_sched, comp_slow=comp_slow, comp_cut=comp_cut,
        comp_dead=comp_dead)
    dt = 1.0 / 12.0
    steps = int(round(horizon_yrs / dt))
    grid = np.arange(steps + 1) * dt
    traj = np.empty((n, steps + 1))
    shadow = channels is not None and comp_shadow is not None
    us_tr = us_rel = None
    if us_path is not None:
        us_tr, us_rel = us_path(grid)
    if channels is not None:
        for _k in (_CC_CHANNELS + (('compute_domestic',) if shadow else ())
                   + (('speedup',) if speedup is not None else ())
                   + (('theft',) if theft_weights is not None else ())):
            channels[_k] = np.zeros((n, steps + 1))
    theft = dict(soft_done=False, wt_done=False)
    years = np.full(n, np.nan)
    us_rate = np.asarray(us_rate)      # scalar or per-sample array
    offset = (np.random.normal(0.0, level_sd, n) if level_sd > 0
              else np.zeros(n))
    start = (np.random.uniform(-anchor_spread, anchor_spread, n)
             if anchor_spread > 0 else np.zeros(n))
    e = float(anchor_eci) + start
    traj[:, 0] = e
    has_level = level_sd > 0 or anchor_spread > 0
    if channels is not None and has_level:
        channels['level'] = np.zeros((n, steps + 1))
        channels['level'][:, 0] = start
    for i in range(1, steps + 1):
        if us_rel is not None:
            us_level = us_rel[:, i - 1]
        else:
            us_level = us_anchor + us_rate * grid[i - 1]
            if us_pause_level is not None:
                us_level = np.minimum(us_level, us_pause_level)
        t_level = (us_level if dist_teacher is None
                   else np.minimum(us_level, dist_teacher))
        gap = np.maximum(t_level - e, 0.0)
        parts, comp_t, cut_t = _cc_cn_rate_parts(grid[i - 1], gap, **rates)
        jump, steal, soft_jump = _cc_cn_theft_step(
            theft, i, grid, dt, e, parts, us_level, us_tr, us_rate,
            us_pause_level, theft_soft, theft_weights)
        rate = parts[0] + parts[1] + parts[2] + parts[3] + steal
        if channels is not None:
            for _k, _p in zip(_CC_CHANNELS, parts):
                channels[_k][:, i] = channels[_k][:, i - 1] + _p * dt
            # Stolen software lands with the leak, one US-software channel;
            # stolen weights keep their own.
            channels['diffusion'][:, i] += steal * dt + soft_jump
            if theft_weights is not None:
                channels['theft'][:, i] = (channels['theft'][:, i - 1]
                                           + jump - soft_jump)
        if speedup is not None:
            fw, fbase = speedup_follow
            extra = (speedup(e) - 1.0) * (fw * fbase + (1.0 - fw) * rate)
            if speedup_scale is not None:
                extra = extra * speedup_scale(grid[i - 1])
            rate = rate + extra
            if channels is not None:
                channels['speedup'][:, i] = channels['speedup'][:, i - 1] + extra * dt
        if shadow:
            cap, dead = comp_shadow
            cap = np.maximum(cap - cut_t, 0.0)
            d_on_c = (1.0 if dead is None else
                      np.where((dead[0] <= grid[i - 1])
                               & (grid[i - 1] < np.asarray(dead[1])),
                               0.0, 1.0))
            dom = np.minimum(pace * np.minimum(comp_t, cap) * d_on_c,
                             parts[0])
            channels['compute_domestic'][:, i] = \
                channels['compute_domestic'][:, i - 1] + dom * dt
        e = e + rate * dt + jump
        traj[:, i] = e + offset * min(grid[i] / level_ramp_yrs, 1.0)
        if channels is not None and has_level:
            channels['level'][:, i] = traj[:, i] - e + start
        _cc_cn_mark_crossings(years, traj, i, grid, dt, target, us_tr)
    if release_gap_days and release_gap_days > 0:
        years = years + np.random.exponential(release_gap_days / 365.25, n)
    return years, grid, traj


def _cc_cn_engine_draws(n, algo_lo, algo_mid, algo_hi, g_lo, g_hi, pace_lo,
                        pace_hi, inno_lo, inno_hi, pure_lo, pure_hi):
    """(algo, g, pace, nodist, pure): the crossing sim's per-sample rate
    draws, triangular, in that draw order."""
    def _tri(lo, mid, hi, pad):
        lo, hi = min(lo, hi), max(lo, hi)
        if hi - lo < 1e-6:
            lo, hi = lo - pad, hi + pad
        return np.random.triangular(lo, min(max(mid, lo), hi), hi, n)

    algo = _tri(algo_lo, algo_mid, algo_hi, 0.05)
    g = _tri(g_lo, 0.5 * (g_lo + g_hi), g_hi, 0.01)
    pace = np.maximum(_tri(pace_lo, 1.0, pace_hi, 0.05), 0.0)
    nodist = np.minimum(
        _tri(inno_lo, 0.5 * (inno_lo + inno_hi), inno_hi, 0.05), algo)
    if pure_lo is None:
        pure = nodist
    else:
        pure = np.minimum(
            _tri(pure_lo, 0.5 * (pure_lo + pure_hi), pure_hi, 0.05), nodist)
    return algo, g, pace, nodist, pure


def _cc_cn_rate_parts(t, gap, *, pace, comp, pure, diffu, dist, gap0, tp,
                      diff_keep, diff_absorb_yrs, diff_flow, t_dist_stop,
                      dist_keep, dist_sched, comp_slow, comp_cut, comp_dead):
    """(parts, comp_t, cut_t) at year `t`: the four channel rates
    (`_CC_CHANNELS` order) given the distillation `gap`, and the compute
    term and chip-lever cut they used."""
    d_avail = (1.0 if tp is None else
               diff_keep + (1.0 - diff_keep) * np.clip(
                   1.0 - (t - tp) / max(diff_absorb_yrs, 1e-9),
                   0.0, 1.0))
    if diff_flow is not None:
        d_avail = d_avail * diff_flow(t)
    d_on = (1.0 if (t_dist_stop is None or t < t_dist_stop)
            else dist_keep)
    if dist_sched is not None:
        d_on = d_on * dist_sched(t)
    comp_t = (comp if comp_slow is None or t < comp_slow[0]
              else comp_slow[1])
    cut_t = comp_cut(t) if comp_cut is not None else 0.0
    comp_t = np.maximum(comp_t - cut_t, 0.0)
    c_on = (1.0 if comp_dead is None else
            np.where((comp_dead[0] <= t)
                     & (t < np.asarray(comp_dead[1])), 0.0, 1.0))
    parts = (pace * comp_t * c_on, pace * pure, pace * diffu * d_avail,
             pace * dist * d_on * np.minimum(1.0, gap / gap0))
    return parts, comp_t, cut_t


def _cc_cn_theft_step(state, i, grid, dt, e, parts, us_level, us_tr, us_rate,
                      us_pause_level, theft_soft, theft_weights):
    """(jump, steal, soft_jump) for step `i` of the crossing sim: the
    one-off level lifts from stolen software or weights and the stolen
    software's extra rate. `state` holds the soft_done / wt_done flags."""
    jump = steal = soft_jump = 0.0
    if theft_soft is not None or theft_weights is not None:
        us_now = us_tr[:, i - 1] if us_tr is not None else us_level
    if theft_soft is not None and grid[i - 1] >= theft_soft[0]:
        ts_k = (theft_soft[5](grid[i - 1]) if len(theft_soft) > 5
                else 1.0)
        ts_x = theft_soft[1] * ts_k
        if not state['soft_done']:
            soft_jump = ts_x * np.maximum(
                us_now - e - theft_soft[2], 0.0) + ts_k * theft_soft[3]
            jump = jump + soft_jump
            state['soft_done'] = True
        if us_tr is not None:
            us_d = (us_tr[:, i] - us_tr[:, i - 1]) / dt
        else:
            us_d = us_rate * (1.0 if us_pause_level is None
                              else (us_level < us_pause_level))
        # Each stolen compartment moves at the faster of copying the US
        # and China's own research, so theft adds x of the excess.
        own = parts[1] + parts[2] + parts[3]
        steal = ts_x * np.maximum(np.asarray(theft_soft[4])
                                  * np.maximum(us_d, 0.0) - own, 0.0)
    if theft_weights is not None and grid[i - 1] >= theft_weights[0] \
            and (theft_weights[1] or not state['wt_done']):
        jump = jump + np.maximum(us_now - (e + jump), 0.0)
        state['wt_done'] = True
    return jump, steal, soft_jump


def _cc_cn_mark_crossings(years, traj, i, grid, dt, target, us_tr):
    """Fill `years` in place for samples first clearing the bar at step `i`:
    the moving US `us_tr` when given, else `target`, interpolated inside the
    step so crossings are not quantized to the monthly grid."""
    if us_tr is not None:
        hit = np.isnan(years) & (traj[:, i] >= us_tr[:, i])
        if np.any(hit):
            d0 = us_tr[hit, i - 1] - traj[hit, i - 1]
            d1 = us_tr[hit, i] - traj[hit, i]
            frac = np.clip(d0 / np.maximum(d0 - d1, 1e-12), 0.0, 1.0)
            years[hit] = grid[i - 1] + frac * dt
        return
    hit = np.isnan(years) & (traj[:, i] >= target)
    if np.any(hit):
        prev = traj[hit, i - 1]
        tgt = target[hit] if np.ndim(target) else target
        frac = np.clip((tgt - prev)
                       / np.maximum(traj[hit, i] - prev, 1e-12),
                       0.0, 1.0)
        years[hit] = grid[i - 1] + frac * dt


def _cc_release_gap_days(fr, since=None):
    """Median gap in days between successive steps of a running-max frontier.

    How often the frontier actually moves — i.e. how long a crossing can sit
    waiting on someone to ship. `since` restricts to recent releases (release
    cadence in 2023 says little about 2026). Returns None if too few steps.
    """
    dates = sorted(d for d, s, n in fr if since is None or d >= since)
    if len(dates) < 3:
        return None
    gaps = [(b - a).days for a, b in zip(dates, dates[1:]) if (b - a).days > 0]
    return float(np.median(gaps)) if gaps else None


# Empirical check on the DC→trained→release premise, lab by lab: each lab's
# single largest data center (capacity stepping up as it builds) against its own
# frontier model (a new ECI high). The pipeline predicts a model ~90 days after a
# capacity step (2mo training + ~1mo release lag).
_CC_PANEL_LABS = ["OpenAI", "Anthropic", "Google", "xAI", "Meta"]
_CC_RELEASE_LAG_DAYS = _DAYS_2MO + _CC_RUN_COMPLETION_LAG.days   # 90d, expected release

# Causal eligibility floor for "could this cluster have *trained* the model?" — the
# training run itself (~2mo), without the extra ~1mo release-prep lag. That lag is
# compressible polish, not a hard gate, so a cluster online at least a training run
# before a release can claim it even if the model shipped a few weeks faster than
# the full 90d pipeline (e.g. Sol, 84d after Fairwater Wisconsin). Anything shorter
# than one training run (e.g. a model out ~2 weeks after a DC) still can't.
_CC_TRAIN_FLOOR_DAYS = _DAYS_2MO   # 60d

# Forward-direction counterpart of the floor. "First release on/after step + 90d"
# misses a model that beat the pipeline by a few days — Sol shipped 84d after
# Fairwater Wisconsin, so the strict rule left Wisconsin with no release at all
# while the backward match happily tied Sol to it. A small grace window lets the
# two directions agree. Deliberately *not* the full 30d that the 60d training
# floor would allow: at 30d several clusters start claiming the same, earlier
# model (Meta's Eagle Mountain, Temple and Prometheus steps would all match Muse
# Spark), which makes the forward match degenerate. 7d changes exactly one
# existing match (Google New Albany → Gemini 2.0 Flash, 6d early) and that one
# moves *into* agreement with the backward match.
_CC_EARLY_GRACE_DAYS = 7

# A release within _CC_ON_TIME_DAYS of its implied date counts as capacity-gated
# (green connector, the headline's "within" count); past _CC_LATE_DAYS it is red.
_CC_ON_TIME_DAYS = 60
_CC_LATE_DAYS = 120

# Curated pins: {(lab, Epoch `Model name`): site} for a release whose training
# site is known, overriding the backward rule's "latest record step online a
# training run earlier". The rule reads the lab's *largest* site, so a model
# trained on a smaller one lands on whatever record step happened last —
# Astra fell on Fairwater Atlanta though Abilene's step already forward-matched
# it. A pin takes the named site's latest record step online
# `_CC_TRAIN_FLOOR_DAYS` before the release and falls back to the rule when it
# has none. `TestCcResponsibleCluster` checks every pin against the live CSVs.
_CC_TRAINED_ON = {
    ("OpenAI", "GPT-6 Astra"): "OpenAI Stargate Abilene",
}


def _cc_model_key(name):
    """Epoch `Model name` for a frontier label: 'GPT-6 Astra (high)' → 'GPT-6 Astra'."""
    return re.sub(r'\s*\([^)]*\)$', '', name).strip()


def _cc_responsible_cluster(release, name, lab, milestones):
    """Backward match: the milestone step that could have trained `release`.

    Default is the latest step online at least `_CC_TRAIN_FLOOR_DAYS` before
    the release. A `_CC_TRAINED_ON` pin restricts that to one site; a pinned
    site with no eligible step falls back to the default. Returns
    `(step, pinned)`, `(None, False)` when nothing predates the release.
    """
    floor = timedelta(days=_CC_TRAIN_FLOOR_DAYS)
    cand = [m for m in milestones if (m[0] + floor) <= release]
    site = _CC_TRAINED_ON.get((lab, _cc_model_key(name)))
    if site:
        own = [m for m in cand if m[2] == site]
        if own:
            return own[-1], True   # milestones are date-sorted
    return (cand[-1] if cand else None), False


# Match a DC site to one of the 5 labs, owner-first for self-built clusters
# (xAI/Meta/Google) then primary-user for labs that rent (OpenAI on
# Microsoft/Oracle, Anthropic on Amazon/Fluidstack). This deliberately differs
# from load_data_centers' generic company_for so Colossus maps to xAI (its owner)
# rather than its listed Anthropic tenant.
# Epoch's owner label for the Colossus sites is SpaceXAI; the releasing lab
# this panel races is xAI. This is the only spelling _DC_COMPANY_ALIASES does
# not already fold (it maps presentation labels, not owner→lab identities).
_CC_LAB_ALIASES = {'SpaceXAI': 'xAI'}


def _cc_lab_for_site(operator, primary_user):
    """The releasing lab a site's buildout belongs to, or None.

    Operator-first for the labs that own their buildings (xAI, Meta, Google),
    then the primary listed tenant — so Colossus 2 stays *xAI's* buildout even
    though Anthropic and Cursor are listed as users. This panel asks whose
    buildout predicts whose releases, so the builder outranks its tenants;
    that is deliberately different from the DC/Pacing tabs' shared-tenancy
    rule, which credits a shared site to every listed tenant.
    """
    op = _CC_LAB_ALIASES.get(operator, operator)
    if op.startswith('Google'):
        return 'Google'
    if op in ('xAI', 'Meta'):
        return op
    u = _CC_LAB_ALIASES.get(primary_user, primary_user)
    if u.startswith('Google'):
        return 'Google'
    if u in _CC_PANEL_LABS:
        return u
    return None


@st.cache_data
def _cc_lab_attribution(mtime=None):
    """site name → one of the 5 labs (or None), via _cc_lab_for_site.

    Derived from load_data_centers()'s own attribution fields (`operator`,
    `users` — both already aliased through _DC_COMPANY_ALIASES) rather than a
    second read of data_centers.csv, so an Epoch spelling change is handled in
    one place: the loader. Sites whose company label is the site-name fallback
    (`attributed` False) never map to a lab — that token names a landlord, and
    whoever trains there is unknown.
    """
    out = {}
    for dc in datasets.dc_all():
        if not dc['attributed']:
            out[dc['name']] = None
            continue
        primary = dc['users'][0] if dc['users'] else ''
        out[dc['name']] = _cc_lab_for_site(dc['operator'], primary)
    return out


def _cc_lab_dc_milestones(lab, attribution, key='perf'):
    """Capacity records of a lab's single largest DC over time: the running-max of
    its sites' chosen capacity metric (`key`), keeping only the dates the record
    steps up. Returns [(date, value, site), …] sorted by date.

    Built on the Data Centers tab's own machinery — _dc_series_for_metric over
    the lab's sites, then _dc_envelope — so "largest site over time" has one
    implementation across the two tabs; only the record-step filter is local.
    """
    sub = [dc for dc in datasets.dc_all() if attribution.get(dc['name']) == lab]
    series = _dc_series_for_metric(sub, key)
    out = []
    best = 0.0
    for d, val, name, _co in _dc_envelope(series):
        if val is not None and val > best * 1.0001:
            best = val
            out.append((d, val, name))
    return out


# Which ECI Organization labels belong to each lab.
_CC_LAB_ORG_MATCH = {
    'OpenAI': lambda o: o == 'OpenAI',
    'Anthropic': lambda o: o == 'Anthropic',
    'Google': lambda o: o.startswith('Google'),
    'xAI': lambda o: o == 'xAI',
    'Meta': lambda o: o in ('Meta AI', 'Meta'),
}


@st.cache_data
def _cc_company_frontier_models(mtime=None):
    """Per-lab frontier models (running-max ECI) from the ECI CSV.

    Returns {lab: [(date, eci, name), …]} keeping only releases that set a new
    ECI high for that lab (no global dedup, no date cutoff).
    """
    base = DATA_DIR
    rows = list(csv.DictReader(open(os.path.join(base, 'epoch_capabilities_index.csv'))))
    out = {}
    for lab, match in _CC_LAB_ORG_MATCH.items():
        ms = []
        for r in rows:
            if not match((r.get('Organization', '') or '').strip()):
                continue
            sc = (r.get('ECI Score', '') or '').strip()
            ds = (r.get('Release date', '') or '').strip()
            nm = (r.get('Display name', '') or r.get('Model name', '')).strip()
            if not sc or not ds:
                continue
            try:
                sc = float(sc)
                d = datetime.strptime(ds, '%Y-%m-%d')
            except (ValueError, TypeError):
                continue
            ms.append((d, sc, nm))
        ms.sort(key=lambda t: t[0])
        fr = []
        best = -float('inf')
        for d, sc, nm in _best_per_date(ms, lambda t: t[1], date=lambda t: t[0]):
            if sc > best:
                best = sc
                fr.append((d, sc, nm))
        out[lab] = fr
    return out


@st.cache_data
def _cc_company_all_releases(mtime=None):
    """Every release per lab, record-setting or not — the fallback pool.

    A cluster step whose window contains no running-max release still gets a
    row from this list, so a real flagship that Epoch's live rescore pushed
    under its predecessor doesn't leave the step blank. GPT-5.6 Sol is the
    motivating case: the 2026-08-18 pull put it at 161.08, below GPT-5.5 Pro's
    161.73, so it dropped out of _cc_company_frontier_models entirely and
    Fairwater Wisconsin matched nothing.

    Keyed on `(Model name, Release date)`, not `Display name`: the ~10
    reasoning-effort rows of one model share a name and a date and must collapse
    to one release (which suffixed variant wins a dedup is arbitrary and flips
    between Epoch pulls), while a redated revision of the same name is a
    separate release and must not (GPT-4o shipped 2024-05-13 and again
    2024-08-06, and Epoch keeps both). Returns {lab: [(date, eci, name), …]}
    sorted by date then descending ECI, so same-day releases are offered
    strongest first (2026-07-09 ships Sol 161.08, Terra 158.78 and Luna 156.22
    together). Labels are the bare model name; every caller prints the date
    beside it, so two same-named revisions stay distinguishable.
    """
    base = DATA_DIR
    rows = list(csv.DictReader(open(os.path.join(base, 'epoch_capabilities_index.csv'))))
    out = {}
    for lab, match in _CC_LAB_ORG_MATCH.items():
        by_name = {}
        for r in rows:
            if not match((r.get('Organization', '') or '').strip()):
                continue
            nm = (r.get('Model name', '') or '').strip()
            ds = (r.get('Release date', '') or '').strip()
            if not nm or not ds:
                continue
            try:
                d = datetime.strptime(ds, '%Y-%m-%d')
            except (ValueError, TypeError):
                continue
            try:
                sc = float((r.get('ECI Score', '') or '').strip())
            except (ValueError, TypeError):
                sc = None
            by_name.setdefault((nm, d), []).append(sc)
        rel = []
        for (nm, d), scores in by_name.items():
            known = [x for x in scores if x is not None]
            rel.append((d, max(known) if known else None, nm))
        out[lab] = sorted(rel, key=lambda t: (t[0], -(t[1] or 0)))
    return out


def _cc_forward_match(step, frontier, all_rel, fm_resp, today):
    """Forward (cluster step → release it enables) match, in three tiers.

    `step` is a `(date, capacity, site)` milestone; `frontier` the lab's
    running-max releases and `all_rel` every release, both `(date, eci, name)`
    sorted by date; `fm_resp` maps a frontier release's `(date, name)` to the
    milestone the *backward* match gave it. Returns `(release, is_fallback)`,
    `(None, False)` when nothing qualifies.

    A step only falls through when the tier above finds nothing:

    1. the first frontier release from `_CC_EARLY_GRACE_DAYS` before the step's
       implied date (step + 90d) onward;
    2. failing that, the earliest frontier release the backward match already
       assigned to this exact step. The backward floor (60d) is looser than the
       forward grace (7d), so a release can be tied to a cluster and still sit
       before its window — Claude Opus 4.8 shipped 24d ahead of New Carlisle's
       implied date. Without this tier the step drops to tier 3 and cites a
       lesser model the backward table doesn't associate with it at all;
    3. failing that, the lab's next release of any kind, so the step renders
       something rather than nothing. Epoch recomputes ECI live, so a real
       flagship can end up scored under its own predecessor and vanish from the
       running max (Sol, 161.08 vs GPT-5.5 Pro's 161.73) — a fact about
       rescoring, not about when the lab shipped, and this panel compares dates
       only. Tier 3 is the only one that reports `is_fallback`; those matches are
       labelled wherever they appear and stay out of the headline median, which
       is a claim about *frontier* releases.

    Tier 3 is skipped for a step that is not yet online: a planned DC has no
    releases to explain.
    """
    pred = step[0] + timedelta(days=_CC_RELEASE_LAG_DAYS)
    floor = pred - timedelta(days=_CC_EARLY_GRACE_DAYS)

    def _first_from(pool):
        return next((t for t in pool if t[0] >= floor), None)

    nm = _first_from(frontier)
    if nm is not None:
        return nm, False
    if step[0] > today:
        return None, False
    own = [t for t in frontier if fm_resp.get((t[0], t[2])) == step]
    if own:
        return min(own, key=lambda t: t[0]), False
    nm = _first_from(all_rel)
    return (nm, True) if nm is not None else (None, False)


# The frontier-model series start in early 2024; before that Epoch's DC tracking
# is too sparse to time releases against.
_CC_PANEL_START = datetime(2024, 1, 1)


_CO_FILE = "company_compute.csv"
_CC_CO_HEAD = "Compute by company (end of 2025)"
_CC_CO_AS_OF = datetime(2025, 12, 31)
_CC_CO_VIEWS = ("Published numbers only", "Best guess by company", "China as one country")

# Hand-set shares of China's in-China stock by the company that uses it, a
# cloud's chips rented to a lab counted under the lab: (name, p10, central,
# p90). CHINA_COMPUTE_JUDGMENTS.md §14. The rest is `_CC_CN_CO_OTHER`.
_CC_CN_CO_SHARES = (
    ("ByteDance", 0.12, 0.20, 0.30),
    ("Alibaba", 0.11, 0.185, 0.26),
    ("Tencent", 0.07, 0.115, 0.17),
    ("State telecoms", 0.08, 0.10, 0.15),
    ("Huawei", 0.03, 0.07, 0.12),
    ("Baidu", 0.03, 0.06, 0.10),
    ("DeepSeek", 0.01, 0.025, 0.04),
    ("Zhipu", 0.005, 0.015, 0.03),
    ("Moonshot", 0.006, 0.012, 0.025),
    ("MiniMax", 0.003, 0.008, 0.02),
)
_CC_CN_CO_OTHER = "Other Chinese companies and government"
_CC_CN_UNNAMED = "China, company unknown"
_CC_CN_ALL = "China, all companies combined"
_CC_CO_COLORS = {"lab": "#33415C", "firm": "#E34948", "rest": "#B8B8B8",
                 "abroad": "#6250D6"}


def _co_mtime():
    return os.path.getmtime(data_path(_CO_FILE))


@st.cache_data
def load_company_compute(mtime=None):
    """`company_compute.csv` as dicts, numbers parsed, a blank range None."""
    path = data_path(_CO_FILE)
    with open(path) as f:
        lines = [ln for ln in f if not ln.lstrip().startswith('#')]
    out = []
    for r in csv.DictReader(lines):
        def num(k):
            v = (r.get(k) or '').strip()
            return float(v) if v else None
        out.append(dict(company=r['company'], country=r['country'],
                        basis=r['basis'], where=r['where'], h100e=num('h100e'),
                        p5=num('p5'), p95=num('p95'), note=r.get('note') or ''))
    return out


def _cc_cn_catalogue_sites(dcs, as_of=_CC_CO_AS_OF):
    """{company: H100e} for Epoch's catalogued sites in mainland China whose
    user or owner Epoch records, each at its last capacity on or before
    `as_of`; a site with no recorded party is left to the unnamed rest."""
    out = {}
    for dc in dcs:
        if dc.get('country') != 'China' or not dc.get('attributed', True):
            continue
        past = [p for p in dc['points'] if p['date'] <= as_of and p.get('h100')]
        if past:
            out[dc['company']] = out.get(dc['company'], 0.0) + past[-1]['h100']
    return out


def _cc_companies(view, dcs=None, data=None, cn=None):
    """Bars for *Compute by company*, at end-2025, largest first.

    Each row: name, kind ('lab' a US lab, 'firm' a Chinese company, 'rest'
    China's unnamed remainder or its whole), home and abroad H100e, the
    total's (lo, hi) or None, and a note. US labs are Epoch's chip users.
    China's total is the compute-sources stock, in China plus rented abroad;
    'Published numbers only' names only published numbers (`company_compute.csv` and
    Epoch's China sites) and leaves the rest unnamed, 'Best guess by company'
    splits the in-China stock by `_CC_CN_CO_SHARES` and remote access by the
    reported rentals abroad, 'China as one country' keeps China whole
    (`TestCcCompanies`).
    """
    data = data if data is not None else load_company_compute(_co_mtime())
    if cn is None:
        stock = load_china_compute_sources(_cn_src_mtime())["stock"][
            str(_CC_CO_AS_OF.year)]
        cn = {k: v[:3] for k, v in stock.items()}
    in_cn = sum(cn[k][0] for k in _CN_SRC_IN_CHINA)
    remote = cn["remote"][0]
    rows = [dict(name=r['company'], kind='lab', home=r['h100e'], abroad=0.0,
                 rng=(r['p5'], r['p95']) if r['p5'] is not None else None,
                 note=r['note'])
            for r in data if r['basis'] == 'users']
    reported = {}
    for r in data:
        if r['basis'] != 'reported':
            continue
        d = reported.setdefault(r['company'], dict(home=0.0, abroad=0.0, notes=[]))
        d[r['where']] += r['h100e']
        d['notes'].append(r['note'])
    if view == _CC_CO_VIEWS[2]:
        rows.append(dict(
            name=_CC_CN_ALL, kind='rest', home=in_cn, abroad=remote,
            rng=(sum(v[1] for v in cn.values()), sum(v[2] for v in cn.values())),
            note="Every Chinese company's compute summed, as if one buyer"))
    elif view == _CC_CO_VIEWS[0]:
        sites = _cc_cn_catalogue_sites(datasets.dc_all() if dcs is None else dcs)
        for name, h in sites.items():
            d = reported.setdefault(name, dict(home=0.0, abroad=0.0, notes=[]))
            d['home'] += h
            d['notes'].append(f"{h / 1e3:,.0f}k at its sites in China in "
                              "Epoch's data-center catalogue")
        named = 0.0
        for name, d in reported.items():
            rows.append(dict(name=name, kind='firm', home=d['home'],
                             abroad=d['abroad'], rng=None,
                             note="; ".join(d['notes'])))
            named += d['home'] + d['abroad']
        rows.append(dict(
            name=_CC_CN_UNNAMED, kind='rest',
            home=max(in_cn + remote - named, 0.0), abroad=0.0, rng=None,
            note="China's total less every named company's: no published "
                 "number says whose it is"))
    else:
        rep_abroad = {k: d['abroad'] for k, d in reported.items() if d['abroad']}
        tot_abroad = sum(rep_abroad.values())
        used_share, used_abroad = 0.0, 0.0
        for name, lo, mid, hi in _CC_CN_CO_SHARES:
            ab = (remote * rep_abroad.get(name, 0.0) / tot_abroad
                  if tot_abroad else 0.0)
            rows.append(dict(name=name, kind='firm', home=mid * in_cn, abroad=ab,
                             rng=(lo * in_cn + ab, hi * in_cn + ab),
                             note=f"{mid:.1%} of China's chips in China "
                                  f"({lo:.0%}–{hi:.0%}, our judgment)"))
            used_share += mid
            used_abroad += ab
        rows.append(dict(
            name=_CC_CN_CO_OTHER, kind='rest', home=(1 - used_share) * in_cn,
            abroad=max(remote - used_abroad, 0.0), rng=None,
            note="Government computing centers, other companies, startups' own "
                 "clusters: the rest of the split"))
    for r in rows:
        r['total'] = r['home'] + r['abroad']
    return sorted(rows, key=lambda r: -r['total'])


def _cc_companies_lead(view, rows):
    """The line over the chart, read off its rows."""
    labs = [r for r in rows if r['kind'] == 'lab']
    firms = [r for r in rows if r['kind'] == 'firm']
    top = labs[0]
    cn_tot = sum(r['total'] for r in rows if r['kind'] != 'lab')
    if view == _CC_CO_VIEWS[0]:
        named = sum(r['total'] for r in firms)
        return (f"China had about **{cn_tot / 1e6:.1f}M** H100e at the end of "
                f"2025, but published figures only say which company has "
                f"**{named / 1e6:.1f}M** of it ({named / cn_tot:.0%}). The "
                f"biggest known holder, {firms[0]['name']} "
                f"({firms[0]['total'] / 1e6:.2f}M), has "
                f"{firms[0]['total'] / top['total']:.0%} as much as "
                f"{top['name']} ({top['total'] / 1e6:.1f}M).")
    if view == _CC_CO_VIEWS[1]:
        f0 = firms[0]
        return (f"Best guess: China's biggest holder, "
                f"**{f0['name']}**, has about **{f0['total'] / 1e6:.1f}M** "
                f"H100e, {f0['abroad'] / f0['total']:.0%} of it rented outside "
                f"China. That is {f0['total'] / top['total']:.0%} as much as "
                f"{top['name']}. China only has more than a single US lab when "
                "you add up every Chinese company.")
    return (f"Added up as one country, China's **{cn_tot / 1e6:.1f}M** H100e "
            f"is {cn_tot / top['total']:.1f}× {top['name']}'s. But no "
            "single Chinese company has anything close to that; the other two "
            "views break it down.")


_CC_SITE_HEAD = "Largest single site each company can use"

# A lab's name here -> its party in Epoch's catalogue (after
# `_DC_COMPANY_ALIASES`).
_CC_SITE_PARTY = {"Google DeepMind": "Google"}


def _cc_largest_sites(dcs, as_of):
    """{party: (H100e, site, country)}: the largest catalogued site each
    party can use at `as_of`, at its last capacity on or before then. A site
    counts for every user Epoch lists, or its operator when none is listed,
    so Colossus 2 counts for Anthropic, Cursor and SpaceXAI alike. A site with
    no recorded party counts for no one (`TestCcLargestSites`)."""
    out = {}
    for dc in dcs:
        if not dc.get('attributed', True):
            continue
        past = [p for p in dc['points'] if p['date'] <= as_of and p.get('h100')]
        if not past:
            continue
        h = past[-1]['h100']
        for party in (dc.get('users') or [dc.get('operator') or dc['company']]):
            if h > out.get(party, (0.0,))[0]:
                out[party] = (h, dc['name'], dc.get('country', ''))
    return out


def _cc_site_companies(today):
    """[(name, is_us)]: the US labs and the Chinese companies of the chart
    above, whatever its view, largest site today first, those with none
    catalogued last."""
    labs = [r['company'] for r in load_company_compute(_co_mtime())
            if r['basis'] == 'users']
    cn = [n for n, *_ in _CC_CN_CO_SHARES if n != "State telecoms"]
    now = _cc_largest_sites(datasets.dc_all(), today)
    size = lambda n: now.get(_CC_SITE_PARTY.get(n, n), (0.0,))[0]
    return sorted([(n, True) for n in labs] + [(n, False) for n in cn],
                  key=lambda c: -size(c[0]))


def _cc_site_gap(today, dcs=None):
    """The caption's comparison: (US, China, Johor). US is the largest site a
    US lab has to itself (one listed user, so a shared site's whole capacity
    is never credited to one lab); China the largest any Chinese company of
    the chart can use; Johor the largest China-accessible site abroad with no
    recorded tenant, the case for a smaller gap. Each (H100e, site, country,
    company), Johor's company None (`TestCcLargestSites`)."""
    dcs = datasets.dc_all() if dcs is None else dcs
    solo = _cc_largest_sites([dc for dc in dcs
                              if len(dc.get('users') or []) <= 1], today)
    now = _cc_largest_sites(dcs, today)
    cos = _cc_site_companies(today)

    def best(table, us_side):
        got = [table[_CC_SITE_PARTY.get(n, n)] + (n,) for n, u in cos
               if u == us_side and _CC_SITE_PARTY.get(n, n) in table]
        return max(got, key=lambda g: g[0]) if got else None
    johor = None
    for dc in dcs:
        if dc['name'] in _DC_CN_ACCESS_ABROAD and not dc.get('users'):
            past = [q for q in dc['points'] if q['date'] <= today and q.get('h100')]
            if past and (johor is None or past[-1]['h100'] > johor[0]):
                johor = (past[-1]['h100'], dc['name'], dc.get('country', ''), None)
    return best(solo, True), best(now, False), johor


_CC_SOURCES_HEAD = "Where China's compute comes from"


def _cc_compute_vs_us(today):
    """Installed AI compute at each year-end of the by-source chart, H100e:
    China's by channel (`load_china_compute_sources` + `_cn_src_projection`,
    remote access included) and the US's (`_pc_us_installed`, the Pacing
    tab's), as [(year, {channel: H100e}, US H100e)] (`TestCcComputeVsUs`)."""
    data = load_china_compute_sources(_cn_src_mtime())
    stock = {**data["stock"], **_cn_src_projection(data)["stock"]}
    years = list(stock)
    t = np.array([(datetime(int(y), 12, 31) - today).days / 365.25 for y in years])
    us = _pc_us_installed(today, t)
    return [(y, {k: stock[y][k][0] for k, _l, _c in _CN_SOURCES}, float(u))
            for y, u in zip(years, us)]


_CC_US_BAR = "#33415C"
_CC_VS_US_HEAD = "China's installed compute beside the US's"

_CC_LEAD = ("**How far behind is China, in compute and in capability, and is the "
            "gap closing?** Compute is held by companies, not countries, and "
            "remote access lets either side's firms rent across the border, so "
            "the tab starts with who holds it. Then it grounds the numbers other "
            "tabs use: China's share of world AI compute and its range, where "
            "its chips come from and how much rests on US policy, when a DUVi "
            "ban would bind, and how its capability lag compares with its "
            "compute deficit.")


def _cc_headline(today, n=None):
    """The China tab's headline numbers today, each from the function the
    other tabs use: China's share of the world (`_wc_central_shares`, the
    Data Centers headline's median) and its in-China stock, both with 80%
    ranges from the world identity at drawn CTS output and drawn domestic and
    smuggled stocks (`_wc_stocks`); China's total with remote access
    (`_pc_cn_installed`); and the US-to-China ratio (`_pc_us_installed` over
    that, range `_pc_lead_band_at`), Pacing's today reading. Seeded, the
    generator's state put back, so no draw around it moves
    (`TestCcHeadline`)."""
    n = n or N_SAMPLES
    z = _wc_stock_z(n)
    world_d, cn_d = _wc_stocks(today, [0.0], z_us=z[0], z_dom=z[1],
                               z_smug=z[2])
    world, china = (float(a[0, 0]) for a in _wc_stocks(today, [0.0]))
    total = float(_pc_cn_installed(today, None, [0.0])[0])
    us = float(_pc_us_installed(today, 0.0))
    def p10(a):     # (p10, p90)
        return float(np.percentile(a, 10)), float(np.percentile(a, 90))
    return dict(
        share=float(_wc_central_shares(today, [0.0])[_WC_CN][0]),
        share_draws=100.0 * cn_d[0] / world_d[0],
        world=world, china=china, china_80=p10(cn_d[0]),
        total=total, total_80=p10(cn_d[0] + (total - china)),
        us=us, ratio=us / total, ratio_80=_pc_lead_band_at(today, 0.0, n=n))


def _pc_cn_installed(today, mix, years):
    """China's total installed AI compute (H100e), `years` from today: the
    compute mix's in-China and remote stocks under `mix`
    (`_cn_src_with_policy`), each log-linear between year-ends and, past the
    mix's last year, on at its own last-year growth; the remote stock counts
    until a remote cut."""
    m = dict(mix or {})
    cut = m.pop("remote_cut", None)
    pol = _cn_src_with_policy(today, **m)["stock"]
    ps = sorted(pol, key=int)
    t = np.array([(datetime(int(p), 12, 31) - today).days / 365.25
                  for p in ps])
    yrs = np.asarray(years, dtype=float)

    def _path(vals):
        lv = np.log(np.maximum(vals, 1.0))
        slope = (lv[-1] - lv[-2]) / (t[-1] - t[-2])
        return np.exp(np.where(yrs > t[-1], lv[-1] + slope * (yrs - t[-1]),
                               np.interp(yrs, t, lv)))

    in_cn = _path([sum(pol[p][k][0] for k in _CN_SRC_IN_CHINA) for p in ps])
    remote = _path([pol[p]["remote"][0] for p in ps])
    if cut is not None:
        remote = np.where(yrs >= (cut - today).days / 365.25, 0.0, remote)
    return in_cn + remote


def _pc_us_installed(today, years, mix=None):
    """The US's total installed AI compute (H100e), `years` from today: its
    central share of the compute outside China (`_wc_central_split`) of the
    world total less China's in-China stock, both from the world identity
    under `mix` (`_wc_stocks`), so chips a lever keeps out of China stay
    outside it. It keeps installing through a pause, which stops frontier
    training, not chip deliveries."""
    yrs = np.asarray(years, dtype=float)
    world, china = _wc_stocks(today, np.atleast_1d(yrs), mix)
    us = (world - china)[:, 0] * _wc_central_split(
        np.atleast_1d(yrs))[_WC_LABELS[0]]
    return us.reshape(yrs.shape)


def _pc_lead_band_at(today, t_years, mix=None, n=None):
    """US over China in total installed compute, its 80% range (p10, p90)
    `t_years` from today under `mix`: `_pc_compute_lead_band`'s draws at any
    date, which the China tab's headline reads at today."""
    n = n or N_SAMPLES
    t = [t_years]
    with _seeded_rng(_APP_SEED):
        z = np.random.normal(0.0, 1.0, (3, n))
        world, china = _wc_stocks(today, t, mix, z_us=z[0], z_dom=z[1],
                                  z_smug=z[2])
        us = (world - china)[0] * _wc_split_paths(t, n)[_WC_LABELS[0]][0]
    # China's remote stock, and its legal sales, at their central values.
    _w0, china0 = _wc_stocks(today, t, mix)
    rest = float(_pc_cn_installed(today, mix, t)[0]) - float(china0[0, 0])
    ratio = us / (china[0] + rest)
    return tuple(float(np.percentile(ratio, q)) for q in (10, 90))
