"""The Revenue tab (`render_revenue`): US labs, Chinese labs and the two countries compared."""

from datetime import datetime, timedelta
import textwrap

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker.config import N_SAMPLES, PROJ_DISCLAIMER
from tracker.fmt import _pc_span
from tracker.stats import _lognormal_from_ci, fit_line
from tracker.captions import _fn_caption, _fn_line, _newest, _tab_intro
from tracker.widgets import (
    _arrival_row, _default_end_year, _end_year_options, _proj_end, _ss_number_input,
)
from tracker.today_forward import _add_today_vline, _tf
from tracker.backtest import _backtest_stats, _backtest_summary, _bt_color_for
from tracker.data.revenue import _ANTHROPIC_REVENUE, _CN_REVENUE, _OPENAI_REVENUE, _parse_revenue


def _rev_value_at(dates, vals, d):
    """A revenue series' value on date `d`: log-linear between the bracketing
    reports, held flat past the last one (never extrapolated), None before the
    first."""
    if d < dates[0]:
        return None
    if d >= dates[-1]:
        return vals[-1]
    i = next(i for i in range(1, len(dates)) if d <= dates[i])
    if d == dates[i - 1]:
        return vals[i - 1]
    f = (d - dates[i - 1]).days / (dates[i] - dates[i - 1]).days
    return float(2.0 ** (np.log2(vals[i - 1]) * (1 - f) + np.log2(vals[i]) * f))


def _rev_combined_series(a_dates, a_vals, b_dates, b_vals):
    """Sum two ARR series onto the union of their report dates.

    The two companies are reported on different days, so each side is
    interpolated to the other's dates by `_rev_value_at`. Starts where both
    have data, so the sum never steps up merely because a series began.
    """
    return _rev_sum_series([(a_dates, a_vals), (b_dates, b_vals)])


def _rev_sum_series(series):
    """Sum any number of `(dates, vals)` ARR series the same way: on the union
    of their report dates, from the first date every one has data."""
    start = max(dates[0] for dates, _ in series)
    out_dates = sorted({d for dates, _ in series for d in dates if d >= start})
    out_vals = [sum(_rev_value_at(dates, vals, d) for dates, vals in series)
                for d in out_dates]
    return out_dates, out_vals


def _rev_first_reach(dates, vals, target):
    """The date a series first reached `target`, log-linear between reports;
    None if it never has, and its first date if it already had."""
    i = next((i for i, v in enumerate(vals) if v >= target), None)
    if i is None or i == 0:
        return None if i is None else dates[0]
    lo, hi = np.log2(vals[i - 1]), np.log2(vals[i])
    f = (np.log2(target) - lo) / (hi - lo)
    return dates[i - 1] + timedelta(days=float(f * (dates[i] - dates[i - 1]).days))


def _rev_fit_and_project(dates, vals, n_recent, proj_end, n_samples=None,
                          dt_lo_override=None, dt_hi_override=None, half_life=None):
    """Fit exponential (OLS in log-space) to last n_recent points and project
    from the last report: each sample's growth starts at a sampled doubling
    time and, with `half_life` = (lo, hi) years (80% CI), halves every sampled
    half-life, so log revenue approaches start + rate * tau (tau = half-life
    / ln 2). None keeps growth constant. Returns (proj_dates,
    percentiles_dict, ols_dt, dt_lo, dt_hi, ols_dates, ols_vals, trajectories)."""
    if n_samples is None:
        n_samples = N_SAMPLES
    log_vals = np.log2(np.array(vals))
    base = dates[0]
    days = np.array([(d - base).days for d in dates], dtype=float)

    # Fit on last n_recent points
    fit_days = days[-n_recent:]
    fit_log = log_vals[-n_recent:]
    params = fit_line(fit_days, fit_log)
    # slope = log2(revenue) per day → doubling time = 1/slope days
    ols_dt = 1.0 / params[1] if params[1] > 0 else 365

    # OLS trend line through all data (fit is on last N, but draw through full range)
    d0, d1 = int(days[0]), int(days[-1])
    ols_d = np.arange(d0, d1 + 1)
    ols_log = params[0] + params[1] * ols_d
    ols_dates_out = [base + timedelta(days=int(d)) for d in ols_d]
    ols_vals_out = 2.0 ** ols_log

    # Projection from last data point
    last_date = dates[-1]
    proj_n_days = max((proj_end - last_date).days + 1, 2)
    proj_days_arr = np.arange(0, proj_n_days, 1)
    proj_dates_out = [last_date + timedelta(days=int(d)) for d in proj_days_arr]

    # Doubling time CI
    dt_lo = dt_lo_override if dt_lo_override is not None else max(10, ols_dt * 0.65)
    dt_hi = dt_hi_override if dt_hi_override is not None else ols_dt * 1.5
    sampled_dt = _lognormal_from_ci(dt_lo, dt_hi, n_samples)

    # Position noise in log-space (±0.3 log2 units ≈ ±23% revenue), around the
    # last report: a fit through decelerating points runs above it.
    pos_sigma = 0.3
    start_log = np.random.normal(log_vals[-1], pos_sigma, n_samples)

    # Doublings so far at each day: t / dt at constant growth, else growth
    # decays as exp(-t / tau) and the doublings saturate at tau / dt.
    t = proj_days_arr[None, :].astype(float)
    if half_life is None:
        doublings = t / sampled_dt[:, None]
    else:
        tau = _lognormal_from_ci(*half_life, n_samples)[:, None] * 365.25 / np.log(2)
        doublings = tau / sampled_dt[:, None] * -np.expm1(-t / tau)
    trajectories = 2.0 ** (start_log[:, None] + doublings)

    pcts = {}
    for p in [5, 10, 25, 50, 75, 90, 95]:
        pcts[p] = np.percentile(trajectories, p, axis=0)

    return proj_dates_out, pcts, ols_dt, dt_lo, dt_hi, ols_dates_out, ols_vals_out, trajectories


def _fmt_revenue(val):
    """Format revenue value in $B to human-readable string."""
    if val >= 1000:
        return f"${val/1000:.1f}T"
    if val >= 1:
        return f"${val:.1f}B"
    return f"${val*1000:.0f}M"


_REV_COMBINED_NAME = "OpenAI + Anthropic"
_REV_COMBINED_COLOR = '#5b6ab0'

_REV_MILESTONES = [
    (50, "$50B"),
    (100, "$100B"),
    (200, "$200B"),
    (500, "$500B"),
    (1000, "$1T"),
]

# Where each US line's sourcing changes class (see the comments in each table).
_REV_OAI_TRACKER_FROM = datetime(2025, 12, 31)
_REV_N_HELP = ("Points the starting growth is fit to. Default: the last year of reports "
               "(and the one before), so the fan starts at today's pace, not the faster "
               "early years'. Anthropic's, and the combined line's, start at its first "
               "report after it passed OpenAI (Apr 2026): its faster growth before was "
               "catch-up, and since then it has grown at about OpenAI's pace.")
_REV_ANT_PRESS_POINT = datetime(2026, 7, 31)

# Growth half-life, 80% CI in years: each projection's growth rate halves
# this often (`_rev_fit_and_project`). From Nov 2026 the two labs' medians sum
# to $0.39T at end-2028 and $0.46T at end-2030: Anthropic near its own 2028
# forecast ($190-200B), OpenAI a third under its own 2030 one ($280B). A
# judgment, with Anthropic's S-1 warning that run-rate growth will slow.
_REV_HALF_LIFE = (0.4, 1.5)


def _rev_year_n(dates, since=None):
    """Points a fit needs to span the last year of reports: every report in
    the 365 days to the last, plus the one before; with `since`, only the
    reports from then on. At least three, a short series fitting all it has."""
    if since is None:
        within = sum(d >= dates[-1] - timedelta(days=365) for d in dates) + 1
    else:
        within = sum(d >= since for d in dates)
    return min(len(dates), max(3, within))


def _rev_caught_up(lead_dates, lead_vals, dates, vals):
    """The first report after a lab's first report above the leader's
    interpolated run rate, or None if it never passed it: growth before that
    was catch-up, so the lab's fit (and the combined line's) starts here."""
    passed = [i for i, (d, v) in enumerate(zip(dates, vals))
              if d > lead_dates[0] and v > _rev_value_at(lead_dates, lead_vals, d)]
    return dates[passed[0] + 1] if passed and passed[0] + 1 < len(dates) else None


def _rev_median_past(median):
    """True when a milestone's median month ("Oct 2026") is before this one."""
    try:
        m = datetime.strptime(median, "%b %Y")
    except ValueError:
        return False
    t = datetime.now()
    return (m.year, m.month) < (t.year, t.month)


def render_revenue():
    _tab_intro("Revenue",
               "**How fast is the leading AI labs' revenue growing?** Annualized "
               "revenue run-rate (ARR) for OpenAI and Anthropic; the fans extend each "
               "lab's growth over the last year, slowing as it goes.",
               through=[("OpenAI", _newest(_parse_revenue(_OPENAI_REVENUE)[0])),
                        ("Anthropic", _newest(_parse_revenue(_ANTHROPIC_REVENUE)[0])),
                        ("Chinese labs", _newest(
                            datetime.strptime(p[0], "%Y-%m-%d")
                            for lab in _CN_REVENUE.values() for p in lab['points']))])

    openai_dates, openai_vals = _parse_revenue(_OPENAI_REVENUE)
    anthropic_dates, anthropic_vals = _parse_revenue(_ANTHROPIC_REVENUE)

    # Build "project as of" options from combined dates
    _all_rev_dates = sorted(set(openai_dates + anthropic_dates))
    _rev_date_labels = []
    for _d in _all_rev_dates:
        _lbl = _d.strftime('%b %Y')
        _parts = []
        _oai_v = next((v for dd, v in zip(openai_dates, openai_vals) if dd == _d), None)
        _ant_v = next((v for dd, v in zip(anthropic_dates, anthropic_vals) if dd == _d), None)
        if _oai_v is not None:
            _parts.append(f"OAI {_fmt_revenue(_oai_v)}")
        if _ant_v is not None:
            _parts.append(f"Ant {_fmt_revenue(_ant_v)}")
        _rev_date_labels.append(f"{_lbl} ({', '.join(_parts)})")

    _rev_as_of_label = st.session_state.get('rev_proj_as_of', _rev_date_labels[-1])
    if _rev_as_of_label not in _rev_date_labels:
        _rev_as_of_label = _rev_date_labels[-1]
    _rev_as_of_idx = _rev_date_labels.index(_rev_as_of_label)
    _rev_as_of_date = _all_rev_dates[_rev_as_of_idx]

    # Filter data to "as of" cutoff for fitting
    oai_dates_fit = [d for d in openai_dates if d <= _rev_as_of_date]
    oai_vals_fit = [v for d, v in zip(openai_dates, openai_vals) if d <= _rev_as_of_date]
    ant_dates_fit = [d for d in anthropic_dates if d <= _rev_as_of_date]
    ant_vals_fit = [v for d, v in zip(anthropic_dates, anthropic_vals) if d <= _rev_as_of_date]
    comb_dates, comb_vals = _rev_combined_series(
        openai_dates, openai_vals, anthropic_dates, anthropic_vals)
    comb_dates_fit = [d for d in comb_dates if d <= _rev_as_of_date]
    comb_vals_fit = [v for d, v in zip(comb_dates, comb_vals) if d <= _rev_as_of_date]
    _rev_backtesting = _rev_as_of_idx < len(_all_rev_dates) - 1
    oai_can_project = len(oai_vals_fit) >= 3
    ant_can_project = len(ant_vals_fit) >= 3
    comb_can_project = len(comb_vals_fit) >= 3

    # Anthropic's fit, and the sum's, start once it has caught up with OpenAI.
    _rev_ant_since = _rev_caught_up(oai_dates_fit, oai_vals_fit, ant_dates_fit, ant_vals_fit)

    # Clamp slider session state values if they exceed filtered data length
    if st.session_state.get('oai_n_recent', 0) > len(oai_vals_fit):
        st.session_state.pop('oai_n_recent', None)
    if st.session_state.get('ant_n_recent', 0) > len(ant_vals_fit):
        st.session_state.pop('ant_n_recent', None)
    if st.session_state.get('comb_n_recent', 0) > len(comb_vals_fit):
        st.session_state.pop('comb_n_recent', None)

    with st.sidebar:
        st.header("Revenue Projection")
        rev_end_year = st.radio(
            "Project through", _end_year_options(), horizontal=True, key="rev_end_year",
            index=_end_year_options().index(_REV_DEFAULTS["rev_end_year"]))
        log_scale = st.checkbox("Log scale", value=True, key="rev_log_scale")
        rev_2025_only = st.checkbox("2025+ only", value=False, key="rev_2025_only")
        show_milestones = st.toggle("Milestones", value=True, key="rev_milestones")
        show_labels = st.toggle("Labels", value=True, key="rev_labels")
        show_combined = st.toggle(
            "Combined line", value=False, key="rev_combined",
            help="Add OpenAI + Anthropic as one series, fitted and projected "
                 "like the other two. The two companies report on different "
                 "days, so each is interpolated to the other's dates (held "
                 "flat past its own last report) before summing. The sum "
                 "mixes bases: Anthropic's figures include cloud-partner "
                 "sales and OpenAI's do not.")

        with st.expander("Projection range"):
            st.selectbox(
                "Project as of",
                _rev_date_labels,
                index=_rev_date_labels.index(_rev_as_of_label),
                key='rev_proj_as_of',
                help="Backtest: project from an earlier date's vantage point.",
            )
            rev_hl_lo = _ss_number_input(
                st, "Growth half-life, 80% CI low (years)", "rev_hl_lo", _REV_HALF_LIFE[0],
                min_value=0.1, max_value=50.0, step=0.1,
                help="Every lab's growth rate halves this often, so each fan levels off "
                     "instead of compounding at today's pace: a fan starting at D "
                     "doublings a year levels off D × half-life ÷ ln 2 doublings up. "
                     "The default is a judgment, set between the companies' own "
                     "forecasts ($280B for OpenAI in 2030, $190-200B for Anthropic in "
                     "2028) and bullish outside ones. 50 is close to no slowdown.")
            rev_hl_hi = _ss_number_input(
                st, "Growth half-life, 80% CI high (years)", "rev_hl_hi", _REV_HALF_LIFE[1],
                min_value=0.1, max_value=50.0, step=0.1)

        with st.expander("OpenAI projection"):
            if oai_can_project:
                oai_n_recent = st.slider("Fit to last N points", 3, len(oai_vals_fit),
                                          value=_rev_year_n(oai_dates_fit), key="oai_n_recent",
                                          help=_REV_N_HELP)
                # Pre-compute OLS DT for defaults
                _oai_log = np.log2(np.array(oai_vals_fit))
                _oai_days = np.array([(d - oai_dates_fit[0]).days for d in oai_dates_fit], dtype=float)
                _oai_p = fit_line(_oai_days[-oai_n_recent:], _oai_log[-oai_n_recent:])
                _oai_ols_dt = 1.0 / _oai_p[1] if _oai_p[1] > 0 else 200
                _oai_dt_lo_def = float(round(max(10, _oai_ols_dt * 0.65)))
                _oai_dt_hi_def = float(round(_oai_ols_dt * 1.5))
                oai_dt_lo = _ss_number_input(st, "DT CI low (days)", "oai_dt_lo",
                                              _oai_dt_lo_def, min_value=5.0, step=5.0)
                oai_dt_hi = _ss_number_input(st, "DT CI high (days)", "oai_dt_hi",
                                              _oai_dt_hi_def, min_value=10.0, step=5.0)
            else:
                st.caption("Need ≥3 data points to project")

        with st.expander("Anthropic projection"):
            if ant_can_project:
                ant_n_recent = st.slider("Fit to last N points", 3, len(ant_vals_fit),
                                          value=_rev_year_n(ant_dates_fit, _rev_ant_since), key="ant_n_recent",
                                          help=_REV_N_HELP)
                _ant_log = np.log2(np.array(ant_vals_fit))
                _ant_days = np.array([(d - ant_dates_fit[0]).days for d in ant_dates_fit], dtype=float)
                _ant_p = fit_line(_ant_days[-ant_n_recent:], _ant_log[-ant_n_recent:])
                _ant_ols_dt = 1.0 / _ant_p[1] if _ant_p[1] > 0 else 100
                _ant_dt_lo_def = float(round(max(10, _ant_ols_dt * 0.65)))
                _ant_dt_hi_def = float(round(_ant_ols_dt * 1.5))
                ant_dt_lo = _ss_number_input(st, "DT CI low (days)", "ant_dt_lo",
                                              _ant_dt_lo_def, min_value=5.0, step=5.0)
                ant_dt_hi = _ss_number_input(st, "DT CI high (days)", "ant_dt_hi",
                                              _ant_dt_hi_def, min_value=10.0, step=5.0)
            else:
                st.caption("Need ≥3 data points to project")

        comb_n_recent = len(comb_vals_fit)
        comb_dt_lo = comb_dt_hi = None
        if show_combined:
            with st.expander("Combined projection"):
                if comb_can_project:
                    comb_n_recent = st.slider("Fit to last N points", 3, len(comb_vals_fit),
                                              value=_rev_year_n(comb_dates_fit,
                                                                _rev_ant_since),
                                              key="comb_n_recent", help=_REV_N_HELP)
                    _comb_log = np.log2(np.array(comb_vals_fit))
                    _comb_days = np.array([(d - comb_dates_fit[0]).days for d in comb_dates_fit],
                                          dtype=float)
                    _comb_p = fit_line(_comb_days[-comb_n_recent:], _comb_log[-comb_n_recent:])
                    _comb_ols_dt = 1.0 / _comb_p[1] if _comb_p[1] > 0 else 200
                    comb_dt_lo = _ss_number_input(st, "DT CI low (days)", "comb_dt_lo",
                                                  float(round(max(10, _comb_ols_dt * 0.65))),
                                                  min_value=5.0, step=5.0)
                    comb_dt_hi = _ss_number_input(st, "DT CI high (days)", "comb_dt_hi",
                                                  float(round(_comb_ols_dt * 1.5)),
                                                  min_value=10.0, step=5.0)
                else:
                    st.caption("Need ≥3 data points to project")

    _rev_cis = ([(oai_dt_lo, oai_dt_hi)] if oai_can_project else []) + \
               ([(ant_dt_lo, ant_dt_hi)] if ant_can_project else []) + [(comb_dt_lo, comb_dt_hi)]
    if rev_hl_lo > rev_hl_hi:
        st.error("Growth half-life low must be ≤ high.")
        st.stop()
    for _ci_lo, _ci_hi in _rev_cis:
        if _ci_lo is not None and _ci_hi is not None and _ci_lo > _ci_hi:
            st.error("DT CI low must be ≤ DT CI high.")
            st.stop()

    proj_end = _proj_end(rev_end_year, max(
        [d[-1] for d in (oai_dates_fit, ant_dates_fit) if len(d)] or [datetime.now()]))

    # Filter display data for 2025+ if toggled (projections still use all data for fitting)
    _rev_cutoff = datetime(2025, 1, 1) if rev_2025_only else datetime(2000, 1, 1)
    _oai_display = [(d, v) for d, v in zip(openai_dates, openai_vals) if d >= _rev_cutoff]
    _ant_display = [(d, v) for d, v in zip(anthropic_dates, anthropic_vals) if d >= _rev_cutoff]
    oai_display_dates = [d for d, _ in _oai_display]
    oai_display_vals = [v for _, v in _oai_display]
    ant_display_dates = [d for d, _ in _ant_display]
    ant_display_vals = [v for _, v in _ant_display]
    _comb_display = [(d, v) for d, v in zip(comb_dates, comb_vals) if d >= _rev_cutoff]
    comb_display_dates = [d for d, _ in _comb_display]
    comb_display_vals = [v for _, v in _comb_display]
    x_start = min(oai_display_dates[0], ant_display_dates[0]) - timedelta(days=30)

    oai_proj_dates = oai_pcts = oai_dt = oai_ols_dates = oai_ols_vals = oai_traj = None
    ant_proj_dates = ant_pcts = ant_dt = ant_ols_dates = ant_ols_vals = ant_traj = None
    comb_proj_dates = comb_pcts = comb_dt = comb_ols_dates = comb_ols_vals = comb_traj = None

    if oai_can_project:
        oai_proj_dates, oai_pcts, oai_dt, oai_dt_lo_eff, oai_dt_hi_eff, oai_ols_dates, oai_ols_vals, oai_traj = \
            _rev_fit_and_project(oai_dates_fit, oai_vals_fit, oai_n_recent, proj_end,
                                  dt_lo_override=oai_dt_lo, dt_hi_override=oai_dt_hi,
                                  half_life=(rev_hl_lo, rev_hl_hi))

    if ant_can_project:
        ant_proj_dates, ant_pcts, ant_dt, ant_dt_lo_eff, ant_dt_hi_eff, ant_ols_dates, ant_ols_vals, ant_traj = \
            _rev_fit_and_project(ant_dates_fit, ant_vals_fit, ant_n_recent, proj_end,
                                  dt_lo_override=ant_dt_lo, dt_hi_override=ant_dt_hi,
                                  half_life=(rev_hl_lo, rev_hl_hi))

    if show_combined and comb_can_project:
        comb_proj_dates, comb_pcts, comb_dt, comb_dt_lo_eff, comb_dt_hi_eff, \
            comb_ols_dates, comb_ols_vals, comb_traj = \
            _rev_fit_and_project(comb_dates_fit, comb_vals_fit, comb_n_recent, proj_end,
                                  dt_lo_override=comb_dt_lo, dt_hi_override=comb_dt_hi,
                                  half_life=(rev_hl_lo, rev_hl_hi))

    # Backtest stats
    oai_bt_results = []
    ant_bt_results = []
    comb_bt_results = []
    if _rev_backtesting:
        if oai_can_project:
            oai_future = [{'date': d, 'value': v}
                          for d, v in zip(openai_dates, openai_vals) if d > _rev_as_of_date]
            oai_bt_results = _backtest_stats(
                oai_future, oai_traj, oai_dates_fit[-1], proj_end,
                lambda m: m['value'], lambda m: f"OAI {m['date'].strftime('%b %Y')}",
            )
        if ant_can_project:
            ant_future = [{'date': d, 'value': v}
                          for d, v in zip(anthropic_dates, anthropic_vals) if d > _rev_as_of_date]
            ant_bt_results = _backtest_stats(
                ant_future, ant_traj, ant_dates_fit[-1], proj_end,
                lambda m: m['value'], lambda m: f"Ant {m['date'].strftime('%b %Y')}",
            )
        if show_combined and comb_traj is not None:
            comb_future = [{'date': d, 'value': v}
                           for d, v in zip(comb_dates, comb_vals) if d > _rev_as_of_date]
            comb_bt_results = _backtest_stats(
                comb_future, comb_traj, comb_dates_fit[-1], proj_end,
                lambda m: m['value'], lambda m: f"Sum {m['date'].strftime('%b %Y')}",
            )

    fig = go.Figure()

    # --- Fan bands ---
    _bt_results_map = {"OpenAI": oai_bt_results, "Anthropic": ant_bt_results,
                       _REV_COMBINED_NAME: comb_bt_results}
    _can_project_map = {"OpenAI": oai_can_project, "Anthropic": ant_can_project,
                        _REV_COMBINED_NAME: comb_can_project}

    _rev_series = [
        ("OpenAI", oai_proj_dates, oai_pcts, '#10a37f', oai_display_dates, oai_display_vals,
         oai_ols_dates, oai_ols_vals, oai_dt),
        ("Anthropic", ant_proj_dates, ant_pcts, '#d4a574', ant_display_dates, ant_display_vals,
         ant_ols_dates, ant_ols_vals, ant_dt),
    ]
    if show_combined:
        _rev_series.append(
            (_REV_COMBINED_NAME, comb_proj_dates, comb_pcts, _REV_COMBINED_COLOR,
             comb_display_dates, comb_display_vals, comb_ols_dates, comb_ols_vals, comb_dt))

    _rev_companies = []
    for _name, _proj_dates, _pcts, _color, _disp_dates, _disp_vals, \
            _ols_dates_raw, _ols_vals_raw, _dt in _rev_series:
        if not _can_project_map[_name]:
            # No projection — just show data points
            _rev_companies.append((_name, None, None, _color, _disp_dates, _disp_vals,
                                   None, None, None))
            continue
        _ols_disp = [(d, v) for d, v in zip(_ols_dates_raw, _ols_vals_raw) if d >= _rev_cutoff]
        _rev_companies.append((_name, _proj_dates, _pcts, _color, _disp_dates, _disp_vals,
                               [d for d, _ in _ols_disp], [v for _, v in _ols_disp], _dt))

    for name, p_dates, pcts, base_color, data_dates, data_vals, \
            ols_dates, ols_vals, dt in _rev_companies:
        # Parse base color to rgba
        r, g, b = int(base_color[1:3], 16), int(base_color[3:5], 16), int(base_color[5:7], 16)

        if pcts is not None:
            bands = [
                (pcts[5], pcts[95], f'rgba({r},{g},{b},0.08)', f'{name} 90% CI'),
                (pcts[10], pcts[90], f'rgba({r},{g},{b},0.15)', f'{name} 80% CI'),
                (pcts[25], pcts[75], f'rgba({r},{g},{b},0.25)', f'{name} 50% CI'),
            ]
            for lo, hi, color, label in bands:
                x_poly = p_dates + p_dates[::-1]
                y_poly = list(hi) + list(lo[::-1])
                fig.add_trace(go.Scatter(
                    x=x_poly, y=y_poly,
                    fill='toself', fillcolor=color,
                    line=dict(width=0),
                    name=label, hoverinfo='skip', showlegend=False,
                ))

            # Median projection line
            fig.add_trace(go.Scatter(
                x=p_dates, y=list(pcts[50]),
                mode='lines',
                line=dict(color=base_color, width=2, dash='dash'),
                name=f'{name} median projection',
                hovertemplate='%{{x|%b %Y}}<br>{name}: %{{y:.1f}}B<extra></extra>'.format(name=name),
            ))

            # OLS trend line
            fig.add_trace(go.Scatter(
                x=ols_dates, y=list(ols_vals),
                mode='lines',
                line=dict(color=base_color, width=2),
                name=f'{name} trend (DT={dt:.0f}d)',
                hoverinfo='skip', showlegend=True,
            ))

        # Data points — split into used vs future when backtesting
        bt_results = _bt_results_map[name]
        if _rev_backtesting:
            used_dates = [d for d in data_dates if d <= _rev_as_of_date]
            used_vals = [v for d, v in zip(data_dates, data_vals) if d <= _rev_as_of_date]
            future_dates = [d for d in data_dates if d > _rev_as_of_date]
            future_vals = [v for d, v in zip(data_dates, data_vals) if d > _rev_as_of_date]

            # Used points — normal style
            if used_dates:
                hover_texts = [f"{name}<br>{d.strftime('%b %Y')}<br>{_fmt_revenue(v)}"
                               for d, v in zip(used_dates, used_vals)]
                fig.add_trace(go.Scatter(
                    x=used_dates, y=used_vals,
                    mode='markers' + ('+text' if show_labels else ''),
                    marker=dict(color=base_color, size=9, line=dict(color='white', width=1)),
                    text=[_fmt_revenue(v) for v in used_vals] if show_labels else None,
                    textposition='top right',
                    textfont=dict(size=8, color=base_color),
                    hovertext=hover_texts, hoverinfo='text',
                    name=name, showlegend=True,
                ))

            # Future points — backtest colored diamonds
            bt_lookup = {r['date']: r for r in bt_results}
            for d, v in zip(future_dates, future_vals):
                bt_r = bt_lookup.get(d)
                pt_color = _bt_color_for(bt_r) if bt_r else '#aaaaaa'
                pct_label = f"P{bt_r['percentile']:.0f}" if bt_r else ""
                hover = f"{name}<br>{d.strftime('%b %Y')}<br>{_fmt_revenue(v)}"
                if bt_r:
                    hover += f"<br>{pct_label}"
                fig.add_trace(go.Scatter(
                    x=[d], y=[v],
                    mode='markers+text',
                    marker=dict(color=pt_color, size=11, symbol='diamond',
                                line=dict(color='white', width=1)),
                    text=pct_label,
                    textposition='top right',
                    textfont=dict(size=8, color=pt_color),
                    hovertext=hover, hoverinfo='text',
                    showlegend=False,
                ))
        else:
            hover_texts = [f"{name}<br>{d.strftime('%b %Y')}<br>{_fmt_revenue(v)}"
                           for d, v in zip(data_dates, data_vals)]
            fig.add_trace(go.Scatter(
                x=data_dates, y=data_vals,
                mode='markers' + ('+text' if show_labels else ''),
                marker=dict(color=base_color, size=9, line=dict(color='white', width=1)),
                text=[_fmt_revenue(v) for v in data_vals] if show_labels else None,
                textposition='top right',
                textfont=dict(size=8, color=base_color),
                hovertext=hover_texts, hoverinfo='text',
                name=name, showlegend=True,
            ))

    # --- Milestone hlines ---
    if show_milestones:
        x_lo = x_start
        x_hi = proj_end
        _ms_colors = ['#888888', '#666666', '#c0392b', '#8e44ad', '#2c3e50']
        for (val, label), color in zip(_REV_MILESTONES, _ms_colors):
            fig.add_trace(go.Scatter(
                x=[x_lo, x_hi], y=[val, val],
                mode='lines', line=dict(color=color, width=1.2, dash='dot'),
                hoverinfo='skip', showlegend=False,
            ))
            fig.add_annotation(
                x=1.0, xref='paper', y=val, text=f"  {label}",
                showarrow=False, xanchor='left', yanchor='middle',
                font=dict(size=10, color=color))

    # --- Backtest traces ---
    if _rev_backtesting:
        fig.add_vline(x=_rev_as_of_date, line=dict(color='#e67e22', width=2, dash='dash'), opacity=0.8)
        fig.add_annotation(
            x=_rev_as_of_date, y=1.0, yref='paper',
            text='  Projection start', showarrow=False, textangle=-90,
            font=dict(size=10, color='#e67e22'), xanchor='right', yanchor='top',
        )
        for bt_results, bt_color in [(oai_bt_results, '#10a37f'), (ant_bt_results, '#d4a574'),
                                     (comb_bt_results, _REV_COMBINED_COLOR)]:
            if len(bt_results) >= 2:
                fig.add_trace(go.Scatter(
                    x=[r['date'] for r in bt_results],
                    y=[r['value'] for r in bt_results],
                    mode='lines',
                    line=dict(color=bt_color, width=2, dash='dash'),
                    hoverinfo='skip', showlegend=False,
                ))

    _add_today_vline(fig)

    # --- Layout ---
    yaxis_type = "log" if log_scale else "linear"
    all_display_vals = oai_display_vals + ant_display_vals
    if show_combined:
        all_display_vals = all_display_vals + comb_display_vals
    y_min_data = min(all_display_vals)
    # Use 90th pctile (not 95th) to set range — 95th can be absurdly large
    _y_max_parts = []
    if oai_pcts is not None:
        _y_max_parts.append(oai_pcts[90][-1])
    if ant_pcts is not None:
        _y_max_parts.append(ant_pcts[90][-1])
    if comb_pcts is not None:
        _y_max_parts.append(comb_pcts[90][-1])
    y_max_proj = max(_y_max_parts) if _y_max_parts else max(all_display_vals)
    y_max = max(max(all_display_vals), y_max_proj) * 1.5

    fig.update_layout(
        yaxis_title="ARR ($ Billions)",
        yaxis_type=yaxis_type,
        xaxis_title="",
        xaxis_range=[x_start, proj_end + timedelta(days=30)],
        height=600,
        # No title, so Plotly's default 100px top margin would sit blank.
        margin=dict(l=50, r=30, t=30, b=40),
        template="plotly_white",
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)'),
        hovermode='x unified',
    )
    if log_scale:
        tickvals = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000]
        ticktext = ["$10M", "$30M", "$100M", "$300M", "$1B", "$3B", "$10B", "$30B",
                     "$100B", "$300B", "$1T", "$3T"]
        fig.update_yaxes(
            tickvals=tickvals, ticktext=ticktext,
            range=[np.log10(y_min_data * 0.5), np.log10(y_max)],
        )
    else:
        fig.update_yaxes(range=[0, y_max])

    st.plotly_chart(_tf(fig), width="stretch")
    st.warning("Warning: how fast growth slows is a judgment (the growth half-life under "
               "*Projection range*); the reports so far show no slowdown.")

    # --- Backtest summary ---
    if _rev_backtesting:
        all_bt = oai_bt_results + ant_bt_results
        if all_bt:
            _backtest_summary(all_bt)

    # --- Milestone arrival estimates ---
    # A milestone the series had reached by *Project as of* is dropped; one
    # reached later is still a prediction, so a backtest keeps it.
    def _rev_reached(vals_fit):
        return max(vals_fit) if vals_fit else 0.0
    if show_milestones:
        with st.expander("Milestone details"):
            _ms_rows = [("OpenAI", oai_proj_dates, oai_traj, _rev_reached(oai_vals_fit)),
                        ("Anthropic", ant_proj_dates, ant_traj, _rev_reached(ant_vals_fit))]
            if show_combined:
                _ms_rows.append((_REV_COMBINED_NAME, comb_proj_dates, comb_traj,
                                 _rev_reached(comb_vals_fit)))
            for name, p_dates, traj, reached in _ms_rows:
                if p_dates is None or traj is None:
                    continue
                arrival_rows = []
                for val, label in _REV_MILESTONES:
                    if val <= reached:
                        continue
                    row = _arrival_row(traj, val, p_dates[0], label, cis=(50, 80))
                    # Live, `reached` is the latest report: a median already
                    # past is the trend's reading, not a reported crossing.
                    if not _rev_backtesting and _rev_median_past(row["Median"]):
                        row["Median"] += " (implied by trend, not yet reported)"
                    arrival_rows.append(row)
                if arrival_rows:
                    st.markdown(f"**{name}**")
                    st.table(arrival_rows)

    # --- Doubling times ---
    with st.expander("Historical doubling times"):
        col1, col2 = st.columns(2)
        for col, name, dates, vals in [
            (col1, "OpenAI", openai_dates, openai_vals),
            (col2, "Anthropic", anthropic_dates, anthropic_vals),
        ]:
            with col:
                st.markdown(f"**{name}**")
                rows = []
                for i in range(1, len(vals)):
                    if vals[i] > 0 and vals[i - 1] > 0 and vals[i] > vals[i - 1]:
                        days = (dates[i] - dates[i - 1]).days
                        growth = vals[i] / vals[i - 1]
                        if growth > 1 and days > 0:
                            doubling_days = days * np.log(2) / np.log(growth)
                            rows.append({
                                "Period": f"{dates[i-1]:%b %d, %Y} → {dates[i]:%b %d, %Y}",
                                "Growth": f"{growth - 1:+.0%}",
                                "Doubling Time": f"{doubling_days:.0f} days",
                            })
                if rows:
                    st.table(rows)

    _fn_caption(
        "Figures are approximate ARR compiled from public reports and media "
        "sources, each on its company's own basis. These are projections, not "
        "forecasts.",
        ("its company's own basis",
         "Anthropic counts sales through cloud partners (AWS, Google Cloud) "
         "in its run rate; OpenAI does not (FT, 2026-10-08). The two lines' "
         "levels are therefore not like-for-like, and no source states either "
         "on the other's basis. Each line's growth rate is unaffected."),
        ("public reports and media sources",
         f"OpenAI's line from {_REV_OAI_TRACKER_FROM:%b %Y} is TickerTrends' "
         "alt-data tracker estimate, not a company figure, and can differ from "
         "press-reported figures. Anthropic's points are company-disclosed, "
         f"except {_REV_ANT_PRESS_POINT:%b %Y}'s, a press report of an investor "
         "update. "
         "Anthropic's Dec 2025 figure is averaged from a reported $8\u201310B "
         "range. May 2026 figures from The Information "
         "(theinformation.com/articles/"
         "anthropic-openais-share-ai-startup-revenues-rises-89 and "
         "/openai-held-1-billion-revenue-lead-anthropic-first-quarter)."),
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))

    _us_series = [("OpenAI", openai_dates, openai_vals),
                  ("Anthropic", anthropic_dates, anthropic_vals)]
    _render_rev_china(_us_series, show_labels)
    _render_rev_us_china(_us_series)


_CN_REV_BASIS_LABEL = {"company": "Company-stated", "press": "Press-reported"}


def _cn_rev_rows():
    """One summary row per Chinese lab: its latest point, what the number
    counts, and the doubling time between its first and latest point."""
    rows = []
    for lab, spec in _CN_REVENUE.items():
        dates, vals = _parse_revenue([(d, v) for d, v, _, _ in spec["points"]])
        days = (dates[-1] - dates[0]).days
        growth = vals[-1] / vals[0]
        dt = (f"{days * np.log(2) / np.log(growth):.0f} days"
              if len(vals) > 1 and growth > 1 and days > 0 else "\u2014")
        rows.append({
            "Lab": lab,
            "Latest ARR": _fmt_revenue(vals[-1]),
            "As of": dates[-1].strftime("%b %Y"),
            "Basis": _CN_REV_BASIS_LABEL[spec["points"][-1][2]],
            "Doubling time": dt,
            "Comparable to OpenAI's ARR?": spec["comparable"],
            "What it counts": spec["scope"],
        })
    return rows


def _render_rev_china(ref_series, show_labels):
    """Chinese labs' ARR on its own log chart, OpenAI and Anthropic greyed in
    for scale. Data only: two to four points a lab, all from 2026, is too
    short a history to fit a projection to."""
    st.subheader("Chinese AI labs")
    _fn_line(
        "Run-rate revenue from selling models and AI products, on the same basis "
        "as the chart above. Filled markers are company-stated; hollow ones are "
        "press reports.",
        ("same basis", "Annualized run rate in US$. Audited half-year and "
                       "full-year revenue exists for MiniMax and Zhipu but is not "
                       "annualized into these lines: at these growth rates a "
                       "period total reads well below the run rate at its end."),
        ("press reports", "Moonshot and DeepSeek are private and have disclosed "
                          "nothing, so every point for them comes from press "
                          "citing people familiar or investors."))

    fig = go.Figure()
    x_start = datetime(2025, 11, 15)
    for name, dates, vals in ref_series:
        keep = [(d, v) for d, v in zip(dates, vals) if d >= x_start]
        fig.add_trace(go.Scatter(
            x=[d for d, _ in keep], y=[v for _, v in keep],
            mode='lines+markers', line=dict(color='#c8c8c8', width=1.5),
            marker=dict(color='#c8c8c8', size=5),
            name=f"{name} (for scale)",
            hovertemplate=f"{name}<br>%{{x|%b %d, %Y}}<br>$%{{y:.1f}}B<extra></extra>"))
    all_vals = []
    for lab, spec in _CN_REVENUE.items():
        pts = spec["points"]
        dates = [datetime.strptime(d, "%Y-%m-%d") for d, _, _, _ in pts]
        vals = [v for _, v, _, _ in pts]
        all_vals += vals
        color = spec["color"]
        # The key is the line alone: a marker there would copy the first
        # point's fill and read as that lab's whole basis.
        fig.add_trace(go.Scatter(
            x=dates, y=vals, mode='lines', line=dict(color=color, width=2),
            name=lab, legendgroup=lab, hoverinfo='skip'))
        fig.add_trace(go.Scatter(
            x=dates, y=vals,
            mode='markers' + ('+text' if show_labels else ''),
            marker=dict(color=[color if b == "company" else 'white'
                               for _, _, b, _ in pts],
                        line=dict(color=color, width=2), size=9),
            text=[_fmt_revenue(v) for v in vals] if show_labels else None,
            textposition='top left', textfont=dict(size=8, color=color),
            hovertext=[f"<b>{lab}</b> \u00b7 {d.strftime('%b %d, %Y')}<br>"
                       f"{_fmt_revenue(v)} ({_CN_REV_BASIS_LABEL[b].lower()})<br>"
                       + "<br>".join(textwrap.wrap(note, 60))
                       for d, (_, v, b, note) in zip(dates, pts)],
            hoverinfo='text', name=lab, legendgroup=lab, showlegend=False))
    today = _add_today_vline(fig)
    tickvals = [0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    fig.update_layout(
        yaxis_title="ARR ($ Billions)", yaxis_type="log",
        xaxis_range=[x_start, today + timedelta(days=20)],
        height=500, template="plotly_white",
        legend=dict(orientation='h', x=0, y=1.02, yanchor='bottom'),
        hovermode='closest')
    fig.update_yaxes(
        tickvals=tickvals,
        ticktext=[_fmt_revenue(v).replace(".0B", "B") for v in tickvals],
        range=[np.log10(min(all_vals) * 0.6),
               np.log10(max(v for _, _, vs in ref_series for v in vs) * 1.5)])
    st.plotly_chart(fig, width="stretch")

    st.dataframe(_cn_rev_rows(), hide_index=True, width="stretch")
    _fn_caption(
        "Alibaba's line is its model-and-application-services ARR, not its much "
        "larger AI-related product revenue. DeepSeek and Moonshot have only "
        "press-reported numbers.",
        ("AI-related product revenue",
         "RMB 12.4B (US$1.8B) in the quarter to June 2026, 35% of Alibaba Cloud's "
         "external revenue. It includes GPU compute rental, so it is a cloud "
         "number, not a model-sales one."),
        ("press-reported numbers",
         "DeepSeek's only statement of its own, a March 2025 \u201ctheoretical\u201d "
         "$562k a day, is excluded because the post says it is not actual revenue."))


def _cn_rev_series():
    """Each Chinese lab's `(lab, dates, vals)`, basis and notes dropped."""
    return [(lab, *_parse_revenue([(d, v) for d, v, _, _ in spec["points"]]))
            for lab, spec in _CN_REVENUE.items()]


def _rev_us_china(us_series, cn_series):
    """US labs' summed ARR against Chinese labs' summed ARR.

    Each side is summed by `_rev_sum_series`, so China's total starts on the
    first date every listed lab reports. Both are read on China's latest
    report date, and `us_reached` is when the US total first stood at China's
    total then."""
    us_d, us_v = _rev_sum_series([(d, v) for _, d, v in us_series])
    cn_d, cn_v = _rev_sum_series([(d, v) for _, d, v in cn_series])
    as_of, start = cn_d[-1], cn_d[0]
    def us_at(d):
        return sum(_rev_value_at(d_, v_, d) for _, d_, v_ in us_series)
    us_now, cn_now, us_start = us_at(as_of), cn_v[-1], us_at(start)
    return {
        "us": (us_d, us_v), "cn": (cn_d, cn_v),
        "as_of": as_of, "start": start,
        "us_now": us_now, "cn_now": cn_now,
        "ratio_now": us_now / cn_now, "ratio_start": us_start / cn_v[0],
        "us_reached": _rev_first_reach(us_d, us_v, cn_now),
    }


def _rev_value_nowcast(dates, vals, d):
    """`_rev_value_at`, but past the last report continued at the last
    interval's growth rate instead of held flat."""
    if len(dates) < 2 or d <= dates[-1]:
        return _rev_value_at(dates, vals, d)
    g = np.log(vals[-1] / vals[-2]) / (dates[-1] - dates[-2]).days
    return float(vals[-1] * np.exp(g * (d - dates[-1]).days))


def _rev_ratio_path(us_series, cn_series, start, end, top_n=None, nowcast=False):
    """US ÷ China summed ARR, daily from `start` to `end`. `top_n` sums only
    each side's largest labs on each day; `nowcast` reads past a lab's last
    report with `_rev_value_nowcast` instead of holding it flat."""
    read = _rev_value_nowcast if nowcast else _rev_value_at

    def total(series, d):
        vals = sorted((read(ds, vs, d) for _, ds, vs in series), reverse=True)
        return sum(vals[:top_n])

    grid = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return grid, [total(us_series, d) / total(cn_series, d) for d in grid]


def _render_rev_us_china(us_series):
    """The two US labs' summed ARR against the Chinese labs' sum. Data only,
    like the chart above it."""
    cn_series = _cn_rev_series()
    cmp = _rev_us_china(us_series, cn_series)
    us_names = " + ".join(n for n, _, _ in us_series)
    as_of, start = cmp["as_of"], cmp["start"]
    lag_mo = (as_of - cmp["us_reached"]).days / 30.44

    st.subheader("US vs China")
    _fn_line(
        f"{us_names} against all {len(cn_series)} Chinese labs above, each side "
        "summed. China's total starts when the last of its labs first reports.",
        (f"{us_names}", "Only the two US labs this tab tracks. Other US model "
                        "sellers (Google, xAI and others) are not in it, so the "
                        "US side is a floor."),
        ("each side summed", "Each lab is interpolated log-linearly between its "
                             "reports and held flat past its last one, never "
                             "extrapolated, so a lab that has not reported lately "
                             "pulls its side's total down."))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("US labs' ARR", _fmt_revenue(cmp["us_now"]),
              help=f"{us_names}, summed, on {as_of:%b %d, %Y}.")
    c2.metric("Chinese labs' ARR", _fmt_revenue(cmp["cn_now"]),
              help=f"{', '.join(n for n, _, _ in cn_series)}, summed, "
                   f"on {as_of:%b %d, %Y}, China's latest report.")
    c3.metric("US ÷ China", f"{cmp['ratio_now']:.0f}×",
              delta=f"from {cmp['ratio_start']:.0f}× on {start:%b %d}",
              delta_color="off",
              help="Each lab held flat since its last report. The chart below "
                   "also projects every lab to today, and matches lab counts.")
    c4.metric("China's lag", _pc_span(lag_mo, 0),
              help=f"The US labs' total first stood at "
                   f"{_fmt_revenue(cmp['cn_now'])} around "
                   f"{cmp['us_reached']:%b %Y}. A lag in revenue, not in "
                   "capability.")

    fig = go.Figure()
    x_start = datetime(2024, 7, 1)
    us_d, us_v = cmp["us"]
    cn_d, cn_v = cmp["cn"]
    for name, dates, vals, color in [(us_names, us_d, us_v, '#1f4e9c'),
                                     ("Chinese labs", cn_d, cn_v, '#d62828')]:
        keep = [(d, v) for d, v in zip(dates, vals) if d >= x_start]
        fig.add_trace(go.Scatter(
            x=[d for d, _ in keep], y=[v for _, v in keep],
            mode='lines+markers', line=dict(color=color, width=2.5),
            marker=dict(color=color, size=6), name=name,
            hovertemplate=f"{name}<br>%{{x|%b %d, %Y}}<br>$%{{y:.1f}}B<extra></extra>"))
    fig.add_hline(y=cmp["cn_now"], line=dict(color='#d62828', width=1, dash='dot'))
    fig.add_trace(go.Scatter(
        x=[cmp["us_reached"], as_of], y=[cmp["cn_now"]] * 2,
        mode='markers', marker=dict(color='#d62828', size=9, symbol='diamond'),
        name="China's total today, and when the US was there",
        hovertext=[f"US labs reached {_fmt_revenue(cmp['cn_now'])} "
                   f"~{cmp['us_reached']:%b %Y}",
                   f"Chinese labs {_fmt_revenue(cmp['cn_now'])} on {as_of:%b %d, %Y}"],
        hoverinfo='text'))
    today = _add_today_vline(fig)
    tickvals = [0.3, 1, 3, 10, 30, 100, 300]
    fig.update_layout(
        yaxis_title="ARR ($ Billions)", yaxis_type="log",
        xaxis_range=[x_start, today + timedelta(days=20)],
        height=450, template="plotly_white",
        legend=dict(orientation='h', x=0, y=1.02, yanchor='bottom'),
        hovermode='closest')
    fig.update_yaxes(
        tickvals=tickvals,
        ticktext=[_fmt_revenue(v).replace(".0B", "B") for v in tickvals],
        range=[np.log10(1), np.log10(max(us_v) * 1.5)])
    st.plotly_chart(fig, width="stretch")
    _render_rev_us_china_ratio(us_series, cn_series, start, as_of)
    _fn_caption(
        "Neither side's total is on one basis: the labs count different things.",
        ("different things",
         "Anthropic includes sales through cloud partners and OpenAI does not; "
         "Alibaba's figure is a stated floor for its model-services line only; "
         "MiniMax's August figure may be one week annualized. See each lab's row "
         "in the table above."))


def _render_rev_us_china_ratio(us_series, cn_series, start, as_of):
    """US ÷ China over time, each side's top labs only, held flat and
    projected to today."""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    top_n = len(us_series)
    name, color = f"Top {top_n} vs top {top_n}", '#e07a5f'
    fig = go.Figure()
    last = {}
    for nowcast, dash, end in [(False, 'solid', as_of), (True, 'dash', today)]:
        grid, ratio = _rev_ratio_path(us_series, cn_series, start, end,
                                      top_n=top_n, nowcast=nowcast)
        suffix = "projected to today" if nowcast else "held flat"
        fig.add_trace(go.Scatter(
            x=grid, y=ratio, mode='lines',
            line=dict(color=color, width=2.5 if not nowcast else 1.8, dash=dash),
            name=f"{name}, {suffix}",
            hovertemplate=f"{name} ({suffix})<br>%{{x|%b %d, %Y}}<br>"
                          "US ÷ China %{y:.1f}×<extra></extra>"))
        last[nowcast] = ratio[-1]
    _add_today_vline(fig)
    fig.update_layout(
        yaxis_title="US ÷ China ARR", height=380, template="plotly_white",
        xaxis_range=[start - timedelta(days=5), today + timedelta(days=10)],
        legend=dict(orientation='h', x=0, y=1.02, yanchor='bottom'),
        hovermode='closest')
    fig.update_yaxes(rangemode='tozero', ticksuffix='×')
    st.plotly_chart(fig, width="stretch")
    _fn_caption(
        f"With lab counts matched the gap is {last[False]:.0f}×, or "
        f"{last[True]:.0f}× projecting every lab to today.",
        ("lab counts matched",
         f"Each side's {top_n} largest labs on each day, so China's long tail "
         "is not counted against a US side that has none."),
        ("projecting every lab to today",
         "Past its last report each lab continues at the growth rate between "
         "its last two reports, rather than held flat. A nowcast, not data: "
         f"Anthropic has not reported since {_parse_revenue(_ANTHROPIC_REVENUE)[0][-1]:%b %d}."))


_REV_DEFAULTS = {
    "rev_end_year": _default_end_year(
        [datetime.strptime(d, "%Y-%m-%d") for table in (_OPENAI_REVENUE, _ANTHROPIC_REVENUE)
         for d, _ in table]),
    "rev_log_scale": True,
    "rev_2025_only": False,
    "rev_milestones": True,
    "rev_labels": True,
    "rev_combined": False,
}
_REV_TRACKED_KEYS = list(_REV_DEFAULTS.keys()) + [
    "rev_proj_as_of", "oai_n_recent", "ant_n_recent", "comb_n_recent",
    "oai_dt_lo", "oai_dt_hi", "ant_dt_lo", "ant_dt_hi",
    "comb_dt_lo", "comb_dt_hi", "rev_hl_lo", "rev_hl_hi",
]
