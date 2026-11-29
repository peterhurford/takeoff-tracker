"""The METR Horizon tab (`render_metr`)."""

from datetime import timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.config import N_SAMPLES, PROJ_DISCLAIMER
from tracker.fmt import fmt_hrs, log2min_to_label, pretty
from tracker.stats import (
    _fit_slope_p50_intercept_display, _lognormal_from_ci,
    fit_line, superexp_trajectory,
)
from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.widgets import (
    _default_end_year, _default_view_end, _end_year_options, _proj_end,
    _reset_on_as_of_change, _ss_number_input,
)
from tracker.today_forward import _add_today_vline, _tf
from tracker.backtest import _add_backtest_traces, _backtest_summary
from tracker.projection import (
    _add_fan_bands, _add_level_line, _breakpoint_positions, _fc_add_also_ran, _fc_breakpoint_selects,
    _fc_last_segment_slope,
    _fc_add_frontier_point, _fc_add_segment_fits, _fc_add_trend, _fc_arrival_row, _fc_backtest,
    _fc_card_targets, _fc_cards, _fc_days_to, _fc_growth, _fc_layout, _fc_line_curve,
    _fc_line_through, _fc_milestone_tables, _fc_prob_rows, _fc_proj_grid, _fc_trajectories,
    _fc_yaxis, _init_tab_state, _last_piecewise_segment, _piecewise_segments, _sample_ci,
    _superexp_fit,
)
from tracker.data.metr import _metr_pos_ci
from tracker.models.eci import _clear_label_positions, _METR_PLOT_PX


_METR_RESET_KEYS = [
    "custom_dt_lo", "custom_dt_hi",
    "custom_pos_lo_p50", "custom_pos_lo_p80",
    "custom_pos_hi_p50", "custom_pos_hi_p80",
    "piecewise_n_seg", "bp1_select", "bp2_select",
    "custom_dt_dist", "custom_pos_dist",
    "superexp_halflife",
    "superexp_dt_floor", "superexp_dt_ci_lo",
    "superexp_dt_ci_hi", "superexp_pos_lo_p50",
    "superexp_pos_lo_p80", "superexp_pos_hi_p50",
    "superexp_pos_hi_p80",
    "metr_proj_basis",
    "milestones", "labels", "post_gpt4o", "p80",
    "log_scale", "hours_only", "_proj_as_of", "metr_end_year",
    "_metr_seg_config",
]

_METR_DEFAULTS = {
    "metr_proj_basis": "Piecewise linear",
    "piecewise_n_seg": 2,
    "custom_dt_dist": "Lognormal",
    "custom_pos_dist": "Lognormal",
    "milestones": True,
    "labels": True,
    "post_gpt4o": True,
    "p80": False,
    "log_scale": True,
    "hours_only": False,
    "metr_end_year": _default_end_year([m['date'] for m in datasets.frontier_all()]),
}

_METR_SPLICE_CAPTION = ("The 15 models METR reran in November 2026, GPT-4o on, are "
                        "measured on its pooled suite; earlier models, and the 2026 "
                        "ones run on the older suite alone, on Time Horizon 1.1. "
                        "Bars are METR's 80% interval for the pooled models and "
                        "its 95% interval for the rest.")
_METR_DT_HELP = "Doubling time of the horizon, 80% interval."
_METR_POS_HELP = ("Uncertainty in where the trend is today; sets the spread, not the "
                  "center.")
_METR_WORK_TIME_HELP = ("Work time: 1 day = 8 h, 1 week = 40 h, 1 month = 176 h, "
                        "1 year = 2,000 h.")

# Past this the benchmark's tasks say nothing; cards read ">100 work-years".
_METR_CARD_CAP_HRS = 100 * 2000
_METR_BEYOND_HELP = ("The benchmark cannot measure horizons this long; read it as "
                     "'beyond the scale'.")


def _metr_card_hrs(h, hours_only=False):
    """A METR card's horizon, capped at ">100 work-years" (`_METR_CARD_CAP_HRS`)."""
    if h > _METR_CARD_CAP_HRS:
        return f">{_METR_CARD_CAP_HRS // 2000} work-years"
    return fmt_hrs(h, hours_only=hours_only)


def _metr_as_of():
    """The *Project as of* choices and the current pick: (names, name, index into
    the frontier). The selectbox itself is drawn at the bottom of the sidebar."""
    # GPT-4o+ only fits from GPT-4o on, so an earlier vantage point has nothing to fit.
    as_of_names = (datasets.frontier_names()[datasets.gpt4o_idx():] if st.session_state.get('post_gpt4o')
                   else datasets.frontier_names())
    proj_as_of_name = st.session_state.get('_proj_as_of', datasets.frontier_names()[-1])
    if proj_as_of_name not in as_of_names:
        st.session_state.pop('_proj_as_of', None)
        proj_as_of_name = datasets.frontier_names()[-1]
    proj_as_of_idx = datasets.frontier_names().index(proj_as_of_name)
    # The fitted defaults also depend on *GPT-4o+ only*, which sets the fit window.
    _reset_on_as_of_change("_metr_as_of_seen", (proj_as_of_name, bool(st.session_state.get('post_gpt4o'))), [
        "custom_dt_lo", "custom_dt_hi", "superexp_dt_ci_lo", "superexp_dt_ci_hi",
        "bp1_select", "bp2_select",
        *(f"{k}_{r}" for k in ("custom_pos_lo", "custom_pos_hi", "superexp_pos_lo",
                               "superexp_pos_hi") for r in ("p50", "p80"))])
    return as_of_names, proj_as_of_name, proj_as_of_idx


def _metr_pos_inputs(c1, c2, prefix, as_of_idx, p80):
    """The two *Pos CI* inputs (hours), defaulting to the as-of model's interval."""
    _def_lo_hrs, _def_hi_hrs = (
        v / 60 for v in _metr_pos_ci(datasets.frontier_all()[as_of_idx],
                                     'p80_min' if p80 else 'p50_min'))
    _p_suffix = "_p80" if p80 else "_p50"
    lo = _ss_number_input(c1,
        "Pos CI low (h)", prefix + "_lo" + _p_suffix, round(_def_lo_hrs, 1),
        min_value=0.01, step=0.5, help=_METR_POS_HELP)
    hi = _ss_number_input(c2,
        "Pos CI high (h)", prefix + "_hi" + _p_suffix, round(_def_hi_hrs, 1),
        min_value=0.01, step=0.5, help=_METR_POS_HELP)
    return lo, hi


def _metr_linear_controls(cfg, pre_days, pre_vals, pre_ols_dt, p80):
    """The linear bases' *Advanced options*: segments, breakpoints, the doubling-time
    and position CIs and their distributions, written into `cfg`."""
    proj_as_of_idx = cfg['as_of_idx']
    with st.expander("Advanced options"):
        st.button("Reset to defaults", key="reset_linear",
                  on_click=lambda: st.session_state.update(_reset_metr=True))

        # Segments & breakpoints only for Piecewise linear
        _bp_names = [pretty(m['name']) for m in datasets.frontier_all()[:proj_as_of_idx + 1]]
        if cfg['basis'] == "Piecewise linear":
            _seg_options = [1, 2, 3] if len(_bp_names) >= 5 else [1, 2]
            if cfg['n_segments'] not in _seg_options:
                cfg['n_segments'] = _seg_options[-1]
            cfg['n_segments'] = st.radio(
                "Segments", _seg_options,
                horizontal=True, key="piecewise_n_seg")
        else:
            # Plain Linear: force 1 segment, clear stale session state
            cfg['n_segments'] = 1
            st.session_state.pop("piecewise_n_seg", None)

        def _default_bp1_idx():
            _default_bp1 = pretty(datasets.frontier_all()[datasets.gpt4o_idx()]['name']) if datasets.gpt4o_idx() <= proj_as_of_idx else _bp_names[len(_bp_names) // 2]
            return _bp_names.index(_default_bp1) if _default_bp1 in _bp_names else len(_bp_names) // 2
        cfg['breakpoints'] = _fc_breakpoint_selects(
            _bp_names, cfg['n_segments'], _default_bp1_idx, "bp1_select", "bp2_select")

        # Compute DT defaults from the actual last segment
        if cfg['n_segments'] >= 2 and cfg['breakpoints']:
            _slope = _fc_last_segment_slope(_bp_names, cfg['breakpoints'], pre_days, pre_vals)
            _pw_seg_dt = round(1.0 / _slope) if _slope is not None and _slope > 0 else pre_ols_dt
            _default_dt_lo = max(10, int(round(_pw_seg_dt / 2)))
            _default_dt_hi = int(round(_pw_seg_dt * 2))
        else:
            _default_dt_lo = max(10, int(round(pre_ols_dt / 2)))
            _default_dt_hi = int(round(pre_ols_dt * 2))

        # Auto-update DT CIs when segment config changes
        _seg_config = (cfg['n_segments'], tuple(cfg['breakpoints']))
        if st.session_state.get("_metr_seg_config") != _seg_config:
            st.session_state["_metr_seg_config"] = _seg_config
            st.session_state.pop("custom_dt_lo", None)
            st.session_state.pop("custom_dt_hi", None)

        _dt_lo_col, _dt_hi_col = st.columns(2)
        cfg['dt_lo'] = _ss_number_input(_dt_lo_col,
            "DT CI low (days)", "custom_dt_lo", _default_dt_lo,
            min_value=10, max_value=2000, step=5, help=_METR_DT_HELP)
        cfg['dt_hi'] = _ss_number_input(_dt_hi_col,
            "DT CI high (days)", "custom_dt_hi", _default_dt_hi,
            min_value=10, max_value=2000, step=5, help=_METR_DT_HELP)
        if cfg['dt_lo'] > cfg['dt_hi']:
            st.error("DT CI low must be ≤ DT CI high.")
            st.stop()

        cfg['pos_lo'], cfg['pos_hi'] = _metr_pos_inputs(
            *st.columns(2), "custom_pos", proj_as_of_idx, p80)

        cfg['dt_dist'] = st.radio(
            "Trend distribution", ["Normal", "Lognormal", "Log-log"],
            horizontal=True, key="custom_dt_dist",
            help="Normal: symmetric. Lognormal: symmetric in log-space. "
                 "Log-log: fat right tail.")
        cfg['pos_dist'] = st.radio(
            "Position distribution", ["Normal", "Lognormal", "Log-log"],
            horizontal=True, key="custom_pos_dist",
            help="Normal: symmetric. Lognormal: symmetric in log-space. "
                 "Log-log: fat right tail.")


def _metr_superexp_controls(cfg, pre_days, pre_vals, pre_ols_dt, p80):
    """The superexponential basis' *Advanced options*: half-life, floor and the
    doubling-time and position CIs, written into `cfg`."""
    # Pre-compute superexp fit at default halflife to get implied DT for CI defaults
    _pre_se_halflife = 365
    _pre_se_A, _pre_se_K, _pre_se_z = _superexp_fit(pre_days, pre_vals, _pre_se_halflife)
    _pre_se_d_last = pre_days[-1]
    if _pre_se_K > 0:
        _pre_se_dt = _pre_se_halflife / (_pre_se_K * np.log(2) * 2 ** (_pre_se_d_last / _pre_se_halflife))
    else:
        _pre_se_dt = pre_ols_dt
    _default_se_dt_lo = max(10, int(round(_pre_se_dt / 2)))
    _default_se_dt_hi = int(round(_pre_se_dt * 2))

    with st.expander("Advanced options"):
        st.button("Reset to defaults", key="reset_superexp",
                  on_click=lambda: st.session_state.update(_reset_metr=True))
        cfg['halflife'] = _ss_number_input(st,
            "DT half-life (days)", "superexp_halflife", 365,
            min_value=30, max_value=5000, step=30,
            help="How quickly DT shrinks. Lower = faster.")
        cfg['dt_floor'] = _ss_number_input(st,
            "Min DT floor (days)", "superexp_dt_floor", 30,
            min_value=1, max_value=500, step=5,
            help="DT can't shrink below this. Prevents runaway projections.")
        _se_ci1, _se_ci2 = st.columns(2)
        cfg['se_dt_lo'] = _ss_number_input(_se_ci1,
            "DT CI low (days)", "superexp_dt_ci_lo", _default_se_dt_lo,
            min_value=10, max_value=2000, step=5, help=_METR_DT_HELP)
        cfg['se_dt_hi'] = _ss_number_input(_se_ci2,
            "DT CI high (days)", "superexp_dt_ci_hi", _default_se_dt_hi,
            min_value=10, max_value=2000, step=5, help=_METR_DT_HELP)
        if cfg['se_dt_lo'] > cfg['se_dt_hi']:
            st.error("DT CI low must be ≤ DT CI high.")
            st.stop()
        cfg['se_pos_lo'], cfg['se_pos_hi'] = _metr_pos_inputs(
            *st.columns(2), "superexp_pos", cfg['as_of_idx'], p80)


def _metr_sidebar():
    """The tab's sidebar, drawn into the current container; returns its settings."""
    st.header("METR Projection")

    as_of_names, proj_as_of_name, proj_as_of_idx = _metr_as_of()

    # --- Projection basis ---
    basis_options = ["Linear", "Piecewise linear", "Superexponential"]
    proj_basis = st.radio("Projection basis", basis_options, key="metr_proj_basis")

    # Read p80 toggle from session state (widget rendered below, but state persists)
    _sidebar_p80 = st.session_state.get('p80', False)

    cfg = dict(as_of_idx=proj_as_of_idx, basis=proj_basis,
               pos_lo=None, pos_hi=None, dt_lo=None, dt_hi=None,
               dt_dist="Lognormal", pos_dist="Lognormal",
               n_segments=2 if proj_basis == "Piecewise linear" else 1, breakpoints=[],
               halflife=None, se_dt_lo=None, se_dt_hi=None, se_pos_lo=None, se_pos_hi=None,
               dt_floor=30, superexp=proj_basis == "Superexponential")

    # Pre-compute OLS DT for data-driven defaults
    _pre_fr = datasets.frontier_all()[:proj_as_of_idx + 1]
    _pre_base = datasets.frontier_all()[0]['date']
    _pre_days = np.array([(m['date'] - _pre_base).days for m in _pre_fr], dtype=float)
    _pre_vals = np.array([np.log2(m['p50_min']) for m in _pre_fr])
    # The defaults fit the window the trend does: from GPT-4o on under *GPT-4o+ only*
    # (`test_linear_defaults_fit_the_gpt4o_window`). Breakpoints index the full record.
    _fit_from = (datasets.gpt4o_idx() if st.session_state.get('post_gpt4o')
                 and proj_as_of_idx > datasets.gpt4o_idx() else 0)
    _pre_params = fit_line(_pre_days[_fit_from:], _pre_vals[_fit_from:])
    _pre_ols_dt = round(1.0 / _pre_params[1]) if _pre_params[1] > 0 else 100

    if proj_basis in ("Linear", "Piecewise linear"):
        _metr_linear_controls(cfg, _pre_days, _pre_vals, _pre_ols_dt, _sidebar_p80)
    if cfg['superexp']:
        _metr_superexp_controls(cfg, _pre_days[_fit_from:], _pre_vals[_fit_from:],
                                _pre_ols_dt, _sidebar_p80)

    st.markdown("---")
    cfg['milestones'] = st.toggle("Milestones", key="milestones")
    cfg['labels'] = st.toggle("Labels", key="labels")
    cfg['post_gpt4o'] = st.toggle(
        "GPT-4o+ only", key="post_gpt4o",
        help="Fit the trend only to frontier models from GPT-4o (May 2024) on.")
    cfg['p80'] = st.toggle("Use p80", key="p80",
                           help="Tasks completed 80% of the time instead of 50%. "
                                "For models on METR's newer pooled suite it is "
                                "derived: the 50% horizon scaled by the steepness "
                                "of that model's success curve.")
    cfg['log_scale'] = st.toggle("Log scale", key="log_scale")
    cfg['hours_only'] = st.toggle("Hours only", key="hours_only")

    st.markdown("---")
    with st.expander("Projection range"):
        st.selectbox(
            "Project as of",
            as_of_names,
            index=as_of_names.index(proj_as_of_name),
            key='_proj_as_of',
            help="Backtest: project from an earlier model's vantage point.",
        )
        cfg['end_year'] = st.radio(
            "Project through", _end_year_options(),
            horizontal=True, key="metr_end_year")
    return cfg


def _metr_fit_and_draw(cfg):
    """The fitted record and the projection's draws for `cfg`: the frontier used
    and plotted, its arrays, the doubling-time draws (`dt`), the starting
    log2(minutes) draws (`start`) and, superexponential, the fit."""
    proj_as_of_idx = cfg['as_of_idx']
    custom_pos_lo, custom_pos_hi = cfg['pos_lo'], cfg['pos_hi']
    custom_pos_dist = cfg['pos_dist']
    superexp_halflife = cfg['halflife']
    _val_key = 'p80_min' if cfg['p80'] else 'p50_min'

    if cfg['post_gpt4o']:
        frontier_plot = list(datasets.frontier_all()[datasets.gpt4o_idx():])
        plot_start_idx = datasets.gpt4o_idx()
    else:
        frontier_plot = list(datasets.frontier_all())
        plot_start_idx = 0

    base_date = datasets.frontier_all()[0]['date']
    days_all = np.array([(m['date'] - base_date).days for m in datasets.frontier_all()], dtype=float)
    log2_all = np.array([np.log2(m['p50_min']) for m in datasets.frontier_all()])

    _fit_start = datasets.gpt4o_idx() if cfg['post_gpt4o'] else 0
    _fit_end = proj_as_of_idx + 1
    frontier_used = datasets.frontier_all()[_fit_start:_fit_end]
    days_used = days_all[_fit_start:_fit_end]
    log2_used = log2_all[_fit_start:_fit_end]
    n_used = len(frontier_used)
    out = dict(val_key=_val_key, used=frontier_used, plot=frontier_plot,
               plot_start_idx=plot_start_idx, base_date=base_date, days_used=days_used,
               log2_used=log2_used, n_used=n_used,
               log2_disp_used=np.array([np.log2(m[_val_key]) for m in frontier_used]))

    if cfg['basis'] in ("Linear", "Piecewise linear"):
        # Determine which segment to use for fan starting position
        if cfg['n_segments'] >= 2:
            # Build segment indices and fit OLS to last segment
            _bp_names_used = [pretty(m['name']) for m in frontier_used]
            _seg_break_idxs = _breakpoint_positions(_bp_names_used, cfg['breakpoints'])
            # Last segment: from last breakpoint to end
            _last_seg_range = _last_piecewise_segment(_seg_break_idxs, n_used)
            _cu_params = fit_line(days_used[_last_seg_range], log2_used[_last_seg_range])
        else:
            # Single OLS through all used frontier
            _cu_params = fit_line(days_used, log2_used)
        _cu_current_day = (frontier_used[-1]['date'] - datasets.frontier_all()[0]['date']).days
        # Intercept: use p50 slope but fit intercept to display (p50 or p80) data
        _cu_log2_disp = np.array([np.log2(m[_val_key]) for m in frontier_used])
        if cfg['n_segments'] >= 2:
            _seg_d = days_used[_last_seg_range]
            _seg_y = _cu_log2_disp[_last_seg_range]
        else:
            _seg_d = days_used
            _seg_y = _cu_log2_disp
        _cu_intercept = np.mean(_seg_y - _cu_params[1] * _seg_d)  # best intercept given fixed slope
        _cu_fitted_pos = _cu_intercept + _cu_params[1] * _cu_current_day  # log2(minutes)
        _cu_fitted_hrs = 2**_cu_fitted_pos / 60
        n_custom = N_SAMPLES
        # Trend: doubling times drawn across the CI in the chosen distribution
        proj_dt = _sample_ci(cfg['dt_dist'], cfg['dt_lo'], cfg['dt_hi'], n_custom)
        # Position: noise centered on OLS-fitted position, spread from user CI
        if custom_pos_dist == "Log-log":
            _cu_fitted_min = _cu_fitted_hrs * 60
            _cu_pos_sigma_y = (np.log(np.log(custom_pos_hi * 60)) - np.log(np.log(custom_pos_lo * 60))) / (2 * 1.282)
            _cu_pos_mu_y = np.log(np.log(_cu_fitted_min))
            log_min = np.random.lognormal(_cu_pos_mu_y, max(_cu_pos_sigma_y, 0), n_custom)
            proj_start = np.log2(np.exp(log_min))
        elif custom_pos_dist == "Lognormal":
            _cu_pos_sigma = (np.log(custom_pos_hi) - np.log(custom_pos_lo)) / (2 * 1.282)
            _cu_pos_mu = np.log(_cu_fitted_hrs)
            proj_start = np.log2(np.random.lognormal(_cu_pos_mu, max(_cu_pos_sigma, 0), n_custom) * 60)
        else:
            _cu_pos_sigma = (custom_pos_hi - custom_pos_lo) / (2 * 1.282)
            pos_hrs = np.maximum(np.random.normal(_cu_fitted_hrs, max(_cu_pos_sigma, 0), n_custom), custom_pos_lo / 10)
            proj_start = np.log2(pos_hrs * 60)
    elif cfg['basis'] == "Superexponential":
        # Fit y = A + K * 2^(d/halflife) to get trend-consistent starting position
        _se_days = np.array([(m['date'] - datasets.frontier_all()[0]['date']).days for m in frontier_used], dtype=float)
        _se_log2 = np.array([np.log2(m['p50_min']) for m in frontier_used])
        _se_A, _se_K, _se_z = _superexp_fit(_se_days, _se_log2, superexp_halflife)
        # Re-fit intercept to display data (p50 or p80) with the same K from p50
        _se_log2_disp = np.array([np.log2(m[_val_key]) for m in frontier_used])
        _se_A_disp = np.mean(_se_log2_disp - _se_K * _se_z)  # best A given fixed K
        # Fitted position at the current model's date (in log2 minutes)
        _se_current_day = (frontier_used[-1]['date'] - datasets.frontier_all()[0]['date']).days
        _se_fitted_pos = _se_A_disp + _se_K * 2 ** (_se_current_day / superexp_halflife)
        # Implied DT at the current model date from the fit
        # DT(d) = halflife / (K * ln(2) * 2^(d/halflife))
        if _se_K > 0:
            superexp_dt_fitted = superexp_halflife / (_se_K * np.log(2) * 2 ** (_se_current_day / superexp_halflife))
        else:
            superexp_dt_fitted = float('inf')
        n_superexp = N_SAMPLES
        proj_dt = _lognormal_from_ci(cfg['se_dt_lo'], cfg['se_dt_hi'], n_superexp)
        # Position: lognormal noise centered on fitted trend position
        _se_fitted_hrs = 2**_se_fitted_pos / 60
        _se_pos_sigma = (np.log(cfg['se_pos_hi']) - np.log(cfg['se_pos_lo'])) / (2 * 1.282)
        _se_pos_mu = np.log(_se_fitted_hrs)
        proj_start = np.log2(np.random.lognormal(_se_pos_mu, max(_se_pos_sigma, 0), n_superexp) * 60)
        out.update(se_A_disp=_se_A_disp, se_K=_se_K, se_fitted_pos=_se_fitted_pos,
                   se_dt_fitted=superexp_dt_fitted)
    out.update(dt=proj_dt, start=proj_start)
    return out


def _metr_yconv(log2min, log_scale):
    """log2(minutes) to the y-axis: itself on the log scale, else hours."""
    if log_scale:
        return log2min
    return 2**log2min / 60  # hours


def _metr_add_trend_lines(fig, cfg, fit, proj_end_date, yconv):
    """The fitted trend (each piecewise segment, or the superexponential curve)
    and the projection line from its last point."""
    days_used, base_date, proj_dt = fit['days_used'], fit['base_date'], fit['dt']
    superexp_halflife = cfg['halflife']

    def _curve(base_dt, days, y_log2):
        """A trend line's (dates, display y, hovers) from log2(minutes) by day."""
        dates = [base_dt + timedelta(days=int(d)) for d in days]
        y_display = yconv(y_log2)
        texts = [f"{d.strftime('%b %d, %Y')}<br>Trend: {fmt_hrs(2**y / 60, hours_only=cfg['hours_only'])}"
                 for d, y in zip(dates, y_log2)]
        return dates, (y_display.tolist() if hasattr(y_display, 'tolist') else list(y_display)), texts

    if cfg['basis'] in ("Linear", "Piecewise linear"):
        _piecewise = cfg['n_segments'] >= 2
        _segments = (_piecewise_segments(_breakpoint_positions(
            [pretty(m['name']) for m in fit['used']], cfg['breakpoints']), fit['n_used'])
            if _piecewise else [slice(None)])
        _last = _fc_add_segment_fits(
            fig, _segments, days_used,
            lambda idx: _fit_slope_p50_intercept_display(
                days_used[idx], fit['log2_used'][idx], fit['log2_disp_used'][idx]),
            lambda params: f"{(1.0 / params[1] if params[1] > 0 else float('inf')):.0f}d doubling",
            _curve, base_date, _piecewise)
        if _last is not None:
            # Projected portion: the sampled doubling times' median, from the last point
            _seg_params, d_last = _last
            _user_dt_center = float(np.median(proj_dt))
            dates_proj, y_proj, hover_proj = _fc_line_curve(
                _curve, base_date, _fc_line_through(_seg_params, d_last, 1.0 / _user_dt_center),
                d_last, (proj_end_date - base_date).days)
            _fc_add_trend(fig, dates_proj, y_proj, hover_proj,
                          f'Projection ({_user_dt_center:.0f}d doubling, CI {cfg["dt_lo"]}–{cfg["dt_hi"]}d)',
                          'proj')
    elif cfg['basis'] == "Superexponential":
        # Historical portion: fit curve through data
        d_start = int(days_used[0])
        d_last = int(days_used[-1])
        days_hist = np.arange(d_start, d_last + 1, 1)
        dates_hist, y_hist, hover_hist = _curve(
            base_date, days_hist, fit['se_A_disp'] + fit['se_K'] * 2 ** (days_hist / superexp_halflife))
        _fc_add_trend(fig, dates_hist, y_hist, hover_hist,
                      f'Superexp fit (DT≈{fit["se_dt_fitted"]:.0f}d, HL={superexp_halflife}d)')
        # Projected portion: use same formula as trajectories with center DT
        _se_user_dt = float(np.median(proj_dt))
        d_end = (proj_end_date - base_date).days
        days_proj = np.arange(0, d_end - d_last + 1, 1)
        y_proj_growth = superexp_trajectory(days_proj, _se_user_dt, superexp_halflife, cfg['dt_floor'])
        dates_proj, y_proj, hover_proj = _curve(fit['used'][-1]['date'], days_proj,
                                                fit['se_fitted_pos'] + y_proj_growth)
        _fc_add_trend(fig, dates_proj, y_proj, hover_proj,
                      f'Projection (DT={_se_user_dt:.0f}d, CI {cfg["se_dt_lo"]}–{cfg["se_dt_hi"]}d)',
                      'proj')


def _metr_add_models(fig, cfg, fit, bt_lookup, x_range, y_range, yconv):
    """Every measured model: grey also-rans near the frontier, then the frontier,
    each with METR's interval as a bar, named where `_clear_label_positions` puts it."""
    _val_key, frontier_plot, hours_only = fit['val_key'], fit['plot'], cfg['hours_only']
    (_x_lo, _x_hi), (y_min, y_max) = x_range, y_range
    # --- Non-SOTA models: only show those within 2 log2 units (4x) of frontier max to reduce clutter ---
    _metr_frontier_max_log2 = max(np.log2(m[_val_key]) for m in datasets.frontier_all())
    _metr_nf_cutoff = _metr_frontier_max_log2 - 2
    _gpt4o_date = datasets.frontier_all()[datasets.gpt4o_idx()]['date']
    for m in datasets.metr_all():
        if m['is_sota']:
            continue
        m_log2 = np.log2(m[_val_key])
        _th11_only = m['suite'] == 'th11_only'
        if m_log2 < _metr_nf_cutoff and not _th11_only:
            continue
        if cfg['post_gpt4o'] and m['date'] < _gpt4o_date:
            continue
        lv = yconv(m_log2)
        hrs = m[_val_key] / 60
        hover = f"{pretty(m['name'])}<br>{m['date'].strftime('%b %d, %Y')}<br>{fmt_hrs(hrs, hours_only=hours_only)}"
        if _th11_only:
            hover += "<br>Older suite only (tasks to 30 h): not in the trend"
        # Named on hover only: a grey point sits among the frontier's own names.
        _fc_add_also_ran(fig, m['date'], lv, hover)

    # --- Data points: distinguish used vs future ---
    _fr_textpos = _clear_label_positions(
        [((m['date'] - _x_lo) / (_x_hi - _x_lo) * _METR_PLOT_PX[0],
          (yconv(np.log2(m[_val_key])) - y_min) / (y_max - y_min) * _METR_PLOT_PX[1])
         for m in frontier_plot],
        [pretty(m['name']) for m in frontier_plot])
    for idx_m, m in enumerate(frontier_plot):
        global_idx = idx_m + fit['plot_start_idx']  # index into frontier_all
        is_used = global_idx <= cfg['as_of_idx']
        is_selected = global_idx == cfg['as_of_idx']
        lv = yconv(np.log2(m[_val_key]))
        hrs = m[_val_key] / 60
        hover = f"{pretty(m['name'])}<br>{m['date'].strftime('%b %d, %Y')}<br>{fmt_hrs(hrs, hours_only=hours_only)}"
        # The 80% interval where METR gives one: a pooled row's 95% bound can
        # run 60x above its point.
        _bar_lo, _bar_hi = _metr_pos_ci(m, _val_key)

        _fc_add_frontier_point(fig, m['date'], lv, pretty(m['name']), hover,
                               _fr_textpos[idx_m], cfg['labels'], used=is_used,
                               selected=is_selected, bt=bt_lookup.get(pretty(m['name'])))
        if _bar_hi > _bar_lo:
            fig.add_trace(go.Scatter(
                x=[m['date'], m['date']],
                y=[yconv(np.log2(_bar_lo)), yconv(np.log2(_bar_hi))],
                mode='lines',
                line=dict(color='#4F8DFD', width=4) if is_used else dict(color='#999999', width=3),
                opacity=0.2 if is_used else 0.25,
                hoverinfo='skip', showlegend=False,
            ))


def _metr_cards_and_tables(cards, cfg, fit, current):
    """The horizon cards (in `cards`, above the chart) and *Milestone details*."""
    proj_dt, hours_only = fit['dt'], cfg['hours_only']
    is_superexp, superexp_halflife, superexp_dt_floor = cfg['superexp'], cfg['halflife'], cfg['dt_floor']
    current_hrs = current[fit['val_key']] / 60
    start_hrs_samples = 2**fit['start'] / 60
    current_label = pretty(current['name'])
    eoy_targets = _fc_card_targets()

    def _proj_hrs_at(elapsed_days):
        """Each draw's horizon (hours) `elapsed_days` after the current model."""
        doublings = _fc_growth(elapsed_days, proj_dt, is_superexp, superexp_halflife,
                               superexp_dt_floor if is_superexp else None)
        # The frontier is a running max: no reading falls below the measured
        # record, though the trend anchor may draw below it.
        return np.maximum(start_hrs_samples * (2 ** doublings), current_hrs)

    def _show_card(label, display_h, p10_h, p90_h, measured, _date):
        _beyond = display_h > _METR_CARD_CAP_HRS
        st.metric(label=label, value=_metr_card_hrs(display_h, hours_only),
                  help=(_METR_BEYOND_HELP + " " if _beyond else "") + _METR_WORK_TIME_HELP)
        st.caption("measured" if measured else
                   f"80% CI: {_metr_card_hrs(p10_h, hours_only)} – "
                   f"{_metr_card_hrs(p90_h, hours_only)}")

    # All columns use the projection model for coherent "all things considered" forecasts
    _fc_cards(cards, current, current_label, eoy_targets, _proj_hrs_at, current_hrs, _show_card)

    milestone_thresholds = [
        (40, "1 work-week (40h)"),
        (176, "1 work-month (176h)"),
        (2000, "1 work-year (2000h)"),
    ]
    _fc_milestone_tables(
        _fc_prob_rows(milestone_thresholds, eoy_targets, current['date'], _proj_hrs_at),
        [_fc_arrival_row(ms_label, _fc_days_to(
            np.log2(hrs_threshold / start_hrs_samples), proj_dt, is_superexp,
            superexp_halflife, superexp_dt_floor), current['date'], hrs_threshold <= current_hrs)
         for hrs_threshold, ms_label in milestone_thresholds])


def render_metr():
    _init_tab_state("_reset_metr", _METR_RESET_KEYS, _METR_DEFAULTS)

    with st.sidebar:
        cfg = _metr_sidebar()

    _val_key = 'p80_min' if cfg['p80'] else 'p50_min'
    _reliability_label = "p80" if cfg['p80'] else "p50"
    use_log_scale, hours_only = cfg['log_scale'], cfg['hours_only']

    fit = _metr_fit_and_draw(cfg)
    frontier_plot = fit['plot']
    current = fit['used'][-1]

    # ── Plotly chart ─────────────────────────────────────────────────────────

    proj_end_date = _proj_end(cfg['end_year'], current['date'])
    proj_days_arr, proj_dates = _fc_proj_grid(proj_end_date, current['date'])

    # Build all trajectories with correlated (dt, start) pairs
    all_trajectories = _fc_trajectories(fit['start'], fit['dt'], proj_days_arr, cfg['superexp'],
                                        cfg['halflife'], cfg['dt_floor'])

    def _yconv(log2min):
        return _metr_yconv(log2min, use_log_scale)

    pct5 = _yconv(np.percentile(all_trajectories, 5, axis=0))
    pct10 = _yconv(np.percentile(all_trajectories, 10, axis=0))
    pct25 = _yconv(np.percentile(all_trajectories, 25, axis=0))
    pct75 = _yconv(np.percentile(all_trajectories, 75, axis=0))
    pct90 = _yconv(np.percentile(all_trajectories, 90, axis=0))
    pct95 = _yconv(np.percentile(all_trajectories, 95, axis=0))

    fig = go.Figure()

    # --- Fan bands (toself polygons) ---
    _add_fan_bands(fig, proj_dates, [(pct5, pct95), (pct10, pct90), (pct25, pct75)], "52,152,219")

    _metr_add_trend_lines(fig, cfg, fit, proj_end_date, _yconv)

    # --- Milestone hlines ---
    if cfg['milestones']:
        x_lo = frontier_plot[0]['date'] - timedelta(days=30)
        x_hi = proj_end_date
        for hrs, label, color in [
            (8, "1 work-day (8h)", '#888888'),
            (40, "1 work-week (40h)", '#666666'),
            (176, "1 work-month (176h)", '#c0392b'),
        ]:
            _add_level_line(fig, _yconv(np.log2(hrs * 60)), label, color, x_lo, x_hi)

    _add_today_vline(fig)

    # --- Backtesting ---
    is_backtesting, backtest_results, _bt_lookup = _fc_backtest(
        datasets.frontier_all(), cfg['as_of_idx'], all_trajectories, current['date'],
        proj_end_date, lambda m: np.log2(m[_val_key]), lambda m: pretty(m['name']))

    # Axis ranges, set before the points so their names can be placed in pixels.
    # The default end year opens a few months past today, and the y-axis fits the 50%
    # band there: the wider bands run off the top, and a pan or a later
    # *Project through* year shows the rest.
    _x_lo = frontier_plot[0]['date'] - timedelta(days=30)
    _x_hi = _default_view_end(cfg['end_year'], _METR_DEFAULTS['metr_end_year'],
                              proj_end_date, current['date'])
    _i_hi = min((_x_hi - current['date']).days, len(pct75) - 1)
    _y_top = max(pct75[_i_hi], _yconv(np.log2(max(m[_val_key] for m in frontier_plot))))
    if use_log_scale:
        y_min = np.log2(frontier_plot[0][_val_key]) - 1
        y_max = max(_y_top, np.log2(176 * 60)) + 1
    else:
        y_min, y_max = 0, max(_y_top, 176) * 1.25

    _metr_add_models(fig, cfg, fit, _bt_lookup, (_x_lo, _x_hi), (y_min, y_max), _yconv)

    # --- Backtest overlay ---
    if is_backtesting and backtest_results:
        _add_backtest_traces(fig, backtest_results, current['date'], yconv=_yconv)

    # --- Layout ---
    if use_log_scale:
        tick_vals = list(range(int(np.floor(y_min)), int(np.ceil(y_max)) + 1))
        tick_text = [log2min_to_label(v, hours_only=hours_only) for v in tick_vals]
        yaxis_cfg = _fc_yaxis(f"{_reliability_label} Horizon Length (log scale)",
                              [y_min, y_max], tickvals=tick_vals, ticktext=tick_text)
    else:
        yaxis_cfg = _fc_yaxis(f"{_reliability_label} Horizon Length (hours)", [y_min, y_max])
    _fc_layout(fig, [_x_lo, _x_hi], yaxis_cfg, title="Model release date")

    # ── Render chart + metrics ──────────────────────────────────────────────
    _tab_intro("METR Horizon",
               "**How long a task can AI finish on its own?** METR's time horizon is the "
               "length of task, in human working time, that a model completes half the "
               "time. Each point is the best model at its release; the fan shows where the "
               "horizon goes if the fitted trend continues.",
               through=[("METR", _newest(m['date'] for m in datasets.metr_all()))])
    cards = st.container()   # the cards are computed after the chart, shown above it
    st.plotly_chart(_tf(fig), width="stretch")
    _fn_caption(
        _METR_SPLICE_CAPTION,
        ("pooled suite", "TH1.1 with the longer TH2 tasks added (to 200 h), from METR's "
                         "Q4 2026 capability update. Where a model has both readings they "
                         "agree within about 12%, except Claude 4.6 Opus (12 h on the older "
                         "suite, 6.4 h pooled)."),
        ("older suite alone", "TH1.1's longest task is 30 h, so a 2026 model measured "
                              "only there is at the suite's ceiling. Hollow grey, not in "
                              "the trend."))
    if is_backtesting and backtest_results:
        _backtest_summary(backtest_results)

    _metr_cards_and_tables(cards, cfg, fit, current)

    _fn_caption(
        "Time units are human work-time: 1d = 8h, 1w = 40h, 1mo = 176h, "
        "1y = 2000h. These are projections, not forecasts.",
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))
