"""The METR Horizon tab (`render_metr`)."""

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.config import N_SAMPLES, PROJ_DISCLAIMER
from tracker.fmt import fmt_hrs, log2min_to_label, pretty
from tracker.stats import (
    _fit_slope_p50_intercept_display, _log_lognormal_from_ci, _lognormal_from_ci,
    _normal_from_ci, fit_line, superexp_trajectory,
)
from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.widgets import (
    _card_targets, _default_end_year, _default_view_end, _end_year_options, _proj_end,
    _reset_on_as_of_change, _ss_number_input,
)
from tracker.today_forward import _add_today_vline, _tf
from tracker.backtest import _add_backtest_traces, _backtest_stats, _backtest_summary, _bt_color_for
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


def render_metr():
    if st.session_state.pop("_reset_metr", False):
        for k in _METR_RESET_KEYS:
            st.session_state.pop(k, None)
        st.session_state.update(_METR_DEFAULTS)
        st.rerun()

    # Initialize widget defaults on first run (no explicit index=/value= on widgets)
    for k, v in _METR_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ── METR Sidebar controls ─────────────────────────────────────────────
    with st.sidebar:
        st.header("METR Projection")

        # Read "project as of" from session state (widget rendered at bottom of sidebar)
        # GPT-4o+ only fits from GPT-4o on, so an earlier vantage point has nothing to fit.
        as_of_names = (datasets.frontier_names()[datasets.gpt4o_idx():] if st.session_state.get('post_gpt4o')
                       else datasets.frontier_names())
        proj_as_of_name = st.session_state.get('_proj_as_of', datasets.frontier_names()[-1])
        if proj_as_of_name not in as_of_names:
            st.session_state.pop('_proj_as_of', None)
            proj_as_of_name = datasets.frontier_names()[-1]
        proj_as_of_idx = datasets.frontier_names().index(proj_as_of_name)
        _reset_on_as_of_change("_metr_as_of_seen", proj_as_of_name, [
            "custom_dt_lo", "custom_dt_hi", "superexp_dt_ci_lo", "superexp_dt_ci_hi",
            "bp1_select", "bp2_select",
            *(f"{k}_{r}" for k in ("custom_pos_lo", "custom_pos_hi", "superexp_pos_lo",
                                   "superexp_pos_hi") for r in ("p50", "p80"))])

        # --- Projection basis ---
        basis_options = ["Linear", "Piecewise linear", "Superexponential"]
        proj_basis = st.radio("Projection basis", basis_options, key="metr_proj_basis")

        # Read p80 toggle from session state (widget rendered below, but state persists)
        _sidebar_p80 = st.session_state.get('p80', False)
        _sb_val_key = 'p80_min' if _sidebar_p80 else 'p50_min'

        custom_pos_lo = custom_pos_hi = custom_dt_lo = custom_dt_hi = None
        custom_dt_dist = "Lognormal"
        custom_pos_dist = "Lognormal"
        piecewise_n_segments = 1
        piecewise_breakpoints = []
        _is_linear = proj_basis in ("Linear", "Piecewise linear")
        if proj_basis == "Piecewise linear":
            piecewise_n_segments = 2  # default for piecewise

        # Pre-compute OLS DT for data-driven defaults
        _pre_fr = datasets.frontier_all()[:proj_as_of_idx + 1]
        _pre_base = datasets.frontier_all()[0]['date']
        _pre_days = np.array([(m['date'] - _pre_base).days for m in _pre_fr], dtype=float)
        _pre_vals = np.array([np.log2(m['p50_min']) for m in _pre_fr])
        _pre_params = fit_line(_pre_days, _pre_vals)
        _pre_ols_dt = round(1.0 / _pre_params[1]) if _pre_params[1] > 0 else 100

        if _is_linear:
            with st.expander("Advanced options"):
                st.button("Reset to defaults", key="reset_linear",
                          on_click=lambda: st.session_state.update(_reset_metr=True))

                # Segments & breakpoints only for Piecewise linear
                _bp_names = [pretty(m['name']) for m in datasets.frontier_all()[:proj_as_of_idx + 1]]
                if proj_basis == "Piecewise linear":
                    _seg_options = [1, 2, 3] if len(_bp_names) >= 5 else [1, 2]
                    if piecewise_n_segments not in _seg_options:
                        piecewise_n_segments = _seg_options[-1]
                    piecewise_n_segments = st.radio(
                        "Segments", _seg_options,
                        horizontal=True, key="piecewise_n_seg")
                else:
                    # Plain Linear: force 1 segment, clear stale session state
                    piecewise_n_segments = 1
                    st.session_state.pop("piecewise_n_seg", None)
                if piecewise_n_segments >= 2:
                    _default_bp1 = pretty(datasets.frontier_all()[datasets.gpt4o_idx()]['name']) if datasets.gpt4o_idx() <= proj_as_of_idx else _bp_names[len(_bp_names) // 2]
                    _bp1_idx = _bp_names.index(_default_bp1) if _default_bp1 in _bp_names else len(_bp_names) // 2
                    bp1_name = st.selectbox(
                        "Breakpoint", _bp_names[1:],
                        index=max(0, _bp1_idx - 1), key="bp1_select")
                    piecewise_breakpoints.append(bp1_name)
                if piecewise_n_segments >= 3:
                    _bp1_pos = _bp_names.index(bp1_name)
                    _remaining = _bp_names[_bp1_pos + 1:]
                    bp2_name = st.selectbox(
                        "Breakpoint 2", _remaining[:-1],
                        index=len(_remaining[:-1]) // 2, key="bp2_select")
                    piecewise_breakpoints.append(bp2_name)

                # Compute DT defaults from the actual last segment
                if piecewise_n_segments >= 2 and piecewise_breakpoints:
                    _last_bp_idx = _bp_names.index(piecewise_breakpoints[-1]) if piecewise_breakpoints[-1] in _bp_names else 0
                    _pw_seg_days = _pre_days[_last_bp_idx:]
                    _pw_seg_vals = _pre_vals[_last_bp_idx:]
                    if len(_pw_seg_days) >= 2:
                        _pw_seg_params = fit_line(_pw_seg_days, _pw_seg_vals)
                        _pw_seg_dt = round(1.0 / _pw_seg_params[1]) if _pw_seg_params[1] > 0 else _pre_ols_dt
                    else:
                        _pw_seg_dt = _pre_ols_dt
                    _default_dt_lo = max(10, int(round(_pw_seg_dt / 2)))
                    _default_dt_hi = int(round(_pw_seg_dt * 2))
                else:
                    _default_dt_lo = max(10, int(round(_pre_ols_dt / 2)))
                    _default_dt_hi = int(round(_pre_ols_dt * 2))

                # Auto-update DT CIs when segment config changes
                _seg_config = (piecewise_n_segments, tuple(piecewise_breakpoints))
                if st.session_state.get("_metr_seg_config") != _seg_config:
                    st.session_state["_metr_seg_config"] = _seg_config
                    st.session_state.pop("custom_dt_lo", None)
                    st.session_state.pop("custom_dt_hi", None)

                custom_dt_lo, custom_dt_hi = st.columns(2)
                custom_dt_lo = _ss_number_input(custom_dt_lo,
                    "DT CI low (days)", "custom_dt_lo", _default_dt_lo,
                    min_value=10, max_value=2000, step=5, help=_METR_DT_HELP)
                custom_dt_hi = _ss_number_input(custom_dt_hi,
                    "DT CI high (days)", "custom_dt_hi", _default_dt_hi,
                    min_value=10, max_value=2000, step=5, help=_METR_DT_HELP)
                if custom_dt_lo > custom_dt_hi:
                    st.error("DT CI low must be ≤ DT CI high.")
                    st.stop()

                _def_lo_hrs, _def_hi_hrs = (
                    v / 60 for v in _metr_pos_ci(datasets.frontier_all()[proj_as_of_idx], _sb_val_key))
                _pos_lo_col, _pos_hi_col = st.columns(2)
                _p_suffix = "_p80" if _sidebar_p80 else "_p50"
                custom_pos_lo = _ss_number_input(_pos_lo_col,
                    "Pos CI low (h)", "custom_pos_lo" + _p_suffix, round(_def_lo_hrs, 1),
                    min_value=0.01, step=0.5, help=_METR_POS_HELP)
                custom_pos_hi = _ss_number_input(_pos_hi_col,
                    "Pos CI high (h)", "custom_pos_hi" + _p_suffix, round(_def_hi_hrs, 1),
                    min_value=0.01, step=0.5, help=_METR_POS_HELP)

                custom_dt_dist = st.radio(
                    "Trend distribution", ["Normal", "Lognormal", "Log-log"],
                    horizontal=True, key="custom_dt_dist",
                    help="Normal: symmetric. Lognormal: symmetric in log-space. "
                         "Log-log: fat right tail.")
                custom_pos_dist = st.radio(
                    "Position distribution", ["Normal", "Lognormal", "Log-log"],
                    horizontal=True, key="custom_pos_dist",
                    help="Normal: symmetric. Lognormal: symmetric in log-space. "
                         "Log-log: fat right tail.")

        # --- Superexponential controls ---
        superexp_halflife = None
        superexp_dt_ci_lo = superexp_dt_ci_hi = None
        superexp_pos_lo = superexp_pos_hi = None
        superexp_dt_floor = 30
        is_superexp = False
        if proj_basis == "Superexponential":
            is_superexp = True
            # Pre-compute superexp fit at default halflife to get implied DT for CI defaults
            _pre_se_halflife = 365
            _pre_se_z = 2 ** (_pre_days / _pre_se_halflife)
            _pre_se_X = np.column_stack([np.ones_like(_pre_se_z), _pre_se_z])
            (_pre_se_A, _pre_se_K), *_ = np.linalg.lstsq(_pre_se_X, _pre_vals, rcond=None)
            _pre_se_d_last = _pre_days[-1]
            if _pre_se_K > 0:
                _pre_se_dt = _pre_se_halflife / (_pre_se_K * np.log(2) * 2 ** (_pre_se_d_last / _pre_se_halflife))
            else:
                _pre_se_dt = _pre_ols_dt
            _default_se_dt_lo = max(10, int(round(_pre_se_dt / 2)))
            _default_se_dt_hi = int(round(_pre_se_dt * 2))

            with st.expander("Advanced options"):
                st.button("Reset to defaults", key="reset_superexp",
                          on_click=lambda: st.session_state.update(_reset_metr=True))
                superexp_halflife = _ss_number_input(st,
                    "DT half-life (days)", "superexp_halflife", 365,
                    min_value=30, max_value=5000, step=30,
                    help="How quickly DT shrinks. Lower = faster.")
                superexp_dt_floor = _ss_number_input(st,
                    "Min DT floor (days)", "superexp_dt_floor", 30,
                    min_value=1, max_value=500, step=5,
                    help="DT can't shrink below this. Prevents runaway projections.")
                _se_ci1, _se_ci2 = st.columns(2)
                superexp_dt_ci_lo = _ss_number_input(_se_ci1,
                    "DT CI low (days)", "superexp_dt_ci_lo", _default_se_dt_lo,
                    min_value=10, max_value=2000, step=5, help=_METR_DT_HELP)
                superexp_dt_ci_hi = _ss_number_input(_se_ci2,
                    "DT CI high (days)", "superexp_dt_ci_hi", _default_se_dt_hi,
                    min_value=10, max_value=2000, step=5, help=_METR_DT_HELP)
                if superexp_dt_ci_lo > superexp_dt_ci_hi:
                    st.error("DT CI low must be ≤ DT CI high.")
                    st.stop()
                _def_lo_hrs, _def_hi_hrs = (
                    v / 60 for v in _metr_pos_ci(datasets.frontier_all()[proj_as_of_idx], _sb_val_key))
                _se_pos1, _se_pos2 = st.columns(2)
                _p_suffix_se = "_p80" if _sidebar_p80 else "_p50"
                superexp_pos_lo = _ss_number_input(_se_pos1,
                    "Pos CI low (h)", "superexp_pos_lo" + _p_suffix_se, round(_def_lo_hrs, 1),
                    min_value=0.01, step=0.5, help=_METR_POS_HELP)
                superexp_pos_hi = _ss_number_input(_se_pos2,
                    "Pos CI high (h)", "superexp_pos_hi" + _p_suffix_se, round(_def_hi_hrs, 1),
                    min_value=0.01, step=0.5, help=_METR_POS_HELP)

        st.markdown("---")
        show_milestones = st.toggle("Milestones", key="milestones")
        show_labels = st.toggle("Labels", key="labels")
        only_post_gpt4o = st.toggle(
            "GPT-4o+ only", key="post_gpt4o",
            help="Fit the trend only to frontier models from GPT-4o (May 2024) on.")
        use_p80 = st.toggle("Use p80", key="p80",
                            help="Tasks completed 80% of the time instead of 50%. "
                                 "For models on METR's newer pooled suite it is "
                                 "derived: the 50% horizon scaled by the steepness "
                                 "of that model's success curve.")
        use_log_scale = st.toggle("Log scale", key="log_scale")
        hours_only = st.toggle("Hours only", key="hours_only")

        st.markdown("---")
        with st.expander("Projection range"):
            st.selectbox(
                "Project as of",
                as_of_names,
                index=as_of_names.index(proj_as_of_name),
                key='_proj_as_of',
                help="Backtest: project from an earlier model's vantage point.",
            )
            _metr_end_year = st.radio(
                "Project through", _end_year_options(),
                horizontal=True, key="metr_end_year")

    # ── Reliability metric keys ──────────────────────────────────────────────
    _val_key = 'p80_min' if use_p80 else 'p50_min'
    _reliability_label = "p80" if use_p80 else "p50"

    # ── Build data arrays ────────────────────────────────────────────────────
    frontier_used = datasets.frontier_all()[:proj_as_of_idx + 1]

    if only_post_gpt4o:
        frontier_plot = list(datasets.frontier_all()[datasets.gpt4o_idx():])
        plot_start_idx = datasets.gpt4o_idx()
    else:
        frontier_plot = list(datasets.frontier_all())
        plot_start_idx = 0

    base_date = datasets.frontier_all()[0]['date']
    days_all = np.array([(m['date'] - base_date).days for m in datasets.frontier_all()], dtype=float)
    log2_all = np.array([np.log2(m['p50_min']) for m in datasets.frontier_all()])

    _fit_start = datasets.gpt4o_idx() if only_post_gpt4o else 0
    _fit_end = proj_as_of_idx + 1
    frontier_used = datasets.frontier_all()[_fit_start:_fit_end]
    days_used = days_all[_fit_start:_fit_end]
    log2_used = log2_all[_fit_start:_fit_end]
    log2_disp_used = np.array([np.log2(m[_val_key]) for m in frontier_used])
    n_used = len(frontier_used)

    if proj_basis in ("Linear", "Piecewise linear"):
        # Determine which segment to use for fan starting position
        if piecewise_n_segments >= 2:
            # Build segment indices and fit OLS to last segment
            _bp_names_used = [pretty(m['name']) for m in frontier_used]
            _seg_break_idxs = []
            for bp_name in piecewise_breakpoints:
                if bp_name in _bp_names_used:
                    _seg_break_idxs.append(_bp_names_used.index(bp_name))
            # Last segment: from last breakpoint to end
            _last_seg_start = _seg_break_idxs[-1] if _seg_break_idxs else 0
            _last_seg_range = list(range(_last_seg_start, n_used))
            _cu_params = fit_line(days_used[_last_seg_range], log2_used[_last_seg_range])
        else:
            # Single OLS through all used frontier
            _cu_params = fit_line(days_used, log2_used)
        _cu_current_day = (frontier_used[-1]['date'] - datasets.frontier_all()[0]['date']).days
        # Intercept: use p50 slope but fit intercept to display (p50 or p80) data
        _cu_log2_disp = np.array([np.log2(m[_val_key]) for m in frontier_used])
        if piecewise_n_segments >= 2:
            _seg_d = days_used[_last_seg_range]
            _seg_y = _cu_log2_disp[_last_seg_range]
        else:
            _seg_d = days_used
            _seg_y = _cu_log2_disp
        _cu_intercept = np.mean(_seg_y - _cu_params[1] * _seg_d)  # best intercept given fixed slope
        _cu_fitted_pos = _cu_intercept + _cu_params[1] * _cu_current_day  # log2(minutes)
        _cu_fitted_hrs = 2**_cu_fitted_pos / 60
        _eff_dt_lo = custom_dt_lo
        _eff_dt_hi = custom_dt_hi
        n_custom = N_SAMPLES
        # Trend: sample doubling times from chosen distribution, centered on OLS slope
        if custom_dt_dist == "Log-log":
            proj_dt = _log_lognormal_from_ci(_eff_dt_lo, _eff_dt_hi, n_custom)
        elif custom_dt_dist == "Lognormal":
            proj_dt = _lognormal_from_ci(_eff_dt_lo, _eff_dt_hi, n_custom)
        else:
            proj_dt = _normal_from_ci(_eff_dt_lo, _eff_dt_hi, n_custom)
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
    elif proj_basis == "Superexponential":
        # Fit y = A + K * 2^(d/halflife) to get trend-consistent starting position
        _se_days = np.array([(m['date'] - datasets.frontier_all()[0]['date']).days for m in frontier_used], dtype=float)
        _se_log2 = np.array([np.log2(m['p50_min']) for m in frontier_used])
        _se_z = 2 ** (_se_days / superexp_halflife)
        _se_X = np.column_stack([np.ones_like(_se_z), _se_z])
        (_se_A, _se_K), *_ = np.linalg.lstsq(_se_X, _se_log2, rcond=None)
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
        proj_dt = _lognormal_from_ci(superexp_dt_ci_lo, superexp_dt_ci_hi, n_superexp)
        # Position: lognormal noise centered on fitted trend position
        _se_fitted_hrs = 2**_se_fitted_pos / 60
        _se_pos_sigma = (np.log(superexp_pos_hi) - np.log(superexp_pos_lo)) / (2 * 1.282)
        _se_pos_mu = np.log(_se_fitted_hrs)
        proj_start = np.log2(np.random.lognormal(_se_pos_mu, max(_se_pos_sigma, 0), n_superexp) * 60)

    # ── Current SOTA (selected "as of" model) ────────────────────────────────

    current = frontier_used[-1]
    current_hrs = current[_val_key] / 60

    # ── Plotly chart ─────────────────────────────────────────────────────────

    proj_end_date = _proj_end(_metr_end_year, current['date'])
    proj_n_days = (proj_end_date - current['date']).days + 1
    proj_days_arr = np.arange(0, proj_n_days, 1)
    proj_dates = [current['date'] + timedelta(days=int(d)) for d in proj_days_arr]

    # Build all trajectories with correlated (dt, start) pairs
    if is_superexp:
        all_trajectories = proj_start[:, None] + superexp_trajectory(
            proj_days_arr, proj_dt, superexp_halflife, superexp_dt_floor)
    else:
        all_trajectories = proj_start[:, None] + proj_days_arr[None, :] / proj_dt[:, None]

    # y-axis conversion: log2(minutes) -> display value
    def _yconv(log2min):
        """Convert log2(minutes) array/scalar to y-axis value."""
        if use_log_scale:
            return log2min
        return 2**log2min / 60  # hours

    pct5 = _yconv(np.percentile(all_trajectories, 5, axis=0))
    pct10 = _yconv(np.percentile(all_trajectories, 10, axis=0))
    pct25 = _yconv(np.percentile(all_trajectories, 25, axis=0))
    pct75 = _yconv(np.percentile(all_trajectories, 75, axis=0))
    pct90 = _yconv(np.percentile(all_trajectories, 90, axis=0))
    pct95 = _yconv(np.percentile(all_trajectories, 95, axis=0))

    fig = go.Figure()

    # --- Fan bands (toself polygons) ---
    bands_spec = [
        (pct5, pct95, 'rgba(52,152,219,0.10)', '90% CI'),
        (pct10, pct90, 'rgba(52,152,219,0.18)', '80% CI'),
        (pct25, pct75, 'rgba(52,152,219,0.28)', '50% CI'),
    ]
    for lo, hi, color, label in bands_spec:
        x_poly = proj_dates + proj_dates[::-1]
        y_poly = list(hi) + list(lo[::-1])
        fig.add_trace(go.Scatter(
            x=x_poly, y=y_poly,
            fill='toself', fillcolor=color,
            line=dict(width=0),
            name=label, hoverinfo='skip', showlegend=True,
        ))

    # --- Trend lines (the central line of the chart) ---
    # Helper to build hover text for an OLS line over a date range
    def _trend_hover(params, d_start, d_end, base_dt):
        """Build hover texts for an OLS trend line sampled daily. Returns y in display coords."""
        days_range = np.arange(d_start, d_end + 1, 1)
        dates = [base_dt + timedelta(days=int(d)) for d in days_range]
        y_log2 = params[0] + params[1] * days_range
        y_display = _yconv(y_log2)
        texts = []
        for d, y in zip(dates, y_log2):
            h = 2**y / 60
            texts.append(f"{d.strftime('%b %d, %Y')}<br>Trend: {fmt_hrs(h, hours_only=hours_only)}")
        return dates, (y_display.tolist() if hasattr(y_display, 'tolist') else list(y_display)), texts

    if proj_basis in ("Linear", "Piecewise linear"):
        _seg_colors = ['#e74c3c', '#f39c12', '#27ae60']
        if piecewise_n_segments >= 2:
            # Build segment ranges from breakpoint names
            _bp_names_used = [pretty(m['name']) for m in frontier_used]
            _break_idxs = []
            for bp_name in piecewise_breakpoints:
                if bp_name in _bp_names_used:
                    _break_idxs.append(_bp_names_used.index(bp_name))
            # Build segment index ranges (breakpoint included in both adjacent segments)
            _seg_bounds = [0] + _break_idxs + [n_used]
            _segments = []
            for si in range(len(_seg_bounds) - 1):
                end = _seg_bounds[si + 1] + 1 if si < len(_seg_bounds) - 2 else _seg_bounds[si + 1]
                _segments.append(list(range(_seg_bounds[si], min(end, n_used))))
            # Draw each segment
            for si, seg_idx in enumerate(_segments):
                if len(seg_idx) < 2:
                    continue
                seg_params = _fit_slope_p50_intercept_display(days_used[seg_idx], log2_used[seg_idx], log2_disp_used[seg_idx])
                seg_dt = 1.0 / seg_params[1] if seg_params[1] > 0 else float('inf')
                is_last = (si == len(_segments) - 1)
                if is_last:
                    # Historical portion: OLS through data points
                    d0 = int(days_used[seg_idx[0]])
                    d_last = int(days_used[seg_idx[-1]])
                    dates_seg, y_seg, hover_seg = _trend_hover(seg_params, d0, d_last, base_date)
                    fig.add_trace(go.Scatter(
                        x=dates_seg, y=y_seg,
                        mode='lines', line=dict(color='#2c3e50', width=2.5),
                        name=f'Segment {si+1} ({seg_dt:.0f}d doubling)',
                        hovertext=hover_seg, hoverinfo='text',
                    ))
                    # Projected portion: the sampled doubling times' median, from the last point
                    _user_dt_center = float(np.median(proj_dt))
                    _user_slope = 1.0 / _user_dt_center
                    _ols_val_at_last = seg_params[0] + seg_params[1] * d_last
                    _proj_intercept = _ols_val_at_last - _user_slope * d_last
                    _proj_params = np.array([_proj_intercept, _user_slope])
                    d1 = (proj_end_date - base_date).days
                    dates_proj, y_proj, hover_proj = _trend_hover(_proj_params, d_last, d1, base_date)
                    fig.add_trace(go.Scatter(
                        x=dates_proj, y=y_proj,
                        mode='lines', line=dict(color='#2980b9', width=2.5),
                        name=f'Projection ({_user_dt_center:.0f}d doubling, CI {custom_dt_lo}\u2013{custom_dt_hi}d)',
                        hovertext=hover_proj, hoverinfo='text',
                    ))
                else:
                    d0 = int(days_used[seg_idx[0]])
                    d1 = int(days_used[seg_idx[-1]])
                    dates_seg, y_seg, hover_seg = _trend_hover(seg_params, d0, d1, base_date)
                    fig.add_trace(go.Scatter(
                        x=dates_seg, y=y_seg,
                        mode='lines', line=dict(color=_seg_colors[si % len(_seg_colors)], width=2, dash='dash'),
                        name=f'Segment {si+1} ({seg_dt:.0f}d doubling)',
                        hovertext=hover_seg, hoverinfo='text',
                    ))
        else:
            # Single OLS through full used frontier
            custom_params = _fit_slope_p50_intercept_display(days_used, log2_used, log2_disp_used)
            custom_ols_dt = 1.0 / custom_params[1] if custom_params[1] > 0 else float('inf')
            # Historical portion: OLS through data points
            d0 = int(days_used[0])
            d_last = int(days_used[-1])
            dates_seg, y_seg, hover_seg = _trend_hover(custom_params, d0, d_last, base_date)
            fig.add_trace(go.Scatter(
                x=dates_seg, y=y_seg,
                mode='lines', line=dict(color='#2c3e50', width=2.5),
                name=f'OLS trend ({custom_ols_dt:.0f}d doubling)',
                hovertext=hover_seg, hoverinfo='text',
            ))
            # Projected portion: the sampled doubling times' median, from the last point
            _user_dt_center = float(np.median(proj_dt))
            _user_slope = 1.0 / _user_dt_center
            _ols_val_at_last = custom_params[0] + custom_params[1] * d_last
            _proj_intercept = _ols_val_at_last - _user_slope * d_last
            _proj_params = np.array([_proj_intercept, _user_slope])
            d1 = (proj_end_date - base_date).days
            dates_proj, y_proj, hover_proj = _trend_hover(_proj_params, d_last, d1, base_date)
            fig.add_trace(go.Scatter(
                x=dates_proj, y=y_proj,
                mode='lines', line=dict(color='#2980b9', width=2.5),
                name=f'Projection ({_user_dt_center:.0f}d doubling, CI {custom_dt_lo}\u2013{custom_dt_hi}d)',
                hovertext=hover_proj, hoverinfo='text',
            ))
    elif proj_basis == "Superexponential":
        # Historical portion: fit curve through data
        d_start = int(days_used[0])
        d_last = int(days_used[-1])
        days_hist = np.arange(d_start, d_last + 1, 1)
        y_hist = _se_A_disp + _se_K * 2 ** (days_hist / superexp_halflife)
        dates_hist = [base_date + timedelta(days=int(d)) for d in days_hist]
        hover_hist = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {fmt_hrs(2**y / 60, hours_only=hours_only)}" for dt, y in zip(dates_hist, y_hist)]
        y_hist_conv = _yconv(y_hist)
        y_hist_conv = y_hist_conv.tolist() if hasattr(y_hist_conv, 'tolist') else list(y_hist_conv)
        fig.add_trace(go.Scatter(
            x=dates_hist, y=y_hist_conv,
            mode='lines', line=dict(color='#2c3e50', width=2.5),
            name=f'Superexp fit (DT\u2248{superexp_dt_fitted:.0f}d, HL={superexp_halflife}d)',
            hovertext=hover_hist, hoverinfo='text',
        ))
        # Projected portion: use same formula as trajectories with center DT
        _se_user_dt = float(np.median(proj_dt))
        d_end = (proj_end_date - base_date).days
        days_proj = np.arange(0, d_end - d_last + 1, 1)
        y_proj_growth = superexp_trajectory(days_proj, _se_user_dt, superexp_halflife, superexp_dt_floor)
        y_proj_log2 = _se_fitted_pos + y_proj_growth
        dates_proj = [current['date'] + timedelta(days=int(d)) for d in days_proj]
        hover_proj = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {fmt_hrs(2**y / 60, hours_only=hours_only)}" for dt, y in zip(dates_proj, y_proj_log2)]
        y_proj_conv = _yconv(y_proj_log2)
        y_proj_conv = y_proj_conv.tolist() if hasattr(y_proj_conv, 'tolist') else list(y_proj_conv)
        fig.add_trace(go.Scatter(
            x=dates_proj, y=y_proj_conv,
            mode='lines', line=dict(color='#2980b9', width=2.5),
            name=f'Projection (DT={_se_user_dt:.0f}d, CI {superexp_dt_ci_lo}\u2013{superexp_dt_ci_hi}d)',
            hovertext=hover_proj, hoverinfo='text',
        ))

    # --- Milestone hlines ---
    if show_milestones:
        x_lo = frontier_plot[0]['date'] - timedelta(days=30)
        x_hi = proj_end_date
        for hrs, label, color in [
            (8, "1 work-day (8h)", '#888888'),
            (40, "1 work-week (40h)", '#666666'),
            (176, "1 work-month (176h)", '#c0392b'),
        ]:
            lv = _yconv(np.log2(hrs * 60))
            fig.add_trace(go.Scatter(
                x=[x_lo, x_hi], y=[lv, lv],
                mode='lines', line=dict(color=color, width=1.2, dash='dot'),
                hoverinfo='skip', showlegend=False,
            ))
            fig.add_annotation(
                x=1.0, xref='paper', y=lv, text=f"  {label}",
                showarrow=False, xanchor='left', yanchor='middle',
                font=dict(size=10, color=color))

    _add_today_vline(fig)

    # --- Backtesting ---
    is_backtesting = proj_as_of_idx < len(datasets.frontier_all()) - 1
    backtest_results = []
    _bt_lookup = {}
    if is_backtesting:
        _bt_future = datasets.frontier_all()[proj_as_of_idx + 1:]
        backtest_results = _backtest_stats(
            _bt_future, all_trajectories, current['date'], proj_end_date,
            lambda m: np.log2(m[_val_key]),
            lambda m: pretty(m['name']),
        )
        _bt_lookup = {r['name']: r for r in backtest_results}

    # Axis ranges, set before the points so their names can be placed in pixels.
    # The default end year opens a few months past today, and the y-axis fits the 50%
    # band there: the wider bands run off the top, and a pan or a later
    # *Project through* year shows the rest.
    _x_lo = frontier_plot[0]['date'] - timedelta(days=30)
    _x_hi = _default_view_end(_metr_end_year, _METR_DEFAULTS['metr_end_year'],
                              proj_end_date, current['date'])
    _i_hi = min((_x_hi - current['date']).days, len(pct75) - 1)
    _y_top = max(pct75[_i_hi], _yconv(np.log2(max(m[_val_key] for m in frontier_plot))))
    if use_log_scale:
        y_min = np.log2(frontier_plot[0][_val_key]) - 1
        y_max = max(_y_top, np.log2(176 * 60)) + 1
    else:
        y_min, y_max = 0, max(_y_top, 176) * 1.25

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
        if only_post_gpt4o and m['date'] < _gpt4o_date:
            continue
        lv = _yconv(m_log2)
        hrs = m[_val_key] / 60
        hover = f"{pretty(m['name'])}<br>{m['date'].strftime('%b %d, %Y')}<br>{fmt_hrs(hrs, hours_only=hours_only)}"
        if _th11_only:
            hover += "<br>Older suite only (tasks to 30 h): not in the trend"
        # Named on hover only: a grey point sits among the frontier's own names.
        fig.add_trace(go.Scatter(
            x=[m['date']], y=[lv], mode='markers',
            marker=dict(color='#aaaaaa', size=6, symbol='circle-open',
                        line=dict(color='#bbbbbb', width=1)),
            hovertext=hover, hoverinfo='text', showlegend=False,
        ))

    # --- Data points: distinguish used vs future ---
    _fr_textpos = _clear_label_positions(
        [((m['date'] - _x_lo) / (_x_hi - _x_lo) * _METR_PLOT_PX[0],
          (_yconv(np.log2(m[_val_key])) - y_min) / (y_max - y_min) * _METR_PLOT_PX[1])
         for m in frontier_plot],
        [pretty(m['name']) for m in frontier_plot])
    for idx_m, m in enumerate(frontier_plot):
        global_idx = idx_m + plot_start_idx  # index into frontier_all
        is_used = global_idx <= proj_as_of_idx
        is_selected = global_idx == proj_as_of_idx
        lv = _yconv(np.log2(m[_val_key]))
        hrs = m[_val_key] / 60
        hover = f"{pretty(m['name'])}<br>{m['date'].strftime('%b %d, %Y')}<br>{fmt_hrs(hrs, hours_only=hours_only)}"
        # The 80% interval where METR gives one: a pooled row's 95% bound can
        # run 60x above its point.
        _bar_lo, _bar_hi = _metr_pos_ci(m, _val_key)

        if is_used:
            # Normal styling for models used in fitting
            color = '#e74c3c' if is_selected else '#4F8DFD'
            sym = 'star' if is_selected else 'circle'
            sz = 14 if is_selected else 10
            fig.add_trace(go.Scatter(
                x=[m['date']], y=[lv],
                mode='markers' + ('+text' if show_labels else ''),
                marker=dict(color=color, size=sz, symbol=sym,
                            line=dict(color='white', width=1)),
                text=[pretty(m['name'])] if show_labels else None,
                textposition=_fr_textpos[idx_m],
                textfont=dict(size=9, color='#c0392b' if is_selected else '#1a1a2e'),
                hovertext=hover, hoverinfo='text', showlegend=False,
            ))
            if _bar_hi > _bar_lo:
                fig.add_trace(go.Scatter(
                    x=[m['date'], m['date']],
                    y=[_yconv(np.log2(_bar_lo)), _yconv(np.log2(_bar_hi))],
                    mode='lines', line=dict(color='#4F8DFD', width=4), opacity=0.2,
                    hoverinfo='skip', showlegend=False,
                ))
        else:
            _bt_name = pretty(m['name'])
            if is_backtesting and _bt_name in _bt_lookup:
                r = _bt_lookup[_bt_name]
                _btc = _bt_color_for(r)
                _bt_label = f"{_bt_name} (p{r['percentile']:.0f})"
                fig.add_trace(go.Scatter(
                    x=[m['date']], y=[lv],
                    mode='markers+text',
                    marker=dict(color=_btc, size=12, symbol='diamond',
                                line=dict(color='white', width=1)),
                    text=[_bt_label],
                    textposition=_fr_textpos[idx_m],
                    textfont=dict(size=9, color=_btc),
                    hovertext=hover + f"<br>Percentile: {r['percentile']:.0f}%",
                    hoverinfo='text', showlegend=False,
                ))
            else:
                # Grey markers for future models (not used in fitting)
                fig.add_trace(go.Scatter(
                    x=[m['date']], y=[lv],
                    mode='markers' + ('+text' if show_labels else ''),
                    marker=dict(color='#aaaaaa', size=10, symbol='circle-open',
                                line=dict(color='#777777', width=2)),
                    text=[pretty(m['name'])] if show_labels else None,
                    textposition=_fr_textpos[idx_m],
                    textfont=dict(size=9, color='#999999'),
                    hovertext=hover, hoverinfo='text', showlegend=False,
                ))
            if _bar_hi > _bar_lo:
                fig.add_trace(go.Scatter(
                    x=[m['date'], m['date']],
                    y=[_yconv(np.log2(_bar_lo)), _yconv(np.log2(_bar_hi))],
                    mode='lines', line=dict(color='#999999', width=3), opacity=0.25,
                    hoverinfo='skip', showlegend=False,
                ))

    # --- Backtest overlay ---
    if is_backtesting and backtest_results:
        _add_backtest_traces(fig, backtest_results, current['date'], yconv=_yconv)

    # --- Layout ---
    if use_log_scale:
        tick_vals = list(range(int(np.floor(y_min)), int(np.ceil(y_max)) + 1))
        tick_text = [log2min_to_label(v, hours_only=hours_only) for v in tick_vals]
        yaxis_cfg = dict(
            title=f"{_reliability_label} Horizon Length (log scale)",
            tickvals=tick_vals, ticktext=tick_text,
            range=[y_min, y_max],
            gridcolor='rgba(0,0,0,0.1)',
            zeroline=False,
            tickfont=dict(color='#1a1a2e'),
            title_font=dict(color='#1a1a2e'),
        )
    else:
        yaxis_cfg = dict(
            title=f"{_reliability_label} Horizon Length (hours)",
            range=[y_min, y_max],
            gridcolor='rgba(0,0,0,0.1)',
            zeroline=False,
            tickfont=dict(color='#1a1a2e'),
            title_font=dict(color='#1a1a2e'),
        )

    fig.update_layout(
        height=650,
        margin=dict(l=50, r=140, t=50, b=40),
        font=dict(color='#1a1a2e'),
        xaxis=dict(
            title="Model release date",
            range=[_x_lo, _x_hi],
            gridcolor='rgba(0,0,0,0.1)',
            tickfont=dict(color='#1a1a2e'),
            zeroline=False,
        ),
        yaxis=yaxis_cfg,
        hovermode='x unified',
        legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01,
                    bgcolor='rgba(255,255,255,0.95)',
                    font=dict(color='#1a1a2e')),
        plot_bgcolor='white',
        paper_bgcolor='white',
    )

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

    # ── Projections ───────────────────────────────────────────────────────────

    start_hrs_samples = 2**proj_start / 60
    p10_dt, p90_dt = np.percentile(proj_dt, [10, 90])
    current_label = pretty(current['name'])

    eoy_targets = [
        ("Projected today", datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)),
    ] + _card_targets()

    def _proj_hrs_at(elapsed_days, start_hrs, dt_arr, superexp=False, hl=None, floor=None):
        if superexp and hl is not None:
            if floor is not None and floor > 0:
                t_cap = np.where(dt_arr > floor, hl * np.log2(dt_arr / floor), 0.0)
                se_phase = np.minimum(elapsed_days, t_cap)
                doublings_se = (hl / (dt_arr * np.log(2))) * (2**(se_phase / hl) - 1)
                doublings_lin = np.maximum(elapsed_days - t_cap, 0) / floor
                doublings = doublings_se + doublings_lin
            else:
                doublings = (hl / (dt_arr * np.log(2))) * (2**(elapsed_days / hl) - 1)
        else:
            doublings = elapsed_days / dt_arr
        # The frontier is a running max: no reading falls below the measured
        # record, though the trend anchor may draw below it.
        return np.maximum(start_hrs * (2 ** doublings), current_hrs)

    # All columns use the projection model for coherent "all things considered" forecasts
    all_targets = [
        (f"{current_label} ({current['date'].strftime('%b %Y')})", current['date']),
    ] + eoy_targets
    n_all_cols = len(all_targets)
    cols = cards.columns([1.2] + [1] * (n_all_cols - 1))
    for col, (label, target_date) in zip(cols, all_targets):
        elapsed = (target_date - current['date']).days
        proj_hrs = _proj_hrs_at(elapsed, start_hrs_samples, proj_dt, is_superexp, superexp_halflife, superexp_dt_floor if is_superexp else None)
        p10_h, p50_h, p90_h = np.percentile(proj_hrs, [10, 50, 90])
        display_h = current_hrs if elapsed == 0 else p50_h
        with col:
            _beyond = display_h > _METR_CARD_CAP_HRS
            st.metric(label=label, value=_metr_card_hrs(display_h, hours_only),
                      help=(_METR_BEYOND_HELP + " " if _beyond else "") + _METR_WORK_TIME_HELP)
            st.caption("measured" if elapsed == 0 else
                       f"80% CI: {_metr_card_hrs(p10_h, hours_only)} \u2013 "
                       f"{_metr_card_hrs(p90_h, hours_only)}")

    # Milestone tables in expander
    milestone_thresholds = [
        (40, "1 work-week (40h)"),
        (176, "1 work-month (176h)"),
        (2000, "1 work-year (2000h)"),
    ]

    with st.expander("Milestone details"):
        tcol1, tcol2 = st.columns(2)

        with tcol1:
            st.markdown("**Probabilities**")
            rows = []
            for hrs_threshold, ms_label in milestone_thresholds:
                row = {"Milestone": ms_label}
                for eoy_label, target_date in eoy_targets:
                    elapsed = (target_date - current['date']).days
                    proj_hrs = _proj_hrs_at(elapsed, start_hrs_samples, proj_dt, is_superexp, superexp_halflife, superexp_dt_floor if is_superexp else None)
                    prob = np.mean(proj_hrs >= hrs_threshold) * 100
                    row[eoy_label] = f"{prob:.0f}%"
                rows.append(row)
            st.table(rows)

        with tcol2:
            st.markdown("**Estimated arrival**")
            arrival_rows = []
            for hrs_threshold, ms_label in milestone_thresholds:
                doublings_needed = np.log2(hrs_threshold / start_hrs_samples)
                if is_superexp and superexp_halflife is not None:
                    # Doublings during superexp phase (before DT hits floor)
                    dt_floor = superexp_dt_floor
                    t_cap = np.where(proj_dt > dt_floor, superexp_halflife * np.log2(proj_dt / dt_floor), 0.0)
                    d_at_cap = (superexp_halflife / (proj_dt * np.log(2))) * (2**(t_cap / superexp_halflife) - 1)
                    # If needed doublings fit in superexp phase
                    arg = 1 + doublings_needed * proj_dt * np.log(2) / superexp_halflife
                    arg = np.maximum(arg, 1e-10)
                    days_se_only = superexp_halflife * np.log2(arg)
                    # If they don't, use cap + linear remainder
                    leftover = np.maximum(doublings_needed - d_at_cap, 0)
                    days_with_floor = t_cap + leftover * dt_floor
                    days_to = np.where(doublings_needed <= d_at_cap, days_se_only, days_with_floor)
                else:
                    days_to = doublings_needed * proj_dt
                days_to = np.maximum(days_to, 0)
                if hrs_threshold <= current_hrs:
                    days_to = np.zeros_like(days_to)   # already measured
                p10_d, p50_d, p90_d = np.percentile(days_to, [10, 50, 90])
                med_date = current['date'] + timedelta(days=p50_d)
                early_date = current['date'] + timedelta(days=p10_d)
                late_date = current['date'] + timedelta(days=p90_d)
                arrival_rows.append({
                    "Milestone": ms_label,
                    "Median": med_date.strftime('%b %Y'),
                    "80% CI": f"{early_date.strftime('%b %Y')} \u2013 {late_date.strftime('%b %Y')}",
                })
            st.table(arrival_rows)

    _fn_caption(
        "Time units are human work-time: 1d = 8h, 1w = 40h, 1mo = 176h, "
        "1y = 2000h. These are projections, not forecasts.",
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))
