"""The ECI tab (`render_eci`)."""

from datetime import timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.dates import _today
from tracker.config import N_SAMPLES, PROJ_DISCLAIMER
from tracker.fmt import _pc_span, fmt_hrs
from tracker.stats import _lognormal_from_ci, _split_from_ci, fit_line, superexp_trajectory
from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.widgets import (
    _default_view_end, _end_year_options, _proj_end, _reset_on_as_of_change,
    _ss_number_input,
)
from tracker.today_forward import _add_today_vline, _tf
from tracker.backtest import _add_backtest_traces, _backtest_summary
from tracker.projection import (
    _add_fan_bands, _breakpoint_positions, _fc_add_also_ran, _fc_add_frontier_point,
    _fc_breakpoint_selects, _fc_last_segment_slope,
    _fc_add_level_trace, _fc_add_segment_fits, _fc_add_trend, _fc_arrival_row, _fc_backtest,
    _fc_card_targets, _fc_cards, _fc_days_to, _fc_growth, _fc_layout, _fc_line_curve,
    _fc_line_through, _fc_milestone_tables, _fc_prob_rows, _fc_proj_grid, _fc_trajectories,
    _fc_yaxis, _last_piecewise_segment, _piecewise_segments, _superexp_fit,
)
from tracker.models.eci import (
    _AECI_FINISH_LEAD, _eci_default_break_idx, _ECI_DEFAULT_BREAKS, _eci_edge_label_groups, _eci_entity_data,
    _eci_internal_ranges,
    _ECI_ENTITY_FOR_SLUG, _ECI_ENTITY_OPTIONS, _eci_entity_short, _ECI_ENTITY_SLUG,
    _ECI_INTERNAL_ON, _eci_label_positions, _eci_leader_first, _eci_next_milestones,
    _ECI_NONE_LABEL, _eci_order_entities, _ECI_PPY_HELP, _eci_same_frontier,
    _eci_snapshot_lag_days, _eci_tab_defaults, _eci_tab_reset_keys, _ECI_TRAINED_ON,
    _eci_yearly_gain_range, _rl_model_days, _rl_release_rows,
)
from tracker.models.eci_metr import _eci_metr_hover, _eci_to_metr_p50_min
from tracker.models.china import _eci_months_behind
from tracker.tabs.eci_gap import _render_eci_gap_history, _render_eci_leaderboard


def _eci_tab_state(p, tab_frontier_names):
    """Apply a pending reset, fill in defaults, and drop the data-driven settings
    when the projected frontier changes."""
    if st.session_state.pop(f"_reset_{p}", False):
        for k in _eci_tab_reset_keys(p):
            st.session_state.pop(k, None)
            st.query_params.pop(k, None)  # or the rerun rehydrates it
        st.session_state.update(_eci_tab_defaults(p))
        st.rerun()

    for k, v in _eci_tab_defaults(p).items():
        if k not in st.session_state:
            st.session_state[k] = v
    # The CIs, breakpoints and vantage default off the projected frontier, so a
    # new entity under Entity or Compare to takes its own, not the last one's.
    # The first run keeps them, so a shared link's settings survive loading.
    _data_key = tuple(tab_frontier_names)
    _last_key = st.session_state.get(f"_{p}_data_key")
    st.session_state[f"_{p}_data_key"] = _data_key
    if _last_key is not None and _last_key != _data_key:
        for k in ("custom_ppy_lo", "custom_ppy_hi", "custom_pos_lo", "custom_pos_hi",
                  "superexp_ppy_ci_lo", "superexp_ppy_ci_hi", "superexp_pos_lo",
                  "superexp_pos_hi", "bp1_select", "bp2_select"):
            st.session_state.pop(f"{p}_{k}", None)
        st.session_state.pop(f"_{p}_proj_as_of", None)


def _eci_pos_inputs(p, kind, score):
    """The two *Pos CI* inputs (ECI), defaulting to `score` ± 2."""
    c1, c2 = st.columns(2)
    lo = _ss_number_input(c1,
        "Pos CI low (ECI)", f"{p}_{kind}_pos_lo", round(score - 2, 1),
        step=0.5)
    hi = _ss_number_input(c2,
        "Pos CI high (ECI)", f"{p}_{kind}_pos_hi", round(score + 2, 1),
        step=0.5)
    return lo, hi


def _eci_linear_controls(p, cfg, tab_frontier_all, pre, named_break):
    """The linear bases' *Advanced options*: segments, breakpoints, the rate and
    position CIs and their distributions, written into `cfg`."""
    eci_proj_as_of_idx = cfg['as_of_idx']
    _eci_pre_fr, _eci_pre_days, _eci_pre_scores, _eci_pre_ppy = pre
    with st.expander("Advanced options"):
        st.button("Reset to defaults", key=f"reset_{p}_linear",
                  on_click=lambda: st.session_state.update({f"_reset_{p}": True}))

        # Segments & breakpoints only for Piecewise linear
        _eci_bp_names = [m['display_name'] for m in tab_frontier_all[:eci_proj_as_of_idx + 1]]
        if cfg['basis'] == "Piecewise linear":
            _eci_seg_options = [1, 2, 3] if len(_eci_bp_names) >= 5 else [1, 2]
            if cfg['n_segments'] not in _eci_seg_options:
                cfg['n_segments'] = _eci_seg_options[-1]
            # Ensure session state defaults to 2 for Piecewise
            if st.session_state.get(f"{p}_piecewise_n_seg", 1) < 2:
                st.session_state[f"{p}_piecewise_n_seg"] = 2
            cfg['n_segments'] = st.radio(
                "Segments", _eci_seg_options,
                horizontal=True, key=f"{p}_piecewise_n_seg")
        else:
            # Plain Linear: force 1 segment, clear stale session state
            cfg['n_segments'] = 1
            st.session_state.pop(f"{p}_piecewise_n_seg", None)
        cfg['breakpoints'] = _fc_breakpoint_selects(
            _eci_bp_names, cfg['n_segments'],
            lambda: max(1, _eci_default_break_idx(
                tab_frontier_all[:eci_proj_as_of_idx + 1], named_break)),
            f"{p}_bp1_select", f"{p}_bp2_select")

        # Compute PPY defaults from the actual last segment
        if cfg['n_segments'] >= 2 and cfg['breakpoints']:
            _slope = _fc_last_segment_slope(_eci_bp_names, cfg['breakpoints'],
                                            _eci_pre_days, _eci_pre_scores)
            _eci_pw_seg_ppy = (round(_slope * 365.25, 1) if _slope is not None and _slope > 0
                               else _eci_pre_ppy)
            _eci_default_ppy_lo = round(_eci_pw_seg_ppy / 2, 1)
            _eci_default_ppy_hi = round(_eci_pw_seg_ppy * 2, 1)
        elif (_eci_gains := _eci_yearly_gain_range(_eci_pre_fr)) is not None:
            _eci_default_ppy_lo, _eci_default_ppy_hi = _eci_gains
        else:
            _eci_default_ppy_lo = round(_eci_pre_ppy / 2, 1)
            _eci_default_ppy_hi = round(_eci_pre_ppy * 2, 1)

        # Auto-update PPY CIs when segment config changes
        _eci_seg_config = (cfg['n_segments'], tuple(cfg['breakpoints']))
        _eci_last_seg = st.session_state.get(f"_{p}_seg_config")
        st.session_state[f"_{p}_seg_config"] = _eci_seg_config
        if _eci_last_seg is not None and _eci_last_seg != _eci_seg_config:
            st.session_state.pop(f"{p}_custom_ppy_lo", None)
            st.session_state.pop(f"{p}_custom_ppy_hi", None)

        _eci_ppy_lo_col, _eci_ppy_hi_col = st.columns(2)
        cfg['ppy_lo'] = _ss_number_input(_eci_ppy_lo_col,
            "+Pts/Yr CI low", f"{p}_custom_ppy_lo", _eci_default_ppy_lo,
            min_value=0.5, max_value=365.0, step=0.5, help=_ECI_PPY_HELP)
        cfg['ppy_hi'] = _ss_number_input(_eci_ppy_hi_col,
            "+Pts/Yr CI high", f"{p}_custom_ppy_hi", _eci_default_ppy_hi,
            min_value=0.5, max_value=365.0, step=0.5, help=_ECI_PPY_HELP)
        if cfg['ppy_lo'] > cfg['ppy_hi']:
            st.error("+Pts/Yr CI low must be ≤ +Pts/Yr CI high.")
            st.stop()
        cfg['dpp_lo'] = 365.25 / cfg['ppy_hi']  # high PPY = low DPP (fast)
        cfg['dpp_hi'] = 365.25 / cfg['ppy_lo']  # low PPY = high DPP (slow)

        cfg['pos_lo'], cfg['pos_hi'] = _eci_pos_inputs(
            p, "custom", tab_frontier_all[eci_proj_as_of_idx]['eci_score'])

        cfg['dpp_dist'] = st.radio(
            "Trend distribution", ["Normal", "Lognormal", "Log-log"],
            horizontal=True, key=f"{p}_custom_dpp_dist",
            help="Normal: symmetric. Lognormal: symmetric in log-space. "
                 "Log-log: fat right tail.")
        cfg['pos_dist'] = st.radio(
            "Position distribution", ["Normal", "Lognormal"],
            horizontal=True, key=f"{p}_custom_pos_dist",
            help="Normal: symmetric. Lognormal: symmetric in log-space.")


def _eci_superexp_controls(p, cfg, tab_frontier_all, pre):
    """The superexponential basis' *Advanced options*: half-life, rate ceiling
    and the rate and position CIs, written into `cfg`."""
    _eci_pre_fr, _eci_pre_days, _eci_pre_scores, _eci_pre_ppy = pre
    # Pre-compute superexp fit at default halflife to get implied PPY for CI defaults
    _eci_pre_se_halflife = 365
    _eci_pre_se_A, _eci_pre_se_K, _eci_pre_se_z = _superexp_fit(_eci_pre_days, _eci_pre_scores, _eci_pre_se_halflife)
    _eci_pre_se_d_last = _eci_pre_days[-1]
    if _eci_pre_se_K > 0:
        _eci_pre_se_dpp = _eci_pre_se_halflife / (_eci_pre_se_K * np.log(2) * 2 ** (_eci_pre_se_d_last / _eci_pre_se_halflife))
        _eci_pre_se_ppy = round(365.25 / _eci_pre_se_dpp, 1)
    else:
        _eci_pre_se_ppy = _eci_pre_ppy
    _eci_default_se_ppy_lo = round(max(0.5, _eci_pre_se_ppy / 2), 1)
    _eci_default_se_ppy_hi = round(_eci_pre_se_ppy * 2, 1)

    with st.expander("Advanced options"):
        st.button("Reset to defaults", key=f"reset_{p}_superexp",
                  on_click=lambda: st.session_state.update({f"_reset_{p}": True}))
        cfg['halflife'] = _ss_number_input(st,
            "Rate half-life (days)", f"{p}_superexp_halflife", 365,
            min_value=30, max_value=5000, step=30,
            help="How quickly rate grows. Lower = faster.")
        eci_superexp_ppy_ceiling = _ss_number_input(st,
            "Max +Pts/Yr ceiling", f"{p}_superexp_ppy_ceiling", 37.0,
            min_value=1.0, max_value=365.0, step=1.0,
            help="Rate can't exceed this. Prevents runaway projections.")
        cfg['dpp_floor'] = 365.25 / eci_superexp_ppy_ceiling
        _eci_se_ci1, _eci_se_ci2 = st.columns(2)
        eci_superexp_ppy_ci_lo = _ss_number_input(_eci_se_ci1,
            "+Pts/Yr CI low", f"{p}_superexp_ppy_ci_lo", _eci_default_se_ppy_lo,
            min_value=0.5, max_value=365.0, step=0.5)
        eci_superexp_ppy_ci_hi = _ss_number_input(_eci_se_ci2,
            "+Pts/Yr CI high", f"{p}_superexp_ppy_ci_hi", _eci_default_se_ppy_hi,
            min_value=0.5, max_value=365.0, step=0.5)
        if eci_superexp_ppy_ci_lo > eci_superexp_ppy_ci_hi:
            st.error("+Pts/Yr CI low must be ≤ +Pts/Yr CI high.")
            st.stop()
        cfg['se_dpp_lo'] = 365.25 / eci_superexp_ppy_ci_hi  # high PPY = low DPP
        cfg['se_dpp_hi'] = 365.25 / eci_superexp_ppy_ci_lo  # low PPY = high DPP
        cfg['se_pos_lo'], cfg['se_pos_hi'] = _eci_pos_inputs(
            p, "superexp", tab_frontier_all[cfg['as_of_idx']]['eci_score'])


def _eci_sidebar(p, tab_all, tab_frontier_all, tab_frontier_names, sidebar_header, named_break):
    """The projection's sidebar, drawn into the current container; returns its settings."""
    st.header(sidebar_header)

    # Read "project as of" from session state
    eci_proj_as_of_name = st.session_state.get(f"_{p}_proj_as_of", tab_frontier_names[-1])
    if eci_proj_as_of_name not in tab_frontier_names:
        eci_proj_as_of_name = tab_frontier_names[-1]
    eci_proj_as_of_idx = tab_frontier_names.index(eci_proj_as_of_name)
    _reset_on_as_of_change(f"_{p}_as_of_seen", eci_proj_as_of_name, [
        f"{p}_{k}" for k in ("custom_ppy_lo", "custom_ppy_hi", "custom_pos_lo",
                             "custom_pos_hi", "superexp_ppy_ci_lo", "superexp_ppy_ci_hi",
                             "superexp_pos_lo", "superexp_pos_hi", "bp1_select",
                             "bp2_select")])

    # --- Projection basis ---
    eci_basis_options = ["Linear", "Piecewise linear", "Superexponential"]
    eci_proj_basis = st.radio("Projection basis", eci_basis_options, key=f"{p}_proj_basis")

    cfg = dict(as_of_idx=eci_proj_as_of_idx, basis=eci_proj_basis,
               dpp_lo=None, dpp_hi=None, pos_lo=None, pos_hi=None,
               dpp_dist="Lognormal", pos_dist="Lognormal",
               n_segments=2 if eci_proj_basis == "Piecewise linear" else 1, breakpoints=[],
               halflife=None, se_dpp_lo=None, se_dpp_hi=None, se_pos_lo=None, se_pos_hi=None,
               dpp_floor=10, superexp=eci_proj_basis == "Superexponential")

    # Pre-compute OLS PPY for data-driven defaults
    _eci_pre_fr = [m for m in tab_all if m['is_frontier']][:eci_proj_as_of_idx + 1]
    _eci_pre_base = _eci_pre_fr[0]['date'] if _eci_pre_fr else tab_frontier_all[0]['date']
    _eci_pre_days = np.array([(m['date'] - _eci_pre_base).days for m in _eci_pre_fr], dtype=float)
    _eci_pre_scores = np.array([m['eci_score'] for m in _eci_pre_fr])
    _eci_pre_params = fit_line(_eci_pre_days, _eci_pre_scores) if len(_eci_pre_fr) >= 2 else np.array([0, 0.046])
    _eci_pre_ppy = round(_eci_pre_params[1] * 365.25, 1) if _eci_pre_params[1] > 0 else 16.9
    pre = (_eci_pre_fr, _eci_pre_days, _eci_pre_scores, _eci_pre_ppy)

    if eci_proj_basis in ("Linear", "Piecewise linear"):
        _eci_linear_controls(p, cfg, tab_frontier_all, pre, named_break)
    if cfg['superexp']:
        _eci_superexp_controls(p, cfg, tab_frontier_all, pre)

    st.markdown("---")
    cfg['milestones'] = st.toggle("Milestones", key=f"{p}_milestones")
    cfg['labels'] = st.toggle("Labels", key=f"{p}_labels")
    cfg['metr_proj'] = st.toggle("ECI→METR projections", key=f"{p}_eci_metr_proj")

    st.markdown("---")
    with st.expander("Projection range"):
        st.selectbox(
            "Project as of",
            tab_frontier_names,
            index=tab_frontier_names.index(eci_proj_as_of_name),
            key=f"_{p}_proj_as_of",
            help="Backtest: project from an earlier model's vantage point.",
        )
        cfg['end_year'] = st.radio(
            "Project through", _end_year_options(),
            horizontal=True, key=f"{p}_end_year")
    return cfg


def _eci_fit_and_draw(cfg, tab_frontier_all):
    """The fitted record and the projection's draws for `cfg`: the frontier used,
    its arrays, the days-per-point draws (`dpp`), the starting scores (`start`)
    and the linear fit's median rate or the superexponential fit."""
    eci_proj_as_of_idx = cfg['as_of_idx']
    eci_superexp_halflife = cfg['halflife']
    base_date = tab_frontier_all[0]['date']
    days_all_eci = np.array([(m['date'] - base_date).days for m in tab_frontier_all], dtype=float)
    scores_all_eci = np.array([m['eci_score'] for m in tab_frontier_all])

    _eci_fit_start = 0
    _eci_fit_end = eci_proj_as_of_idx + 1
    eci_frontier_used = tab_frontier_all[_eci_fit_start:_eci_fit_end]
    days_used = days_all_eci[_eci_fit_start:_eci_fit_end]
    scores_used = scores_all_eci[_eci_fit_start:_eci_fit_end]
    n_used = len(eci_frontier_used)
    out = dict(used=eci_frontier_used, base_date=base_date, days_used=days_used,
               scores_used=scores_used, n_used=n_used)

    # DPP = days per point (analogous to doubling time but for linear ECI score)
    # score(t) = intercept + slope * t  =>  dpp = 1/slope

    if cfg['basis'] in ("Linear", "Piecewise linear"):
        if cfg['n_segments'] >= 2:
            _eci_bp_names_used = [m['display_name'] for m in eci_frontier_used]
            _eci_seg_break_idxs = _breakpoint_positions(_eci_bp_names_used, cfg['breakpoints'])
            _eci_last_seg_range = _last_piecewise_segment(_eci_seg_break_idxs, n_used)
            _eci_params = fit_line(days_used[_eci_last_seg_range], scores_used[_eci_last_seg_range])
        else:
            _eci_params = fit_line(days_used, scores_used)

        _eci_current_day = (eci_frontier_used[-1]['date'] - base_date).days
        if cfg['n_segments'] >= 2:
            _eci_seg_d = days_used[_eci_last_seg_range]
            _eci_seg_y = scores_used[_eci_last_seg_range]
        else:
            _eci_seg_d = days_used
            _eci_seg_y = scores_used
        _eci_intercept = np.mean(_eci_seg_y - _eci_params[1] * _eci_seg_d)
        _eci_fitted_score = _eci_intercept + _eci_params[1] * _eci_current_day

        _eci_eff_dpp_lo = cfg['dpp_lo']
        _eci_eff_dpp_hi = cfg['dpp_hi']

        # The fan's median rate is the fit's, so the projection carries the trend
        # line on without a kink; the CI only sets the spread either side.
        n_eci = N_SAMPLES
        _eci_center_dpp = (1.0 / _eci_params[1] if _eci_params[1] > 0
                           else np.sqrt(_eci_eff_dpp_lo * _eci_eff_dpp_hi))
        _eci_center_dpp = min(max(_eci_center_dpp, _eci_eff_dpp_lo), _eci_eff_dpp_hi)
        eci_proj_dpp = _split_from_ci(_eci_eff_dpp_lo, _eci_eff_dpp_hi, _eci_center_dpp,
                                      n_eci, cfg['dpp_dist'])

        # Position samples centered on OLS-fitted position
        eci_custom_pos_lo, eci_custom_pos_hi = cfg['pos_lo'], cfg['pos_hi']
        if cfg['pos_dist'] == "Lognormal":
            _eci_pos_offset = 50  # shift so values are safely positive
            _eci_pos_sigma = (np.log(eci_custom_pos_hi + _eci_pos_offset) - np.log(eci_custom_pos_lo + _eci_pos_offset)) / (2 * 1.282)
            _eci_pos_mu = np.log(_eci_fitted_score + _eci_pos_offset)
            eci_proj_start = np.random.lognormal(_eci_pos_mu, max(_eci_pos_sigma, 0), n_eci) - _eci_pos_offset
        else:
            _eci_pos_sigma = (eci_custom_pos_hi - eci_custom_pos_lo) / (2 * 1.282)
            eci_proj_start = np.random.normal(_eci_fitted_score, max(_eci_pos_sigma, 0), n_eci)
        out['center_dpp'] = _eci_center_dpp

    elif cfg['basis'] == "Superexponential":
        # Fit score = A + K * 2^(d/halflife)
        _eci_se_days = np.array([(m['date'] - base_date).days for m in eci_frontier_used], dtype=float)
        _eci_se_scores = np.array([m['eci_score'] for m in eci_frontier_used])
        _eci_se_A, _eci_se_K, _eci_se_z = _superexp_fit(_eci_se_days, _eci_se_scores, eci_superexp_halflife)

        _eci_se_current_day = (eci_frontier_used[-1]['date'] - base_date).days
        _eci_se_fitted_score = _eci_se_A + _eci_se_K * 2 ** (_eci_se_current_day / eci_superexp_halflife)

        # Implied DPP at current date
        if _eci_se_K > 0:
            eci_superexp_dpp_fitted = eci_superexp_halflife / (_eci_se_K * np.log(2) * 2 ** (_eci_se_current_day / eci_superexp_halflife))
        else:
            eci_superexp_dpp_fitted = float('inf')

        n_eci = N_SAMPLES
        eci_proj_dpp = _lognormal_from_ci(cfg['se_dpp_lo'], cfg['se_dpp_hi'], n_eci)

        # Position: normal noise centered on fitted trend position
        _eci_se_pos_sigma = (cfg['se_pos_hi'] - cfg['se_pos_lo']) / (2 * 1.282)
        eci_proj_start = np.random.normal(_eci_se_fitted_score, max(_eci_se_pos_sigma, 0), n_eci)
        out.update(se_A=_eci_se_A, se_K=_eci_se_K, se_fitted=_eci_se_fitted_score,
                   se_dpp_fitted=eci_superexp_dpp_fitted)
    out.update(dpp=eci_proj_dpp, start=eci_proj_start)
    return out


def _eci_gap_hovers(overlay_frontier, overlay_name, metr_proj):
    """(gap_fn, gap_hover, line_hover): months a score lags the overlay's trend
    (None without an overlay), the hover suffix naming that gap, and a trend
    point's suffix (the gap, then METR horizons when `metr_proj`)."""
    _eci_gap_fn = None
    if overlay_frontier is not None and len(overlay_frontier) >= 2:
        _us_fr_tuples = [(mm['date'], mm['eci_score'], '') for mm in overlay_frontier]

        def _eci_gap_fn(score, at_date):
            """Months `score` lags the overlay trend, evaluated at `at_date`."""
            return _eci_months_behind(_us_fr_tuples, score, at_date)

    def _eci_gap_hover(score, at_date):
        """'<br>Gap: X mo behind <overlay>' suffix, or '' with no overlay frontier."""
        if _eci_gap_fn is None:
            return ""
        g = _eci_gap_fn(score, at_date)
        if g >= 0:
            return f"<br>Gap: {g:.1f} mo behind {overlay_name}"
        return f"<br>Gap: {-g:.1f} mo ahead of {overlay_name}"

    def _eci_line_hover(score, at_date):
        """A trend point's hover suffix: the gap, then (toggle on) METR horizons
        at the subject's current-frontier lab, as the metric cards use."""
        out = _eci_gap_hover(score, at_date)
        if metr_proj:
            out += _eci_metr_hover(score)
        return out

    return _eci_gap_fn, _eci_gap_hover, _eci_line_hover


def _eci_add_trend_lines(fig, cfg, fit, proj_end_date, line_hover):
    """The fitted trend (each piecewise segment, or the superexponential curve)
    and the projection line from its last point."""
    days_used, base_date = fit['days_used'], fit['base_date']
    eci_superexp_halflife = cfg['halflife']

    def _eci_curve(base_dt, days, y_scores):
        """A trend line's (dates, scores, hovers) by day."""
        dates = [base_dt + timedelta(days=int(d)) for d in days]
        texts = [f"{d.strftime('%b %d, %Y')}<br>Trend: {y:.1f}{line_hover(y, d)}"
                 for d, y in zip(dates, y_scores)]
        return dates, y_scores.tolist(), texts

    if cfg['basis'] in ("Linear", "Piecewise linear"):
        _eci_pw = cfg['n_segments'] >= 2
        _eci_segments = (_piecewise_segments(_breakpoint_positions(
            [m['display_name'] for m in fit['used']], cfg['breakpoints']), fit['n_used'])
            if _eci_pw else [slice(None)])
        _last = _fc_add_segment_fits(
            fig, _eci_segments, days_used,
            lambda idx: fit_line(days_used[idx], fit['scores_used'][idx]),
            lambda params: f"{365.25 / (1.0 / params[1] if params[1] > 0 else float('inf')):.1f} pts/yr",
            _eci_curve, base_date, _eci_pw)
        if _last is not None:
            # Projected portion: user DPP slope from last data point
            _seg_params, d_last = _last
            _user_dpp_center = fit['center_dpp']
            _user_ppy_center = 365.25 / _user_dpp_center
            dates_proj, y_proj, hover_proj = _fc_line_curve(
                _eci_curve, base_date,
                _fc_line_through(_seg_params, d_last, 1.0 / _user_dpp_center),
                d_last, (proj_end_date - base_date).days)
            _fc_add_trend(fig, dates_proj, y_proj, hover_proj,
                          f'Projection ({_user_ppy_center:.1f} pts/yr, CI {cfg["ppy_lo"]}–{cfg["ppy_hi"]})',
                          'proj')
    elif cfg['basis'] == "Superexponential":
        # Historical portion: fit curve through data
        d_start = int(days_used[0])
        d_last = int(days_used[-1])
        days_hist = np.arange(d_start, d_last + 1, 1)
        dates_hist, y_hist, hover_hist = _eci_curve(
            base_date, days_hist, fit['se_A'] + fit['se_K'] * 2 ** (days_hist / eci_superexp_halflife))
        _fc_add_trend(fig, dates_hist, y_hist, hover_hist,
                      f'Superexp fit ({365.25/fit["se_dpp_fitted"]:.1f} pts/yr, HL={eci_superexp_halflife}d)')
        # Projected portion: use same formula as trajectories with center DPP
        eci_superexp_dpp_ci_lo, eci_superexp_dpp_ci_hi = cfg['se_dpp_lo'], cfg['se_dpp_hi']
        _eci_user_dpp = np.sqrt(eci_superexp_dpp_ci_lo * eci_superexp_dpp_ci_hi)
        d_end = (proj_end_date - base_date).days
        days_proj = np.arange(0, d_end - d_last + 1, 1)
        y_proj_growth = superexp_trajectory(days_proj, _eci_user_dpp, eci_superexp_halflife, cfg['dpp_floor'])
        dates_proj, y_proj, hover_proj = _eci_curve(fit['used'][-1]['date'], days_proj,
                                                    fit['se_fitted'] + y_proj_growth)
        _fc_add_trend(fig, dates_proj, y_proj, hover_proj,
                      (f'Projection ({_eci_user_dpp:.0f} days per point, CI '
                       f'{eci_superexp_dpp_ci_lo:.0f}–{eci_superexp_dpp_ci_hi:.0f})'),
                      'proj')


def _eci_add_reference_marks(fig, x_range, show_labels, tab_frontier_all, fr_textpos,
                             milestone_list, pct50, current, overlay_frontier,
                             us_best_marker, us_match_marker, us_match_label, subject_name):
    """The milestone lines and the reference's marked models (its best, the one
    matching the subject's best, the one matching the subject's projection
    today); returns their right-edge labels as (score, text, color)."""
    x_lo, x_hi = x_range
    _edge_labels = []      # (score, text, color) at the right edge, drawn with the layout

    # A reference model also on the subject's frontier (Frontier vs the
    # lab holding it) is named there already.
    _fr_named = ({m['display_name'] for m in tab_frontier_all}
                 if show_labels else set())

    def _add_us_dot(marker, color, textpos='top center'):
        """Draw a labeled dot at a US model, with a dotted line emanating right."""
        _fc_add_level_trace(fig, marker['score'], color, marker['date'], x_hi)
        fig.add_trace(go.Scatter(
            x=[marker['date']], y=[marker['score']],
            mode='markers' + ('' if marker['name'] in _fr_named else '+text'),
            marker=dict(color=color, size=10, symbol='circle',
                        line=dict(color='white', width=1)),
            text=[marker['name']], textposition=textpos,
            textfont=dict(size=10, color=color),
            hovertext=[f"{marker['name']}<br>"
                       f"{marker['date'].strftime('%b %d, %Y')}<br>"
                       f"ECI {marker['score']:.1f}"],
            hoverinfo='text', showlegend=False,
        ))

    for score_val, label, color in milestone_list:
        # The US-best line emanates rightward from the model's release date
        # rather than spanning the full chart width.
        _is_us_best = (us_best_marker is not None
                       and abs(score_val - us_best_marker['score']) < 1e-6)
        if not _is_us_best:
            _fc_add_level_trace(fig, score_val, color, x_lo, x_hi)
        _edge_labels.append((score_val, label, color))
        if _is_us_best:
            # on the side the subject's latest name is not
            _add_us_dot(us_best_marker, color, textpos=(
                'top left' if fr_textpos[-1].startswith('bottom') else 'bottom right'))

    if us_match_marker is not None:
        if us_best_marker is None or us_match_marker['name'] != us_best_marker['name']:
            _add_us_dot(us_match_marker, '#8e44ad', textpos='bottom left')
        if us_match_label:
            _edge_labels.append((us_match_marker['score'], us_match_label, '#8e44ad'))

    # Third comparison marker: the benchmark model nearest where the
    # subject's median projection sits today. Only meaningful when the
    # benchmark actually reached that level, and skipped when it lands on
    # a model already marked (best / current-best match).
    if overlay_frontier is not None and us_best_marker is not None:
        _pt_today = _today()
        _pt_idx = (_pt_today - current['date']).days
        if 0 <= _pt_idx < len(pct50):
            _proj_today_score = float(pct50[_pt_idx])
            _ovl_best_score = max(m['eci_score'] for m in overlay_frontier)
            _taken = {m['name'] for m in (us_best_marker, us_match_marker) if m}
            if _ovl_best_score >= _proj_today_score:
                _proj_match = min(
                    overlay_frontier,
                    key=lambda m: abs(m['eci_score'] - _proj_today_score))
                if _proj_match['display_name'] not in _taken:
                    _add_us_dot({
                        'date': _proj_match['date'],
                        'score': _proj_match['eci_score'],
                        'name': _proj_match['display_name'],
                    }, '#a569bd', textpos='top left')
                    _edge_labels.append((
                        _proj_match['eci_score'],
                        f"{subject_name or 'Subject'} proj. today {_proj_today_score:.1f}",
                        '#a569bd'))
    return _edge_labels


def _eci_add_overlay(fig, cfg, used, overlay_frontier, overlay_label, overlay_break,
                     proj_end_date):
    """The reference's trend over the subject's chart (split at its own default
    break on a piecewise fit); returns the date the last segment starts, which
    sets the months-behind rate, or None."""
    _eci_seg_start = None
    _eci_piecewise = cfg['basis'] == "Piecewise linear" and cfg['n_segments'] >= 2
    if _eci_piecewise and overlay_frontier is None:
        _eci_used_names = [m['display_name'] for m in used]
        _bps = [b for b in cfg['breakpoints'] if b in _eci_used_names]
        if _bps:
            _eci_seg_start = used[_eci_used_names.index(_bps[-1])]['date']

    # --- Overlay trendline (e.g., US trend on the China chart) ---
    _ovl_bp = (_eci_default_break_idx(overlay_frontier, overlay_break)
               if _eci_piecewise and overlay_frontier is not None
               and len(overlay_frontier) >= 3 else None)
    if _ovl_bp is not None:
        _eci_seg_start = overlay_frontier[_ovl_bp]['date']
        # Both pieces hold the model at the break, as on the subject's fit.
        for _piece, _end, _word in (
                (overlay_frontier[:_ovl_bp + 1], _eci_seg_start, "to"),
                (overlay_frontier[_ovl_bp:], proj_end_date, "since")):
            _pb = _piece[0]['date']
            _pp = fit_line(
                np.array([(m['date'] - _pb).days for m in _piece], dtype=float),
                np.array([m['eci_score'] for m in _piece]))
            fig.add_trace(go.Scatter(
                x=[_pb, _end], y=[_pp[0], _pp[0] + _pp[1] * (_end - _pb).days],
                mode='lines',
                line=dict(color='#1565c0', width=1.25, dash='dot'),
                name=(f'{overlay_label or "Overlay"} {_word} {_eci_seg_start:%b %Y} '
                      f'({_pp[1] * 365.25:.1f} pts/yr)'),
                hoverinfo='skip',
            ))
    elif overlay_frontier is not None and len(overlay_frontier) >= 2:
        _ovl_base = overlay_frontier[0]['date']
        _ovl_days = np.array([(m['date'] - _ovl_base).days for m in overlay_frontier], dtype=float)
        _ovl_scores = np.array([m['eci_score'] for m in overlay_frontier])
        _ovl_params = fit_line(_ovl_days, _ovl_scores)
        _ovl_ppy = _ovl_params[1] * 365.25
        _ovl_x_start = overlay_frontier[0]['date']
        _ovl_x_end = proj_end_date
        _ovl_y_start = _ovl_params[0]
        _ovl_y_end = _ovl_params[0] + _ovl_params[1] * (_ovl_x_end - _ovl_base).days
        fig.add_trace(go.Scatter(
            x=[_ovl_x_start, _ovl_x_end], y=[_ovl_y_start, _ovl_y_end],
            mode='lines',
            line=dict(color='#1565c0', width=1.25, dash='dot'),
            name=f'{overlay_label} ({_ovl_ppy:.1f} pts/yr)' if overlay_label else f'Overlay ({_ovl_ppy:.1f} pts/yr)',
            hoverinfo='skip',
        ))
    return _eci_seg_start


def _eci_add_models(fig, cfg, tab_all, tab_frontier_all, bt_lookup, fr_textpos, nf_cutoff,
                    gap_hover):
    """Every scored model: grey also-rans within `nf_cutoff` of the frontier,
    then the frontier, named on the chart only there."""
    eci_metr_proj = cfg['metr_proj']
    trained = bool(st.session_state.get(_ECI_TRAINED_ON))
    ranges = _eci_internal_ranges(trained) if any(m.get('internal') for m in tab_all) else {}

    def range_hover(m):
        rng = ranges.get(m['display_name'])
        if rng:
            # A zero-width range is a model Epoch scored under its release name.
            return ((f"<br>80% range {rng['eci'][0]:.1f}–{rng['eci'][1]:.1f}"
                     if rng['eci'][1] > rng['eci'][0] else "") + (
                f"<br>Training finished {rng['date'][0]:%b %d} – {rng['date'][1]:%b %d, %Y}"
                if rng['date'] else ""))
        if m.get('eci_range'):
            return f"<br>Epoch's range {m['eci_range'][0]:.1f}–{m['eci_range'][1]:.1f}"
        return ""

    for m in tab_all:
        if m['is_frontier'] or m['eci_score'] < nf_cutoff:
            continue
        hover = f"{m['display_name']}<br>{m['date'].strftime('%b %d, %Y')}<br>ECI: {m['eci_score']:.1f}"
        hover += gap_hover(m['eci_score'], m['date'])
        if eci_metr_proj:
            hover += _eci_metr_hover(m['eci_score'])
        _fc_add_also_ran(fig, m['date'], m['eci_score'], hover + range_hover(m))

    # Then plot frontier models (the rest are named on hover only)
    for idx_m, m in enumerate(tab_frontier_all):
        is_used = idx_m <= cfg['as_of_idx']
        is_selected = idx_m == cfg['as_of_idx']
        hover = f"{m['display_name']}<br>{m['date'].strftime('%b %d, %Y')}<br>ECI: {m['eci_score']:.1f}"
        hover += gap_hover(m['eci_score'], m['date'])
        if eci_metr_proj:
            hover += _eci_metr_hover(m['eci_score'])
        if m.get('internal'):
            hover += ("<br>Internal model: ECI projected from "
                      + _ECI_INTERNAL_INDEX[m['organization']])
        hover += range_hover(m)

        # Internal models (the *Known internal models* toggle) are diamonds in
        # their lab's colour.
        _fc_add_frontier_point(
            fig, m['date'], m['eci_score'], m['display_name'], hover, fr_textpos[idx_m],
            cfg['labels'], used=is_used, selected=is_selected,
            bt=bt_lookup.get(m['display_name']),
            color=_ECI_INTERNAL_RGB[m['organization']][0] if m.get('internal') else '#4F8DFD',
            symbol='diamond' if m.get('internal') else 'circle')
        if m['display_name'] in ranges:
            _eci_add_range_bars(fig, m['date'], m['eci_score'], ranges[m['display_name']],
                                _ECI_INTERNAL_RGB[m['organization']][1])


# Each lab's internal models: marker colour, and its range bars' (faint;
# `_render_bar_hover` lifts the hovered one).
_ECI_INTERNAL_RGB = {'Anthropic': ('#e67e22', 'rgba(230,126,34,0.28)'),
                     'OpenAI': ('#10a37f', 'rgba(16,163,127,0.32)')}
_ECI_INTERNAL_INDEX = {'Anthropic': "Anthropic's AECI", 'OpenAI': "OpenAI's OECI"}


def _eci_add_range_bars(fig, date, eci, rng, color):
    """Faint error bars on the last trace drawn, an estimated point: `rng['eci']`
    and, where the date is an estimate too, `rng['date']`. The date bar is a
    trace of its own, right after the point's, where the hover script looks for
    it: Plotly draws no error bars along a date axis."""
    lo, hi = rng['eci']
    fig.data[-1].update(error_y=dict(
        type='data', symmetric=False, array=[hi - eci], arrayminus=[eci - lo],
        color=color, thickness=1.5, width=3))
    if rng['date']:
        fig.add_trace(go.Scatter(
            x=list(rng['date']), y=[eci, eci], mode='lines+markers', meta='vpDateBar',
            line=dict(color=color, width=1.5),
            marker=dict(symbol='line-ns', size=6, color=color,
                        line=dict(color=color, width=1.5)),
            hoverinfo='skip', showlegend=False))


def _render_bar_hover():
    """Darken a point's error bars while it is hovered: Plotly has no hover
    style for them, so this page script finds the hovered trace's own."""
    st.html(
        """
        <script>
        (function () {
          function lift(gd, i, on) {
            var pt = gd._fullData[i], bar = gd._fullData[i + 1];
            var paths = ".trace" + pt.uid + " .errorbar path";
            if (bar && bar.meta === "vpDateBar") {
              paths += ", .trace" + bar.uid + " path";
            }
            gd.querySelectorAll(paths).forEach(function (p) {
              if (p.__vpFaint === undefined) { p.__vpFaint = p.style.strokeOpacity; }
              p.style.strokeOpacity = on ? "0.9" : p.__vpFaint;
            });
          }
          function bind(gd) {
            if (gd.__vpBars || !gd.on) { return; }
            gd.__vpBars = true;
            gd.on("plotly_hover", function (e) {
              e.points.forEach(function (p) { lift(gd, p.curveNumber, true); });
            });
            gd.on("plotly_unhover", function (e) {
              e.points.forEach(function (p) { lift(gd, p.curveNumber, false); });
            });
          }
          function scan() {
            document.querySelectorAll(".js-plotly-plot").forEach(function (gd) {
              if (gd.layout && gd.layout.meta && gd.layout.meta.vpBars) { bind(gd); }
            });
          }
          if (!window.__vpBarsWatch) {
            window.__vpBarsWatch = true;
            var queued = false;
            new MutationObserver(function () {
              if (queued) { return; }
              queued = true;
              requestAnimationFrame(function () { queued = false; scan(); });
            }).observe(document.body, {childList: true, subtree: true});
          }
          scan();
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _eci_cards_and_tables(cards, cfg, fit, current, gap_fn, milestone_list,
                          extra_table_milestones):
    """The score cards (in `cards`, above the chart; months behind in a
    comparison) and *Milestone details*."""
    eci_proj_dpp, eci_is_superexp = fit['dpp'], cfg['superexp']
    eci_superexp_halflife, eci_superexp_dpp_floor = cfg['halflife'], cfg['dpp_floor']
    eci_current_score = current['eci_score']
    eci_start_samples = fit['start']
    eci_current_label = current['display_name']
    eoy_targets = _fc_card_targets()

    def _proj_score_at(elapsed_days):
        """Each draw's ECI score `elapsed_days` after the current model."""
        pts = _fc_growth(elapsed_days, eci_proj_dpp, eci_is_superexp, eci_superexp_halflife,
                         eci_superexp_dpp_floor if eci_is_superexp else None)
        # The frontier is a running max: no reading falls below the measured
        # record, though the trend anchor may draw below it.
        return np.maximum(eci_start_samples + pts, eci_current_score)

    def _metr_median_str(eci_score):
        _, p50_lo, p50_hi = _eci_to_metr_p50_min(eci_score)
        return f"METR p50 {fmt_hrs(p50_lo / 60)}–{fmt_hrs(p50_hi / 60)}"

    def _show_card(label, display_s, p10_s, p90_s, measured, target_date):
        # With an overlay a card reads months behind its trend, not the score.
        if gap_fn is not None:
            # A lower score is further behind, so p10 gives the larger gap.
            g50 = gap_fn(display_s, target_date)
            g_lo = gap_fn(p90_s, target_date)
            g_hi = gap_fn(p10_s, target_date)
            st.metric(label=label, value=_pc_span(g50))
            st.caption("measured" if measured
                       else f"80% CI: {_pc_span(g_lo)} – {_pc_span(g_hi)}")
        else:
            st.metric(label=label, value=f"{display_s:.1f}")
            st.caption("measured" if measured
                       else f"80% CI: {p10_s:.1f} – {p90_s:.1f}")
        if cfg['metr_proj']:
            st.markdown(
                f"<div style='font-size:0.72em; color:#888; margin-top:-0.4em;'>"
                f"{_metr_median_str(display_s)}</div>",
                unsafe_allow_html=True,
            )

    # All columns use the projection model for coherent forecasts
    _fc_cards(cards, current, eci_current_label, eoy_targets, _proj_score_at,
              eci_current_score, _show_card)

    # Milestone tables (extra_table_milestones appear only here, not as chart hlines)
    eci_milestone_thresholds = [(s, l) for s, l, _c in milestone_list]
    if extra_table_milestones:
        eci_milestone_thresholds = sorted(
            eci_milestone_thresholds + list(extra_table_milestones),
            key=lambda x: x[0])

    if eci_milestone_thresholds:
        _fc_milestone_tables(
            _fc_prob_rows(eci_milestone_thresholds, eoy_targets, current['date'],
                          _proj_score_at),
            [_fc_arrival_row(ms_label, _fc_days_to(
                score_threshold - eci_start_samples, eci_proj_dpp, eci_is_superexp,
                eci_superexp_halflife, eci_superexp_dpp_floor),
                current['date'], score_threshold <= eci_current_score)
             for score_threshold, ms_label in eci_milestone_thresholds])


def _render_eci_tab(tab_all, tab_frontier_all, tab_frontier_names, p,
                    sidebar_header, milestone_list,
                    overlay_frontier=None, overlay_label=None,
                    extra_table_milestones=None, us_best_marker=None,
                    us_match_marker=None, us_match_label=None,
                    overlay_name="US", subject_name=None, named_break=None,
                    overlay_break=None):
    """Project one entity's ECI frontier, against an overlay reference when one
    is given; returns (dates, sampled paths, last segment's start) for the
    months-behind chart."""
    _eci_tab_state(p, tab_frontier_names)

    with st.sidebar:
        cfg = _eci_sidebar(p, tab_all, tab_frontier_all, tab_frontier_names,
                           sidebar_header, named_break)

    fit = _eci_fit_and_draw(cfg, tab_frontier_all)
    eci_current = fit['used'][-1]

    # ── Build trajectories ────────────────────────────────────────────────
    proj_end_date = _proj_end(cfg['end_year'], eci_current['date'])
    proj_days_arr, proj_dates = _fc_proj_grid(proj_end_date, eci_current['date'])
    all_trajectories = _fc_trajectories(fit['start'], fit['dpp'], proj_days_arr,
                                        cfg['superexp'], cfg['halflife'], cfg['dpp_floor'])

    pct5 = np.percentile(all_trajectories, 5, axis=0)
    pct10 = np.percentile(all_trajectories, 10, axis=0)
    pct25 = np.percentile(all_trajectories, 25, axis=0)
    pct50 = np.percentile(all_trajectories, 50, axis=0)
    pct75 = np.percentile(all_trajectories, 75, axis=0)
    pct90 = np.percentile(all_trajectories, 90, axis=0)
    pct95 = np.percentile(all_trajectories, 95, axis=0)

    fig = go.Figure()

    # --- Fan bands ---
    _add_fan_bands(fig, proj_dates, [(pct5, pct95), (pct10, pct90), (pct25, pct75)], "52,152,219")

    _eci_gap_fn, _eci_gap_hover, _eci_line_hover = _eci_gap_hovers(
        overlay_frontier, overlay_name, cfg['metr_proj'])

    _eci_add_trend_lines(fig, cfg, fit, proj_end_date, _eci_line_hover)

    # --- Milestone hlines ---
    _edge_labels = []
    _fr_textpos = _eci_label_positions(tab_frontier_all)
    if cfg['milestones']:
        _edge_labels = _eci_add_reference_marks(
            fig, (tab_all[0]['date'] - timedelta(days=30), proj_end_date), cfg['labels'],
            tab_frontier_all, _fr_textpos, milestone_list, pct50, eci_current, overlay_frontier,
            us_best_marker, us_match_marker, us_match_label, subject_name)

    _eci_seg_start = _eci_add_overlay(fig, cfg, fit['used'], overlay_frontier, overlay_label,
                                      overlay_break, proj_end_date)

    _add_today_vline(fig)

    # --- Backtesting ---
    eci_is_backtesting, eci_backtest_results, _eci_bt_lookup = _fc_backtest(
        tab_frontier_all, cfg['as_of_idx'], all_trajectories, eci_current['date'],
        proj_end_date, lambda m: m['eci_score'], lambda m: m['display_name'])

    # --- Data points ---
    # Non-frontier models: only show those within 10 pts of frontier max to reduce clutter
    _eci_frontier_max = max(m['eci_score'] for m in tab_all if m['is_frontier'])
    _eci_nf_cutoff = _eci_frontier_max - 10
    _eci_add_models(fig, cfg, tab_all, tab_frontier_all, _eci_bt_lookup, _fr_textpos,
                    _eci_nf_cutoff, _eci_gap_hover)

    # --- Backtest overlay ---
    if eci_is_backtesting and eci_backtest_results:
        _add_backtest_traces(fig, eci_backtest_results, eci_current['date'])

    # --- Layout ---
    # Determine y range from data and projections
    all_scores = [m['eci_score'] for m in tab_all if m['is_frontier'] or m['eci_score'] >= _eci_nf_cutoff]
    y_min = min(all_scores) - 5
    _milestone_y_max = max(s for s, _, _ in milestone_list) if milestone_list else 170
    # As on METR: the default view stops a few months out and fits the 50% band, the
    # wider bands and any milestone above it running off the top.
    _x_hi = _default_view_end(cfg['end_year'], _eci_tab_defaults(p)[f"{p}_end_year"],
                              proj_end_date, eci_current['date'])
    _i_hi = min((_x_hi - eci_current['date']).days, len(pct75) - 1)
    y_max = max(pct75[_i_hi], max(all_scores) + 5,
                min([_milestone_y_max, pct95[_i_hi]])) + 5
    for _y, _text in _eci_edge_label_groups(_edge_labels, (y_max - y_min) / 560 * 13):
        fig.add_annotation(x=1.0, xref='paper', y=_y, text=_text, showarrow=False,
                           xanchor='left', yanchor='middle', align='left',
                           font=dict(size=10))
    _fc_layout(fig, [tab_all[0]['date'] - timedelta(days=30), _x_hi],
               _fc_yaxis("ECI Score", [y_min, y_max]))
    fig.update_layout(meta=dict(vpBars=True))

    # ── Render chart + metrics ──────────────────────────────────────────────
    cards = st.container()   # the cards are computed after the chart, shown above it
    st.plotly_chart(_tf(fig), width="stretch")
    _render_bar_hover()
    if eci_is_backtesting and eci_backtest_results:
        _backtest_summary(eci_backtest_results)

    _eci_cards_and_tables(cards, cfg, fit, eci_current, _eci_gap_fn, milestone_list,
                          extra_table_milestones)

    _fn_caption(
        "ECI = Epoch Capabilities Index. +Pts/Yr = ECI points gained per year. "
        "These are projections, not forecasts.",
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))
    return proj_dates, all_trajectories, _eci_seg_start


def render_eci():
    # *Entity* is the reference; *Compare to* the subject projected against it,
    # or none to project the reference alone. Deep-linked as ?a= / ?b=, omitted
    # at the defaults.
    _b_opts = [_ECI_NONE_LABEL] + _ECI_ENTITY_OPTIONS
    _url_a = _ECI_ENTITY_FOR_SLUG.get(st.query_params.get("a", "").lower())
    _url_b = _ECI_ENTITY_FOR_SLUG.get(st.query_params.get("b", "").lower())
    if _url_a not in _ECI_ENTITY_OPTIONS:
        _url_a = _ECI_ENTITY_OPTIONS[0]
    if _url_b in _b_opts:
        _url_a, _url_b = _eci_leader_first(_url_a, _url_b, st.session_state.get(
            "eci_internal", _eci_tab_defaults("eci")["eci_internal"]))
    _a_idx = _ECI_ENTITY_OPTIONS.index(_url_a)
    _b_idx = _b_opts.index(_url_b) if _url_b in _b_opts else 0

    with st.sidebar:
        entity_a = st.selectbox(
            "Entity", _ECI_ENTITY_OPTIONS, index=_a_idx, key="eci_entity_a",
            on_change=_eci_order_entities)
        entity_b = st.selectbox(
            "Compare to", _b_opts, index=_b_idx, key="eci_entity_b",
            on_change=_eci_order_entities,
            help="Entity is always the one ahead: picking a lab or country "
                 "that leads it swaps the two.")
        if swapped := st.session_state.pop("_eci_swapped", None):
            st.caption(f"Swapped: {swapped[0]} leads {swapped[1]}, so it is the Entity.")
        st.session_state.setdefault("eci_internal", _eci_tab_defaults("eci")["eci_internal"])
        internal = st.toggle(
            "Known internal models", key="eci_internal",
            on_change=_eci_order_entities,
            help="Adds the internal models Anthropic and OpenAI have published "
                 "scores for, at projected ECI: the lab's own index less its gap "
                 "to Epoch's at that date. Orange diamonds are Anthropic's "
                 "(Mythos Preview, Models 2-7), from METR's October 2026 "
                 "assessment and Anthropic's own chart. Green are OpenAI's "
                 "(Altair to Gacrux), from its December 2026 update. Dated at "
                 "first internal use, or for five of OpenAI's seven at the first "
                 "recorded evaluation, the only date given. Other labs have "
                 "published none. "
                 "Faint bars are 80% ranges for the ECI and, at training "
                 "finish, the plausible dates. "
                 "China has no internal models in the data, and none are left out: "
                 "Chinese labs mostly ship open weights within weeks of a run "
                 "ending (the 21-day China lag), so US internal against China "
                 "released is close to like for like.")
        st.session_state.setdefault("eci_trained", _eci_tab_defaults("eci")["eci_trained"])
        rl = _rl_release_rows()
        trained = st.toggle(
            "Date at training finish", key="eci_trained",
            help="Dates every model when its training finished rather than at "
                 "release, so public models line up with the internal ones: "
                 "METR's estimated finish for Anthropic's models (Fable 5.2 is "
                 f"Model 3 Early, {_rl_model_days('Model 3 Early')} days before "
                 "release), OpenAI's internal deployment dates less an assumed "
                 f"~{_AECI_FINISH_LEAD.days} days (a Pro model takes its base model's), other US releases "
                 f"less the median of the {len(rl)} OpenAI and Anthropic releases "
                 f"with a known first internal use ({_eci_snapshot_lag_days():.0f} "
                 "days), Chinese releases less China's lag. That US lag is "
                 "measured only in part: internal use to release is published "
                 f"dates (median {np.median([r['days_use'] for r in rl]):.0f} "
                 f"days); training finish to internal use is an assumed ~{_AECI_FINISH_LEAD.days}. "
                 "One check on it is GPT-5.5: pretraining done ~Mar 24, "
                 "2026, deployed internally Apr 9, released Apr 23. A longer "
                 "hold at Google would pull its models earlier "
                 "and shrink Fable 5.2's lead. Evidence: the *Release Lag* tab.")

    # Keep the URL in sync (omit params at their defaults).
    if entity_a == "US best":
        st.query_params.pop("a", None)
    else:
        st.query_params["a"] = _ECI_ENTITY_SLUG[entity_a]
    if entity_b == _ECI_NONE_LABEL:
        st.query_params.pop("b", None)
    else:
        st.query_params["b"] = _ECI_ENTITY_SLUG[entity_b]

    st.session_state[_ECI_INTERNAL_ON] = internal
    st.session_state[_ECI_TRAINED_ON] = trained
    try:
        _render_eci_views(entity_a, entity_b)
    finally:
        st.session_state[_ECI_INTERNAL_ON] = False
        st.session_state[_ECI_TRAINED_ON] = False


def _render_eci_views(entity_a, entity_b):
    _tab_intro(
        "Epoch ECI",
        "**How capable is the best AI model, on one scale?** Epoch's Capabilities "
        "Index (ECI) combines many benchmarks into a single score, so models tested "
        "on different benchmarks can be compared. Each point is a new best score; "
        "the fan shows where the frontier goes if the fitted trend continues.",
        through=[("Epoch ECI", _newest(m['date'] for m in datasets.eci_all()))])
    if entity_b not in (_ECI_NONE_LABEL, entity_a) and _eci_same_frontier(entity_a, entity_b):
        st.info(f"{entity_a} and {entity_b} have the same frontier: every model that "
                f"set one set the other, so there is no gap to chart. Showing "
                f"{entity_a} alone.")
        entity_b = _ECI_NONE_LABEL
    proj = _render_eci_projection(entity_a, entity_b)
    since = proj[2] if proj else None
    _render_eci_gap_history(entity_a, entity_b, proj[:2] if proj else None, since)
    _render_eci_leaderboard(entity_a, entity_b)


def _render_eci_projection(entity_a, entity_b):
    """Draw the projection; in the comparison view, return the subject's
    (dates, sampled ECI paths) for the months-behind chart."""
    # Short display names ("US best" → "US") for composed labels/titles.
    _a_name = _eci_entity_short(entity_a)
    _b_name = _eci_entity_short(entity_b)

    # No (or self-) comparison: project the benchmark itself, single-entity view.
    if entity_b == _ECI_NONE_LABEL or entity_b == entity_a:
        s_all, s_fr, s_names = _eci_entity_data(entity_a)
        if len(s_fr) < 2:
            st.warning(f"Not enough {_a_name} models on the ECI frontier to project.")
            return
        # The next round scores go in the milestone table only, not as chart lines.
        milestones = ([(s, l) for s, l, _c in
                       _eci_next_milestones(max(m['eci_score'] for m in s_fr))]
                      if entity_a == "US best" else None)
        return _render_eci_tab(
            s_all, s_fr, s_names, "eci",
            f"{_a_name} ECI Projection", [],
            extra_table_milestones=milestones,
            named_break=_ECI_DEFAULT_BREAKS.get(entity_a))

    # Comparison view: project the subject (B), overlay the benchmark (A) trend.
    bench_all, bench_fr, bench_names = _eci_entity_data(entity_a)
    subj_all, subj_fr, subj_names = _eci_entity_data(entity_b)
    if len(subj_fr) < 2:
        st.warning(f"Not enough {_b_name} models on the ECI frontier to project.")
        return
    if len(bench_fr) < 2:
        st.warning(f"Not enough {_a_name} models to draw a comparison trend.")
        _render_eci_tab(subj_all, subj_fr, subj_names, "eci",
                        f"{_b_name} ECI Projection", [])
        return None

    # Benchmark's best model → milestone line + labeled dot at its release date.
    bench_best = max(bench_fr, key=lambda m: m['eci_score'])
    subj_current = max(subj_fr, key=lambda m: m['eci_score'])
    # The benchmark model nearest the subject's current best marks where the
    # benchmark passed the level the subject sits at today. Only meaningful when
    # the benchmark actually reached that level (it leads); if the subject leads,
    # there's no such crossing, so omit the marker.
    bench_match = None
    if bench_best['eci_score'] >= subj_current['eci_score']:
        bench_match = min(
            bench_fr, key=lambda m: abs(m['eci_score'] - subj_current['eci_score']))
    return _render_eci_tab(
        subj_all, subj_fr, subj_names, "eci",
        f"{_b_name} ECI Projection",
        [(bench_best['eci_score'], f"{_a_name} best {bench_best['eci_score']:.1f}", '#8e44ad')],
        overlay_frontier=bench_fr,
        overlay_label=f"{_a_name} trend",
        overlay_name=_a_name,
        us_best_marker={
            'date': bench_best['date'],
            'score': bench_best['eci_score'],
            'name': bench_best['display_name'],
        },
        us_match_marker=None if bench_match is None else {
            'date': bench_match['date'],
            'score': bench_match['eci_score'],
            'name': bench_match['display_name'],
        },
        us_match_label=(None if bench_match is None
                        else f"{_b_name} best {subj_current['eci_score']:.1f}"),
        subject_name=_b_name,
        named_break=_ECI_DEFAULT_BREAKS.get(entity_b),
        overlay_break=_ECI_DEFAULT_BREAKS.get(entity_a),
    )
