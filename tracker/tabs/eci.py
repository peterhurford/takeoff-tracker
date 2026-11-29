"""The ECI tab (`render_eci`)."""

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.config import N_SAMPLES, PROJ_DISCLAIMER
from tracker.fmt import _pc_span, fmt_hrs
from tracker.stats import _lognormal_from_ci, _split_from_ci, fit_line, superexp_trajectory
from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.widgets import (
    _card_targets, _default_view_end, _end_year_options, _proj_end, _reset_on_as_of_change,
    _ss_number_input,
)
from tracker.today_forward import _add_today_vline, _tf
from tracker.backtest import _add_backtest_traces, _backtest_stats, _backtest_summary, _bt_color_for
from tracker.models.eci import (
    _eci_default_break_idx, _ECI_DEFAULT_BREAKS, _eci_edge_label_groups, _eci_entity_data,
    _ECI_ENTITY_FOR_SLUG, _ECI_ENTITY_OPTIONS, _eci_entity_short, _ECI_ENTITY_SLUG,
    _ECI_INTERNAL_ON, _eci_label_positions, _eci_leader_first, _eci_next_milestones,
    _ECI_NONE_LABEL, _eci_order_entities, _ECI_PPY_HELP, _eci_same_frontier,
    _eci_snapshot_lag_days, _eci_tab_defaults, _eci_tab_reset_keys, _ECI_TRAINED_ON,
    _eci_yearly_gain_range, _rl_model_days, _rl_snapshot_rows,
)
from tracker.models.eci_metr import _eci_metr_hover, _eci_to_metr_p50_min
from tracker.models.china import _eci_months_behind
from tracker.tabs.eci_gap import _render_eci_gap_history, _render_eci_leaderboard


def _render_eci_tab(tab_all, tab_frontier_all, tab_frontier_names, p,
                    sidebar_header, milestone_list,
                    overlay_frontier=None, overlay_label=None,
                    extra_table_milestones=None, us_best_marker=None,
                    us_match_marker=None, us_match_label=None,
                    overlay_name="US", subject_name=None, named_break=None,
                    overlay_break=None):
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

    # ── ECI Sidebar controls ─────────────────────────────────────────────
    with st.sidebar:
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

        eci_custom_dpp_lo = eci_custom_dpp_hi = None
        eci_custom_pos_lo = eci_custom_pos_hi = None
        eci_custom_dpp_dist = "Lognormal"
        eci_custom_pos_dist = "Lognormal"
        eci_piecewise_n_segments = 1
        eci_piecewise_breakpoints = []
        _eci_is_linear = eci_proj_basis in ("Linear", "Piecewise linear")
        if eci_proj_basis == "Piecewise linear":
            eci_piecewise_n_segments = 2

        # Pre-compute OLS PPY for data-driven defaults
        _eci_pre_fr = [m for m in tab_all if m['is_frontier']][:eci_proj_as_of_idx + 1]
        _eci_pre_base = _eci_pre_fr[0]['date'] if _eci_pre_fr else tab_frontier_all[0]['date']
        _eci_pre_days = np.array([(m['date'] - _eci_pre_base).days for m in _eci_pre_fr], dtype=float)
        _eci_pre_scores = np.array([m['eci_score'] for m in _eci_pre_fr])
        _eci_pre_params = fit_line(_eci_pre_days, _eci_pre_scores) if len(_eci_pre_fr) >= 2 else np.array([0, 0.046])
        _eci_pre_ppy = round(_eci_pre_params[1] * 365.25, 1) if _eci_pre_params[1] > 0 else 16.9

        if _eci_is_linear:
            with st.expander("Advanced options"):
                st.button("Reset to defaults", key=f"reset_{p}_linear",
                          on_click=lambda: st.session_state.update({f"_reset_{p}": True}))

                # Segments & breakpoints only for Piecewise linear
                _eci_bp_names = [m['display_name'] for m in tab_frontier_all[:eci_proj_as_of_idx + 1]]
                if eci_proj_basis == "Piecewise linear":
                    _eci_seg_options = [1, 2, 3] if len(_eci_bp_names) >= 5 else [1, 2]
                    if eci_piecewise_n_segments not in _eci_seg_options:
                        eci_piecewise_n_segments = _eci_seg_options[-1]
                    # Ensure session state defaults to 2 for Piecewise
                    if st.session_state.get(f"{p}_piecewise_n_seg", 1) < 2:
                        st.session_state[f"{p}_piecewise_n_seg"] = 2
                    eci_piecewise_n_segments = st.radio(
                        "Segments", _eci_seg_options,
                        horizontal=True, key=f"{p}_piecewise_n_seg")
                else:
                    # Plain Linear: force 1 segment, clear stale session state
                    eci_piecewise_n_segments = 1
                    st.session_state.pop(f"{p}_piecewise_n_seg", None)
                if eci_piecewise_n_segments >= 2:
                    _eci_bp1_idx = max(1, _eci_default_break_idx(
                        tab_frontier_all[:eci_proj_as_of_idx + 1], named_break))
                    eci_bp1_name = st.selectbox(
                        "Breakpoint", _eci_bp_names[1:],
                        index=max(0, _eci_bp1_idx - 1), key=f"{p}_bp1_select")
                    eci_piecewise_breakpoints.append(eci_bp1_name)
                if eci_piecewise_n_segments >= 3:
                    _eci_bp1_pos = _eci_bp_names.index(eci_bp1_name)
                    _eci_remaining = _eci_bp_names[_eci_bp1_pos + 1:]
                    eci_bp2_name = st.selectbox(
                        "Breakpoint 2", _eci_remaining[:-1],
                        index=len(_eci_remaining[:-1]) // 2, key=f"{p}_bp2_select")
                    eci_piecewise_breakpoints.append(eci_bp2_name)

                # Compute PPY defaults from the actual last segment
                if eci_piecewise_n_segments >= 2 and eci_piecewise_breakpoints:
                    _eci_last_bp_idx = _eci_bp_names.index(eci_piecewise_breakpoints[-1]) if eci_piecewise_breakpoints[-1] in _eci_bp_names else 0
                    _eci_pw_seg_days = _eci_pre_days[_eci_last_bp_idx:]
                    _eci_pw_seg_scores = _eci_pre_scores[_eci_last_bp_idx:]
                    if len(_eci_pw_seg_days) >= 2:
                        _eci_pw_seg_params = fit_line(_eci_pw_seg_days, _eci_pw_seg_scores)
                        _eci_pw_seg_ppy = round(_eci_pw_seg_params[1] * 365.25, 1) if _eci_pw_seg_params[1] > 0 else _eci_pre_ppy
                    else:
                        _eci_pw_seg_ppy = _eci_pre_ppy
                    _eci_default_ppy_lo = round(_eci_pw_seg_ppy / 2, 1)
                    _eci_default_ppy_hi = round(_eci_pw_seg_ppy * 2, 1)
                elif (_eci_gains := _eci_yearly_gain_range(_eci_pre_fr)) is not None:
                    _eci_default_ppy_lo, _eci_default_ppy_hi = _eci_gains
                else:
                    _eci_default_ppy_lo = round(_eci_pre_ppy / 2, 1)
                    _eci_default_ppy_hi = round(_eci_pre_ppy * 2, 1)

                # Auto-update PPY CIs when segment config changes
                _eci_seg_config = (eci_piecewise_n_segments, tuple(eci_piecewise_breakpoints))
                _eci_last_seg = st.session_state.get(f"_{p}_seg_config")
                st.session_state[f"_{p}_seg_config"] = _eci_seg_config
                if _eci_last_seg is not None and _eci_last_seg != _eci_seg_config:
                    st.session_state.pop(f"{p}_custom_ppy_lo", None)
                    st.session_state.pop(f"{p}_custom_ppy_hi", None)

                _eci_ppy_lo_col, _eci_ppy_hi_col = st.columns(2)
                eci_custom_ppy_lo = _ss_number_input(_eci_ppy_lo_col,
                    "+Pts/Yr CI low", f"{p}_custom_ppy_lo", _eci_default_ppy_lo,
                    min_value=0.5, max_value=365.0, step=0.5, help=_ECI_PPY_HELP)
                eci_custom_ppy_hi = _ss_number_input(_eci_ppy_hi_col,
                    "+Pts/Yr CI high", f"{p}_custom_ppy_hi", _eci_default_ppy_hi,
                    min_value=0.5, max_value=365.0, step=0.5, help=_ECI_PPY_HELP)
                if eci_custom_ppy_lo > eci_custom_ppy_hi:
                    st.error("+Pts/Yr CI low must be ≤ +Pts/Yr CI high.")
                    st.stop()
                eci_custom_dpp_lo = 365.25 / eci_custom_ppy_hi  # high PPY = low DPP (fast)
                eci_custom_dpp_hi = 365.25 / eci_custom_ppy_lo  # low PPY = high DPP (slow)

                # Position CI: fitted score +/- 2
                _eci_cur = tab_frontier_all[eci_proj_as_of_idx]
                _eci_def_score = _eci_cur['eci_score']
                _eci_pos_lo_col, _eci_pos_hi_col = st.columns(2)
                eci_custom_pos_lo = _ss_number_input(_eci_pos_lo_col,
                    "Pos CI low (ECI)", f"{p}_custom_pos_lo", round(_eci_def_score - 2, 1),
                    step=0.5)
                eci_custom_pos_hi = _ss_number_input(_eci_pos_hi_col,
                    "Pos CI high (ECI)", f"{p}_custom_pos_hi", round(_eci_def_score + 2, 1),
                    step=0.5)

                eci_custom_dpp_dist = st.radio(
                    "Trend distribution", ["Normal", "Lognormal", "Log-log"],
                    horizontal=True, key=f"{p}_custom_dpp_dist",
                    help="Normal: symmetric. Lognormal: symmetric in log-space. "
                         "Log-log: fat right tail.")
                eci_custom_pos_dist = st.radio(
                    "Position distribution", ["Normal", "Lognormal"],
                    horizontal=True, key=f"{p}_custom_pos_dist",
                    help="Normal: symmetric. Lognormal: symmetric in log-space.")

        # --- Superexponential controls ---
        eci_superexp_halflife = None
        eci_superexp_dpp_ci_lo = eci_superexp_dpp_ci_hi = None
        eci_superexp_pos_lo = eci_superexp_pos_hi = None
        eci_superexp_dpp_floor = 10
        eci_is_superexp = False
        if eci_proj_basis == "Superexponential":
            eci_is_superexp = True
            # Pre-compute superexp fit at default halflife to get implied PPY for CI defaults
            _eci_pre_se_halflife = 365
            _eci_pre_se_z = 2 ** (_eci_pre_days / _eci_pre_se_halflife)
            _eci_pre_se_X = np.column_stack([np.ones_like(_eci_pre_se_z), _eci_pre_se_z])
            (_eci_pre_se_A, _eci_pre_se_K), *_ = np.linalg.lstsq(_eci_pre_se_X, _eci_pre_scores, rcond=None)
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
                eci_superexp_halflife = _ss_number_input(st,
                    "Rate half-life (days)", f"{p}_superexp_halflife", 365,
                    min_value=30, max_value=5000, step=30,
                    help="How quickly rate grows. Lower = faster.")
                eci_superexp_ppy_ceiling = _ss_number_input(st,
                    "Max +Pts/Yr ceiling", f"{p}_superexp_ppy_ceiling", 37.0,
                    min_value=1.0, max_value=365.0, step=1.0,
                    help="Rate can't exceed this. Prevents runaway projections.")
                eci_superexp_dpp_floor = 365.25 / eci_superexp_ppy_ceiling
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
                eci_superexp_dpp_ci_lo = 365.25 / eci_superexp_ppy_ci_hi  # high PPY = low DPP
                eci_superexp_dpp_ci_hi = 365.25 / eci_superexp_ppy_ci_lo  # low PPY = high DPP
                _eci_cur = tab_frontier_all[eci_proj_as_of_idx]
                _eci_def_score = _eci_cur['eci_score']
                _eci_se_pos1, _eci_se_pos2 = st.columns(2)
                eci_superexp_pos_lo = _ss_number_input(_eci_se_pos1,
                    "Pos CI low (ECI)", f"{p}_superexp_pos_lo", round(_eci_def_score - 2, 1),
                    step=0.5)
                eci_superexp_pos_hi = _ss_number_input(_eci_se_pos2,
                    "Pos CI high (ECI)", f"{p}_superexp_pos_hi", round(_eci_def_score + 2, 1),
                    step=0.5)

        st.markdown("---")
        eci_show_milestones = st.toggle("Milestones", key=f"{p}_milestones")
        eci_show_labels = st.toggle("Labels", key=f"{p}_labels")
        eci_metr_proj = st.toggle("ECI→METR projections", key=f"{p}_eci_metr_proj")

        st.markdown("---")
        with st.expander("Projection range"):
            st.selectbox(
                "Project as of",
                tab_frontier_names,
                index=tab_frontier_names.index(eci_proj_as_of_name),
                key=f"_{p}_proj_as_of",
                help="Backtest: project from an earlier model's vantage point.",
            )
            _eci_end_year = st.radio(
                "Project through", _end_year_options(),
                horizontal=True, key=f"{p}_end_year")

    # ── Build data arrays ────────────────────────────────────────────────────
    eci_frontier_used = tab_frontier_all[:eci_proj_as_of_idx + 1]

    base_date = tab_frontier_all[0]['date']
    days_all_eci = np.array([(m['date'] - base_date).days for m in tab_frontier_all], dtype=float)
    scores_all_eci = np.array([m['eci_score'] for m in tab_frontier_all])

    _eci_fit_start = 0
    _eci_fit_end = eci_proj_as_of_idx + 1
    eci_frontier_used = tab_frontier_all[_eci_fit_start:_eci_fit_end]
    days_used = days_all_eci[_eci_fit_start:_eci_fit_end]
    scores_used = scores_all_eci[_eci_fit_start:_eci_fit_end]
    n_used = len(eci_frontier_used)

    # DPP = days per point (analogous to doubling time but for linear ECI score)
    # score(t) = intercept + slope * t  =>  dpp = 1/slope

    if eci_proj_basis in ("Linear", "Piecewise linear"):
        if eci_piecewise_n_segments >= 2:
            _eci_bp_names_used = [m['display_name'] for m in eci_frontier_used]
            _eci_seg_break_idxs = []
            for bp_name in eci_piecewise_breakpoints:
                if bp_name in _eci_bp_names_used:
                    _eci_seg_break_idxs.append(_eci_bp_names_used.index(bp_name))
            _eci_last_seg_start = _eci_seg_break_idxs[-1] if _eci_seg_break_idxs else 0
            _eci_last_seg_range = list(range(_eci_last_seg_start, n_used))
            _eci_params = fit_line(days_used[_eci_last_seg_range], scores_used[_eci_last_seg_range])
        else:
            _eci_params = fit_line(days_used, scores_used)

        _eci_current_day = (eci_frontier_used[-1]['date'] - base_date).days
        if eci_piecewise_n_segments >= 2:
            _eci_seg_d = days_used[_eci_last_seg_range]
            _eci_seg_y = scores_used[_eci_last_seg_range]
        else:
            _eci_seg_d = days_used
            _eci_seg_y = scores_used
        _eci_intercept = np.mean(_eci_seg_y - _eci_params[1] * _eci_seg_d)
        _eci_fitted_score = _eci_intercept + _eci_params[1] * _eci_current_day

        _eci_eff_dpp_lo = eci_custom_dpp_lo
        _eci_eff_dpp_hi = eci_custom_dpp_hi

        # The fan's median rate is the fit's, so the projection carries the trend
        # line on without a kink; the CI only sets the spread either side.
        n_eci = N_SAMPLES
        _eci_center_dpp = (1.0 / _eci_params[1] if _eci_params[1] > 0
                           else np.sqrt(_eci_eff_dpp_lo * _eci_eff_dpp_hi))
        _eci_center_dpp = min(max(_eci_center_dpp, _eci_eff_dpp_lo), _eci_eff_dpp_hi)
        eci_proj_dpp = _split_from_ci(_eci_eff_dpp_lo, _eci_eff_dpp_hi, _eci_center_dpp,
                                      n_eci, eci_custom_dpp_dist)

        # Position samples centered on OLS-fitted position
        if eci_custom_pos_dist == "Lognormal":
            _eci_pos_offset = 50  # shift so values are safely positive
            _eci_pos_sigma = (np.log(eci_custom_pos_hi + _eci_pos_offset) - np.log(eci_custom_pos_lo + _eci_pos_offset)) / (2 * 1.282)
            _eci_pos_mu = np.log(_eci_fitted_score + _eci_pos_offset)
            eci_proj_start = np.random.lognormal(_eci_pos_mu, max(_eci_pos_sigma, 0), n_eci) - _eci_pos_offset
        else:
            _eci_pos_sigma = (eci_custom_pos_hi - eci_custom_pos_lo) / (2 * 1.282)
            eci_proj_start = np.random.normal(_eci_fitted_score, max(_eci_pos_sigma, 0), n_eci)

    elif eci_proj_basis == "Superexponential":
        # Fit score = A + K * 2^(d/halflife)
        _eci_se_days = np.array([(m['date'] - base_date).days for m in eci_frontier_used], dtype=float)
        _eci_se_scores = np.array([m['eci_score'] for m in eci_frontier_used])
        _eci_se_z = 2 ** (_eci_se_days / eci_superexp_halflife)
        _eci_se_X = np.column_stack([np.ones_like(_eci_se_z), _eci_se_z])
        (_eci_se_A, _eci_se_K), *_ = np.linalg.lstsq(_eci_se_X, _eci_se_scores, rcond=None)

        _eci_se_current_day = (eci_frontier_used[-1]['date'] - base_date).days
        _eci_se_fitted_score = _eci_se_A + _eci_se_K * 2 ** (_eci_se_current_day / eci_superexp_halflife)

        # Implied DPP at current date
        if _eci_se_K > 0:
            eci_superexp_dpp_fitted = eci_superexp_halflife / (_eci_se_K * np.log(2) * 2 ** (_eci_se_current_day / eci_superexp_halflife))
        else:
            eci_superexp_dpp_fitted = float('inf')

        n_eci = N_SAMPLES
        eci_proj_dpp = _lognormal_from_ci(eci_superexp_dpp_ci_lo, eci_superexp_dpp_ci_hi, n_eci)

        # Position: normal noise centered on fitted trend position
        _eci_se_pos_sigma = (eci_superexp_pos_hi - eci_superexp_pos_lo) / (2 * 1.282)
        eci_proj_start = np.random.normal(_eci_se_fitted_score, max(_eci_se_pos_sigma, 0), n_eci)

    # ── Current SOTA ──────────────────────────────────────────────────────
    eci_current = eci_frontier_used[-1]
    eci_current_score = eci_current['eci_score']

    # ── Build trajectories ────────────────────────────────────────────────
    proj_end_date = _proj_end(_eci_end_year, eci_current['date'])
    proj_n_days = (proj_end_date - eci_current['date']).days + 1
    proj_days_arr = np.arange(0, proj_n_days, 1)
    proj_dates = [eci_current['date'] + timedelta(days=int(d)) for d in proj_days_arr]

    if eci_is_superexp:
        all_trajectories = eci_proj_start[:, None] + superexp_trajectory(
            proj_days_arr, eci_proj_dpp, eci_superexp_halflife, eci_superexp_dpp_floor)
    else:
        all_trajectories = eci_proj_start[:, None] + proj_days_arr[None, :] / eci_proj_dpp[:, None]

    pct5 = np.percentile(all_trajectories, 5, axis=0)
    pct10 = np.percentile(all_trajectories, 10, axis=0)
    pct25 = np.percentile(all_trajectories, 25, axis=0)
    pct50 = np.percentile(all_trajectories, 50, axis=0)
    pct75 = np.percentile(all_trajectories, 75, axis=0)
    pct90 = np.percentile(all_trajectories, 90, axis=0)
    pct95 = np.percentile(all_trajectories, 95, axis=0)

    fig = go.Figure()

    # --- Fan bands ---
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

    # Comparison-trend gap helpers (months the primary entity lags the overlay
    # entity's trend at a given score). Only active when an overlay frontier is
    # supplied. `overlay_name` labels the compared-against entity in hovers.
    _eci_gap_fn = None
    if overlay_frontier is not None and len(overlay_frontier) >= 2:
        # Same gap-in-time metric as the US-China section; share one definition.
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
        if eci_metr_proj:
            out += _eci_metr_hover(score)
        return out

    # --- Trend lines ---
    def _eci_trend_hover(params, d_start, d_end, base_dt):
        """Build hover texts for an OLS trend line on ECI scores."""
        days_range = np.arange(d_start, d_end + 1, 1)
        dates = [base_dt + timedelta(days=int(d)) for d in days_range]
        y_scores = params[0] + params[1] * days_range
        texts = []
        for d, y in zip(dates, y_scores):
            texts.append(f"{d.strftime('%b %d, %Y')}<br>Trend: {y:.1f}{_eci_line_hover(y, d)}")
        return dates, y_scores.tolist(), texts

    if eci_proj_basis in ("Linear", "Piecewise linear"):
        _seg_colors = ['#e74c3c', '#f39c12', '#27ae60']
        if eci_piecewise_n_segments >= 2:
            _eci_bp_names_used = [m['display_name'] for m in eci_frontier_used]
            _eci_break_idxs = []
            for bp_name in eci_piecewise_breakpoints:
                if bp_name in _eci_bp_names_used:
                    _eci_break_idxs.append(_eci_bp_names_used.index(bp_name))
            _eci_seg_bounds = [0] + _eci_break_idxs + [n_used]
            _eci_segments = []
            for si in range(len(_eci_seg_bounds) - 1):
                end = _eci_seg_bounds[si + 1] + 1 if si < len(_eci_seg_bounds) - 2 else _eci_seg_bounds[si + 1]
                _eci_segments.append(list(range(_eci_seg_bounds[si], min(end, n_used))))
            for si, seg_idx in enumerate(_eci_segments):
                if len(seg_idx) < 2:
                    continue
                seg_params = fit_line(days_used[seg_idx], scores_used[seg_idx])
                seg_dpp = 1.0 / seg_params[1] if seg_params[1] > 0 else float('inf')
                is_last = (si == len(_eci_segments) - 1)
                if is_last:
                    # Historical portion: OLS through data points
                    d0 = int(days_used[seg_idx[0]])
                    d_last = int(days_used[seg_idx[-1]])
                    dates_seg, y_seg, hover_seg = _eci_trend_hover(seg_params, d0, d_last, base_date)
                    fig.add_trace(go.Scatter(
                        x=dates_seg, y=y_seg,
                        mode='lines', line=dict(color='#2c3e50', width=2.5),
                        name=f'Segment {si+1} ({365.25/seg_dpp:.1f} pts/yr)',
                        hovertext=hover_seg, hoverinfo='text',
                    ))
                    # Projected portion: user DPP slope from last data point
                    _user_dpp_center = _eci_center_dpp
                    _user_ppy_center = 365.25 / _user_dpp_center
                    _user_slope = 1.0 / _user_dpp_center
                    _ols_val_at_last = seg_params[0] + seg_params[1] * d_last
                    _proj_intercept = _ols_val_at_last - _user_slope * d_last
                    _proj_params = np.array([_proj_intercept, _user_slope])
                    d1 = (proj_end_date - base_date).days
                    dates_proj, y_proj, hover_proj = _eci_trend_hover(_proj_params, d_last, d1, base_date)
                    fig.add_trace(go.Scatter(
                        x=dates_proj, y=y_proj,
                        mode='lines', line=dict(color='#2980b9', width=2.5),
                        name=f'Projection ({_user_ppy_center:.1f} pts/yr, CI {eci_custom_ppy_lo}\u2013{eci_custom_ppy_hi})',
                        hovertext=hover_proj, hoverinfo='text',
                    ))
                else:
                    d0 = int(days_used[seg_idx[0]])
                    d1 = int(days_used[seg_idx[-1]])
                    dates_seg, y_seg, hover_seg = _eci_trend_hover(seg_params, d0, d1, base_date)
                    fig.add_trace(go.Scatter(
                        x=dates_seg, y=y_seg,
                        mode='lines', line=dict(color=_seg_colors[si % len(_seg_colors)], width=2, dash='dash'),
                        name=f'Segment {si+1} ({365.25/seg_dpp:.1f} pts/yr)',
                        hovertext=hover_seg, hoverinfo='text',
                    ))
        else:
            eci_ols_params = fit_line(days_used, scores_used)
            eci_ols_dpp = 1.0 / eci_ols_params[1] if eci_ols_params[1] > 0 else float('inf')
            # Historical portion: OLS through data points
            d0 = int(days_used[0])
            d_last = int(days_used[-1])
            dates_seg, y_seg, hover_seg = _eci_trend_hover(eci_ols_params, d0, d_last, base_date)
            fig.add_trace(go.Scatter(
                x=dates_seg, y=y_seg,
                mode='lines', line=dict(color='#2c3e50', width=2.5),
                name=f'OLS trend ({365.25/eci_ols_dpp:.1f} pts/yr)',
                hovertext=hover_seg, hoverinfo='text',
            ))
            # Projected portion: user DPP slope from last data point
            _user_dpp_center = _eci_center_dpp
            _user_ppy_center = 365.25 / _user_dpp_center
            _user_slope = 1.0 / _user_dpp_center
            _ols_val_at_last = eci_ols_params[0] + eci_ols_params[1] * d_last
            _proj_intercept = _ols_val_at_last - _user_slope * d_last
            _proj_params = np.array([_proj_intercept, _user_slope])
            d1 = (proj_end_date - base_date).days
            dates_proj, y_proj, hover_proj = _eci_trend_hover(_proj_params, d_last, d1, base_date)
            fig.add_trace(go.Scatter(
                x=dates_proj, y=y_proj,
                mode='lines', line=dict(color='#2980b9', width=2.5),
                name=f'Projection ({_user_ppy_center:.1f} pts/yr, CI {eci_custom_ppy_lo}\u2013{eci_custom_ppy_hi})',
                hovertext=hover_proj, hoverinfo='text',
            ))
    elif eci_proj_basis == "Superexponential":
        # Historical portion: fit curve through data
        d_start = int(days_used[0])
        d_last = int(days_used[-1])
        days_hist = np.arange(d_start, d_last + 1, 1)
        y_hist = _eci_se_A + _eci_se_K * 2 ** (days_hist / eci_superexp_halflife)
        dates_hist = [base_date + timedelta(days=int(d)) for d in days_hist]
        hover_hist = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.1f}{_eci_line_hover(y, dt)}" for dt, y in zip(dates_hist, y_hist)]
        fig.add_trace(go.Scatter(
            x=dates_hist, y=y_hist.tolist(),
            mode='lines', line=dict(color='#2c3e50', width=2.5),
            name=f'Superexp fit ({365.25/eci_superexp_dpp_fitted:.1f} pts/yr, HL={eci_superexp_halflife}d)',
            hovertext=hover_hist, hoverinfo='text',
        ))
        # Projected portion: use same formula as trajectories with center DPP
        _eci_user_dpp = np.sqrt(eci_superexp_dpp_ci_lo * eci_superexp_dpp_ci_hi)
        d_end = (proj_end_date - base_date).days
        days_proj = np.arange(0, d_end - d_last + 1, 1)
        y_proj_growth = superexp_trajectory(days_proj, _eci_user_dpp, eci_superexp_halflife, eci_superexp_dpp_floor)
        y_proj = _eci_se_fitted_score + y_proj_growth
        dates_proj = [eci_current['date'] + timedelta(days=int(d)) for d in days_proj]
        hover_proj = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.1f}{_eci_line_hover(y, dt)}" for dt, y in zip(dates_proj, y_proj)]
        fig.add_trace(go.Scatter(
            x=dates_proj, y=y_proj.tolist(),
            mode='lines', line=dict(color='#2980b9', width=2.5),
            name=(f'Projection ({_eci_user_dpp:.0f} days per point, CI '
                  f'{eci_superexp_dpp_ci_lo:.0f}\u2013{eci_superexp_dpp_ci_hi:.0f})'),
            hovertext=hover_proj, hoverinfo='text',
        ))

    # --- Milestone hlines ---
    _edge_labels = []      # (score, text, color) at the right edge, drawn with the layout
    _fr_textpos = _eci_label_positions(tab_frontier_all)
    if eci_show_milestones:
        x_lo = tab_all[0]['date'] - timedelta(days=30)
        x_hi = proj_end_date

        # A reference model also on the subject's frontier (Frontier vs the
        # lab holding it) is named there already.
        _fr_named = ({m['display_name'] for m in tab_frontier_all}
                     if eci_show_labels else set())

        def _add_us_dot(marker, color, textpos='top center'):
            """Draw a labeled dot at a US model, with a dotted line emanating right."""
            fig.add_trace(go.Scatter(
                x=[marker['date'], x_hi], y=[marker['score'], marker['score']],
                mode='lines', line=dict(color=color, width=1.2, dash='dot'),
                hoverinfo='skip', showlegend=False,
            ))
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
                fig.add_trace(go.Scatter(
                    x=[x_lo, x_hi], y=[score_val, score_val],
                    mode='lines', line=dict(color=color, width=1.2, dash='dot'),
                    hoverinfo='skip', showlegend=False,
                ))
            _edge_labels.append((score_val, label, color))
            if _is_us_best:
                # on the side the subject's latest name is not
                _add_us_dot(us_best_marker, color, textpos=(
                    'top left' if _fr_textpos[-1].startswith('bottom') else 'bottom right'))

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
            _pt_today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            _pt_idx = (_pt_today - eci_current['date']).days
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

    # Piecewise: the last segment starts at the last breakpoint's date. The
    # overlay is split at the reference's own default break, and its last
    # segment sets the months-behind rate (returned as `_eci_seg_start`).
    _eci_seg_start = None
    _eci_piecewise = eci_proj_basis == "Piecewise linear" and eci_piecewise_n_segments >= 2
    if _eci_piecewise and overlay_frontier is None:
        _eci_used_names = [m['display_name'] for m in eci_frontier_used]
        _bps = [b for b in eci_piecewise_breakpoints if b in _eci_used_names]
        if _bps:
            _eci_seg_start = eci_frontier_used[_eci_used_names.index(_bps[-1])]['date']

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

    _add_today_vline(fig)

    # --- Backtesting ---
    eci_is_backtesting = eci_proj_as_of_idx < len(tab_frontier_all) - 1
    eci_backtest_results = []
    _eci_bt_lookup = {}
    if eci_is_backtesting:
        _eci_bt_future = tab_frontier_all[eci_proj_as_of_idx + 1:]
        eci_backtest_results = _backtest_stats(
            _eci_bt_future, all_trajectories, eci_current['date'], proj_end_date,
            lambda m: m['eci_score'],
            lambda m: m['display_name'],
        )
        _eci_bt_lookup = {r['name']: r for r in eci_backtest_results}

    # --- Data points ---
    # Non-frontier models: only show those within 10 pts of frontier max to reduce clutter
    _eci_frontier_max = max(m['eci_score'] for m in tab_all if m['is_frontier'])
    _eci_nf_cutoff = _eci_frontier_max - 10
    for m in tab_all:
        if m['is_frontier'] or m['eci_score'] < _eci_nf_cutoff:
            continue
        hover = f"{m['display_name']}<br>{m['date'].strftime('%b %d, %Y')}<br>ECI: {m['eci_score']:.1f}"
        hover += _eci_gap_hover(m['eci_score'], m['date'])
        if eci_metr_proj:
            hover += _eci_metr_hover(m['eci_score'])
        fig.add_trace(go.Scatter(
            x=[m['date']], y=[m['eci_score']],
            mode='markers',
            marker=dict(color='#aaaaaa', size=6, symbol='circle-open',
                        line=dict(color='#bbbbbb', width=1)),
            hovertext=hover, hoverinfo='text', showlegend=False,
        ))

    # Then plot frontier models (the rest are named on hover only)
    for idx_m, m in enumerate(tab_frontier_all):
        is_used = idx_m <= eci_proj_as_of_idx
        is_selected = idx_m == eci_proj_as_of_idx
        hover = f"{m['display_name']}<br>{m['date'].strftime('%b %d, %Y')}<br>ECI: {m['eci_score']:.1f}"
        hover += _eci_gap_hover(m['eci_score'], m['date'])
        if eci_metr_proj:
            hover += _eci_metr_hover(m['eci_score'])
        if m.get('internal'):
            hover += "<br>Internal model: ECI projected from METR's AECI"

        if is_used:
            # Anthropic's internal models (the *Anthropic internal models* toggle)
            # are orange diamonds, METR's colour for them.
            color = '#e74c3c' if is_selected else '#e67e22' if m.get('internal') else '#4F8DFD'
            sym = 'star' if is_selected else 'diamond' if m.get('internal') else 'circle'
            sz = 14 if is_selected else 10
            fig.add_trace(go.Scatter(
                x=[m['date']], y=[m['eci_score']],
                mode='markers' + ('+text' if eci_show_labels else ''),
                marker=dict(color=color, size=sz, symbol=sym,
                            line=dict(color='white', width=1)),
                text=[m['display_name']] if eci_show_labels else None,
                textposition=_fr_textpos[idx_m],
                textfont=dict(size=9, color='#c0392b' if is_selected else '#1a1a2e'),
                hovertext=hover, hoverinfo='text', showlegend=False,
            ))
        else:
            _eci_bt_name = m['display_name']
            if eci_is_backtesting and _eci_bt_name in _eci_bt_lookup:
                r = _eci_bt_lookup[_eci_bt_name]
                _btc = _bt_color_for(r)
                _bt_label = f"{_eci_bt_name} (p{r['percentile']:.0f})"
                fig.add_trace(go.Scatter(
                    x=[m['date']], y=[m['eci_score']],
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
                fig.add_trace(go.Scatter(
                    x=[m['date']], y=[m['eci_score']],
                    mode='markers' + ('+text' if eci_show_labels else ''),
                    marker=dict(color='#aaaaaa', size=10, symbol='circle-open',
                                line=dict(color='#777777', width=2)),
                    text=[m['display_name']] if eci_show_labels else None,
                    textposition=_fr_textpos[idx_m],
                    textfont=dict(size=9, color='#999999'),
                    hovertext=hover, hoverinfo='text', showlegend=False,
                ))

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
    _x_hi = _default_view_end(_eci_end_year, _eci_tab_defaults(p)[f"{p}_end_year"],
                              proj_end_date, eci_current['date'])
    _i_hi = min((_x_hi - eci_current['date']).days, len(pct75) - 1)
    y_max = max(pct75[_i_hi], max(all_scores) + 5,
                min([_milestone_y_max, pct95[_i_hi]])) + 5
    for _y, _text in _eci_edge_label_groups(_edge_labels, (y_max - y_min) / 560 * 13):
        fig.add_annotation(x=1.0, xref='paper', y=_y, text=_text, showarrow=False,
                           xanchor='left', yanchor='middle', align='left',
                           font=dict(size=10))
    yaxis_cfg = dict(
        title="ECI Score",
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
            range=[tab_all[0]['date'] - timedelta(days=30), _x_hi],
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
    cards = st.container()   # the cards are computed after the chart, shown above it
    st.plotly_chart(_tf(fig), width="stretch")
    if eci_is_backtesting and eci_backtest_results:
        _backtest_summary(eci_backtest_results)

    # ── Projections row ───────────────────────────────────────────────────

    eci_start_samples = eci_proj_start
    eci_current_label = eci_current['display_name']

    eoy_targets = [
        ("Projected today", datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)),
    ] + _card_targets()

    def _proj_score_at(elapsed_days, start_scores, dpp_arr, superexp=False, hl=None, floor=None):
        """Project ECI score forward by elapsed_days."""
        if superexp and hl is not None:
            if floor is not None and floor > 0:
                t_cap = np.where(dpp_arr > floor, hl * np.log2(dpp_arr / floor), 0.0)
                se_phase = np.minimum(elapsed_days, t_cap)
                pts_se = (hl / (dpp_arr * np.log(2))) * (2**(se_phase / hl) - 1)
                pts_lin = np.maximum(elapsed_days - t_cap, 0) / floor
                pts = pts_se + pts_lin
            else:
                pts = (hl / (dpp_arr * np.log(2))) * (2**(elapsed_days / hl) - 1)
        else:
            pts = elapsed_days / dpp_arr
        # The frontier is a running max: no reading falls below the measured
        # record, though the trend anchor may draw below it.
        return np.maximum(start_scores + pts, eci_current_score)

    # All columns use the projection model for coherent forecasts
    all_targets = [
        (f"{eci_current_label} ({eci_current['date'].strftime('%b %Y')})", eci_current['date']),
    ] + eoy_targets
    n_all_cols = len(all_targets)
    cols = cards.columns([1.2] + [1] * (n_all_cols - 1))

    def _metr_median_str(eci_score):
        _, p50_lo, p50_hi = _eci_to_metr_p50_min(eci_score)
        return f"METR p50 {fmt_hrs(p50_lo / 60)}\u2013{fmt_hrs(p50_hi / 60)}"

    # When an overlay (US) frontier is supplied, the metric cards show how many
    # months China lags the US trend at that score rather than the raw ECI.
    _gap_trend = _eci_gap_fn

    for col, (label, target_date) in zip(cols, all_targets):
        elapsed = (target_date - eci_current['date']).days
        proj_scores = _proj_score_at(
            elapsed, eci_start_samples, eci_proj_dpp,
            eci_is_superexp, eci_superexp_halflife,
            eci_superexp_dpp_floor if eci_is_superexp else None)
        p10_s, p50_s, p90_s = np.percentile(proj_scores, [10, 50, 90])
        display_s = eci_current_score if elapsed == 0 else p50_s
        with col:
            if _gap_trend is not None:
                # Lower China score => further behind, so p10 gives the larger gap.
                g50 = _gap_trend(display_s, target_date)
                g_lo = _gap_trend(p90_s, target_date)
                g_hi = _gap_trend(p10_s, target_date)
                st.metric(label=label, value=_pc_span(g50))
                st.caption("measured" if elapsed == 0
                           else f"80% CI: {_pc_span(g_lo)} \u2013 {_pc_span(g_hi)}")
            else:
                st.metric(label=label, value=f"{display_s:.1f}")
                st.caption("measured" if elapsed == 0
                           else f"80% CI: {p10_s:.1f} \u2013 {p90_s:.1f}")
            if eci_metr_proj:
                st.markdown(
                    f"<div style='font-size:0.72em; color:#888; margin-top:-0.4em;'>"
                    f"{_metr_median_str(display_s)}</div>",
                    unsafe_allow_html=True,
                )

    # Milestone tables (extra_table_milestones appear only here, not as chart hlines)
    eci_milestone_thresholds = [(s, l) for s, l, _c in milestone_list]
    if extra_table_milestones:
        eci_milestone_thresholds = sorted(
            eci_milestone_thresholds + list(extra_table_milestones),
            key=lambda x: x[0])

    if eci_milestone_thresholds:
        with st.expander("Milestone details"):
            tcol1, tcol2 = st.columns(2)

            with tcol1:
                st.markdown("**Probabilities**")
                rows = []
                for score_threshold, ms_label in eci_milestone_thresholds:
                    row = {"Milestone": ms_label}
                    for eoy_label, target_date in eoy_targets:
                        elapsed = (target_date - eci_current['date']).days
                        proj_scores = _proj_score_at(
                            elapsed, eci_start_samples, eci_proj_dpp,
                            eci_is_superexp, eci_superexp_halflife,
                            eci_superexp_dpp_floor if eci_is_superexp else None)
                        prob = np.mean(proj_scores >= score_threshold) * 100
                        row[eoy_label] = f"{prob:.0f}%"
                    rows.append(row)
                st.table(rows)

            with tcol2:
                st.markdown("**Estimated arrival**")
                arrival_rows = []
                for score_threshold, ms_label in eci_milestone_thresholds:
                    pts_needed = score_threshold - eci_start_samples
                    if eci_is_superexp and eci_superexp_halflife is not None:
                        dpp_floor = eci_superexp_dpp_floor
                        t_cap = np.where(eci_proj_dpp > dpp_floor,
                                         eci_superexp_halflife * np.log2(eci_proj_dpp / dpp_floor), 0.0)
                        pts_at_cap = (eci_superexp_halflife / (eci_proj_dpp * np.log(2))) * (2**(t_cap / eci_superexp_halflife) - 1)
                        # If needed points fit in superexp phase
                        arg = 1 + pts_needed * eci_proj_dpp * np.log(2) / eci_superexp_halflife
                        arg = np.maximum(arg, 1e-10)
                        days_se_only = eci_superexp_halflife * np.log2(arg)
                        # If not, use cap + linear remainder
                        leftover = np.maximum(pts_needed - pts_at_cap, 0)
                        days_with_floor = t_cap + leftover * dpp_floor
                        days_to = np.where(pts_needed <= pts_at_cap, days_se_only, days_with_floor)
                    else:
                        days_to = pts_needed * eci_proj_dpp
                    # Filter out negative/zero days (already past milestone)
                    days_to = np.maximum(days_to, 0)
                    if score_threshold <= eci_current_score:
                        days_to = np.zeros_like(days_to)   # already measured
                    p10_d, p50_d, p90_d = np.percentile(days_to, [10, 50, 90])
                    med_date = eci_current['date'] + timedelta(days=max(p50_d, 0))
                    early_date = eci_current['date'] + timedelta(days=max(p10_d, 0))
                    late_date = eci_current['date'] + timedelta(days=max(p90_d, 0))
                    arrival_rows.append({
                        "Milestone": ms_label,
                        "Median": med_date.strftime('%b %Y'),
                        "80% CI": f"{early_date.strftime('%b %Y')} \u2013 {late_date.strftime('%b %Y')}",
                    })
                st.table(arrival_rows)

    _fn_caption(
        "ECI = Epoch Capabilities Index. +Pts/Yr = ECI points gained per year. "
        "These are projections, not forecasts.",
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))
    return proj_dates, all_trajectories, _eci_seg_start


def render_eci():
    # Two dropdowns. The first is the benchmark/reference (default "US best");
    # the second is the subject projected against it (default none). With no
    # second entity, the benchmark itself is projected as a plain single view.
    # So [US, blank] = US frontier; [US, China] = China projected vs the US
    # trend (the old China view), reading naturally left-to-right.
    # Deep-link via ?a= (benchmark) / ?b= (subject); omit at the defaults.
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
            "Anthropic internal models", key="eci_internal",
            on_change=_eci_order_entities,
            help="Adds Anthropic's internal models (Mythos Preview, Model 2-4 and "
                 "their early versions) from METR's October 2026 assessment, at "
                 "projected ECI scores: METR's AECI less Claude's AECI-minus-ECI "
                 "gap at that date. Dated when METR dates them, at first internal "
                 "use, not at a public release. "
                 "China has no internal models in the data, and none are left out: "
                 "Chinese labs mostly ship open weights within weeks of a run "
                 "ending (the 21-day China lag), so US internal against China "
                 "released is close to like for like.")
        st.session_state.setdefault("eci_trained", _eci_tab_defaults("eci")["eci_trained"])
        trained = st.toggle(
            "Date at training finish", key="eci_trained",
            help="Dates every model when its training finished rather than at "
                 "release, so public models line up with the internal ones: "
                 "METR's estimated finish for Anthropic's models (Fable 5.2 is "
                 f"Model 3 Early, {_rl_model_days('Model 3 Early')} days before "
                 "release), other US releases "
                 f"less the median Anthropic snapshot lag ({_eci_snapshot_lag_days():.0f} "
                 "days), Chinese releases less China's lag. That US lag is "
                 "measured on Claude models only, and only in part: internal "
                 "availability to release is METR's dates (median "
                 f"{np.median([(r['released'] - r['available']).days for r in _rl_snapshot_rows() if not r['internal_first']]):.0f} "
                 "days); training finish to availability is an assumed ~14. "
                 "For other labs the one check is GPT-5.5 (pretraining done "
                 "~Mar 24, 2026, released Apr 23: under 30 days). A longer "
                 "hold at OpenAI or Google would pull their models earlier "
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
