"""The Employment tab (`render_employment`)."""

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.config import N_SAMPLES, PROJ_DISCLAIMER
from tracker.fmt import _fmt_jobs
from tracker.stats import (
    _inv_logit, _log_lognormal_from_ci, _logit, _lognormal_from_ci, _normal_from_ci, fit_line,
    superexp_trajectory,
)
from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.widgets import (
    _arrival_row, _card_targets, _default_end_year, _end_year_options, _proj_end,
    _ss_number_input,
)
from tracker.today_forward import _add_today_vline
from tracker.data.rli import _rli_start_draws, _rli_start_interval


# The start is drawn around the fitted trend today; the two inputs set only
# its 80% width in log-odds.
_EMP_POS_HELP = ("Sets how uncertain today's RLI level is: the gap between low and high "
                 "is the 80% width, in log-odds, of the starting point. The draw is "
                 "centered on the fitted trend today, not on these two values.")
_EMP_START_HELP = ("Where the RLI frontier stands at its newest record, 80% range; the "
                   "starting level is drawn across it, as the RLI tab's linear fits "
                   "start. Default: the newest record averaged with the one before "
                   "carried on the trend, widened by how far releases scatter around it.")

_EMP_RESET_KEYS = [
    "emp_custom_dt_lo", "emp_custom_dt_hi",
    "emp_custom_pos_lo", "emp_custom_pos_hi",
    "emp_piecewise_n_seg", "emp_bp1_select", "emp_bp2_select",
    "emp_custom_dt_dist", "emp_custom_pos_dist",
    "emp_superexp_halflife",
    "emp_superexp_dt_floor", "emp_superexp_dt_ci_lo",
    "emp_superexp_dt_ci_hi", "emp_superexp_pos_lo",
    "emp_superexp_pos_hi",
    "emp_proj_basis",
    "_emp_proj_as_of", "emp_end_year",
    "_emp_seg_config",
    "emp_rli_coverage", "emp_supervision_overhead",
    "emp_remote_digital_share", "emp_base_unemployment",
    "emp_jevons_recovery",
    "emp_base_unemp_lo", "emp_base_unemp_hi",
    "emp_jevons_lo", "emp_jevons_hi",
    "emp_adoption_lag", "emp_lag_lo", "emp_lag_hi",
    "emp_display_mode", "emp_labor_force",
    "emp_breakdown_date",
]

_EMP_DEFAULTS = {
    "emp_proj_basis": "Linear (logit)",
    "emp_piecewise_n_seg": 1,
    "emp_custom_dt_dist": "Lognormal",
    "emp_custom_pos_dist": "Normal",
    "emp_end_year": min(_default_end_year([m['date'] for m in datasets.rli_frontier_all()]) + 1,
                        _end_year_options()[-1]),
    "emp_rli_coverage": 70.0,
    "emp_supervision_overhead": 10.0,
    "emp_remote_digital_share": 38.0,
    "emp_base_unemployment": 4.0,
    "emp_jevons_recovery": 30.0,
    "emp_base_unemp_lo": 2.5,
    "emp_base_unemp_hi": 5.5,
    "emp_jevons_lo": 15.0,
    "emp_jevons_hi": 45.0,
    "emp_adoption_lag": 365.0,
    "emp_lag_lo": 180.0,
    "emp_lag_hi": 730.0,
    "emp_display_mode": "Unemployment Rate (%)",
    "emp_labor_force": 167.0,
}

_EMP_TODAY_HELP = ("Today's figure is the model's implied displacement from "
                   "today's RLI score and the sliders, not a measured one.")


def render_employment():
    if st.session_state.pop("_reset_emp", False):
        for k in _EMP_RESET_KEYS:
            st.session_state.pop(k, None)
        st.session_state.update(_EMP_DEFAULTS)
        st.rerun()

    for k, v in _EMP_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ── Sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Employment Model")

        emp_proj_as_of_name = st.session_state.get('_emp_proj_as_of', datasets.rli_frontier_names()[-1])
        if emp_proj_as_of_name not in datasets.rli_frontier_names():
            emp_proj_as_of_name = datasets.rli_frontier_names()[-1]
        emp_proj_as_of_idx = datasets.rli_frontier_names().index(emp_proj_as_of_name)

        # --- RLI Projection basis ---
        st.subheader("RLI Projection")
        emp_basis_options = ["Linear (logit)", "Piecewise linear (logit)", "Superexponential (logit)"]
        emp_proj_basis = st.radio("Projection basis", emp_basis_options, key="emp_proj_basis",
                                  help="Controls how the RLI score is projected forward.")

        emp_custom_dt_lo = emp_custom_dt_hi = None
        emp_custom_pos_lo = emp_custom_pos_hi = None
        emp_custom_dt_dist = "Lognormal"
        emp_custom_pos_dist = "Normal"
        emp_piecewise_n_segments = 1
        emp_piecewise_breakpoints = []
        _emp_is_linear = emp_proj_basis in ("Linear (logit)", "Piecewise linear (logit)")
        if emp_proj_basis == "Piecewise linear (logit)":
            emp_piecewise_n_segments = 2

        # Pre-compute OLS DT for defaults
        _emp_pre_fr = datasets.rli_frontier_all()[:emp_proj_as_of_idx + 1]
        _emp_pre_base = datasets.rli_frontier_all()[0]['date']
        _emp_pre_days = np.array([(m['date'] - _emp_pre_base).days for m in _emp_pre_fr], dtype=float)
        _emp_pre_logit = _logit(np.array([m['rli_score'] / 100 for m in _emp_pre_fr]))
        _emp_pre_params = fit_line(_emp_pre_days, _emp_pre_logit) if len(_emp_pre_fr) >= 2 else np.array([0, 0.007])
        _emp_pre_dt = round(np.log(2) / _emp_pre_params[1]) if _emp_pre_params[1] > 0 else 100

        if _emp_is_linear:
            with st.expander("RLI advanced options"):
                st.button("Reset to defaults", key="reset_emp_linear",
                          on_click=lambda: st.session_state.update(_reset_emp=True))

                _emp_bp_names = [m['name'] for m in datasets.rli_frontier_all()[:emp_proj_as_of_idx + 1]]
                if emp_proj_basis == "Piecewise linear (logit)":
                    _emp_seg_options = [1, 2, 3] if len(_emp_bp_names) >= 5 else [1, 2]
                    if st.session_state.get("emp_piecewise_n_seg", 1) < 2:
                        st.session_state["emp_piecewise_n_seg"] = 2
                    emp_piecewise_n_segments = st.radio(
                        "Segments", _emp_seg_options,
                        horizontal=True, key="emp_piecewise_n_seg")
                else:
                    emp_piecewise_n_segments = 1
                    st.session_state.pop("emp_piecewise_n_seg", None)
                if emp_piecewise_n_segments >= 2:
                    _emp_default_bp1 = _emp_bp_names[len(_emp_bp_names) // 2]
                    _emp_bp1_idx = _emp_bp_names.index(_emp_default_bp1) if _emp_default_bp1 in _emp_bp_names else len(_emp_bp_names) // 2
                    emp_bp1_name = st.selectbox(
                        "Breakpoint", _emp_bp_names[1:],
                        index=max(0, _emp_bp1_idx - 1), key="emp_bp1_select")
                    emp_piecewise_breakpoints.append(emp_bp1_name)
                if emp_piecewise_n_segments >= 3:
                    _emp_bp1_pos = _emp_bp_names.index(emp_bp1_name)
                    _emp_remaining = _emp_bp_names[_emp_bp1_pos + 1:]
                    emp_bp2_name = st.selectbox(
                        "Breakpoint 2", _emp_remaining[:-1],
                        index=len(_emp_remaining[:-1]) // 2, key="emp_bp2_select")
                    emp_piecewise_breakpoints.append(emp_bp2_name)

                # DT defaults from last segment
                if emp_piecewise_n_segments >= 2 and emp_piecewise_breakpoints:
                    _emp_last_bp_idx = _emp_bp_names.index(emp_piecewise_breakpoints[-1]) if emp_piecewise_breakpoints[-1] in _emp_bp_names else 0
                    _emp_pw_seg_days = _emp_pre_days[_emp_last_bp_idx:]
                    _emp_pw_seg_logit = _emp_pre_logit[_emp_last_bp_idx:]
                    if len(_emp_pw_seg_days) >= 2:
                        _emp_pw_seg_params = fit_line(_emp_pw_seg_days, _emp_pw_seg_logit)
                        _emp_pw_seg_dt = round(np.log(2) / _emp_pw_seg_params[1]) if _emp_pw_seg_params[1] > 0 else _emp_pre_dt
                    else:
                        _emp_pw_seg_dt = _emp_pre_dt
                    _emp_default_dt_lo = float(round(max(5.0, _emp_pw_seg_dt / 2), 0))
                    _emp_default_dt_hi = float(round(_emp_pw_seg_dt * 2, 0))
                else:
                    _emp_default_dt_lo = float(round(max(5.0, _emp_pre_dt / 2), 0))
                    _emp_default_dt_hi = float(round(_emp_pre_dt * 2, 0))

                # Auto-update DT CIs when segment config changes
                _emp_seg_config = (emp_piecewise_n_segments, tuple(emp_piecewise_breakpoints))
                if st.session_state.get("_emp_seg_config") != _emp_seg_config:
                    st.session_state["_emp_seg_config"] = _emp_seg_config
                    st.session_state.pop("emp_custom_dt_lo", None)
                    st.session_state.pop("emp_custom_dt_hi", None)

                _emp_dt_lo_col, _emp_dt_hi_col = st.columns(2)
                emp_custom_dt_lo = _ss_number_input(_emp_dt_lo_col,
                    "Odds 2× time CI low (days)", "emp_custom_dt_lo", _emp_default_dt_lo,
                    min_value=5.0, max_value=2000.0, step=5.0)
                emp_custom_dt_hi = _ss_number_input(_emp_dt_hi_col,
                    "Odds 2× time CI high (days)", "emp_custom_dt_hi", _emp_default_dt_hi,
                    min_value=5.0, max_value=5000.0, step=5.0)
                if emp_custom_dt_lo > emp_custom_dt_hi:
                    st.error("Odds 2× time CI low must be ≤ CI high.")
                    st.stop()

                _emp_def_lo, _emp_def_hi = _rli_start_interval(_emp_pre_fr, _emp_pre_params[1])
                _emp_pos_lo_col, _emp_pos_hi_col = st.columns(2)
                emp_custom_pos_lo = _ss_number_input(_emp_pos_lo_col,
                    "Start CI low (%)", "emp_custom_pos_lo",
                    round(max(100 * _inv_logit(_emp_def_lo), 0.1), 2),
                    min_value=0.01, max_value=99.9, step=0.1, help=_EMP_START_HELP)
                emp_custom_pos_hi = _ss_number_input(_emp_pos_hi_col,
                    "Start CI high (%)", "emp_custom_pos_hi",
                    round(100 * _inv_logit(_emp_def_hi), 2),
                    min_value=0.01, max_value=99.9, step=0.1, help=_EMP_START_HELP)

                emp_custom_dt_dist = st.radio(
                    "Trend distribution", ["Normal", "Lognormal", "Log-log"],
                    horizontal=True, key="emp_custom_dt_dist")
                emp_custom_pos_dist = st.radio(
                    "Position distribution", ["Normal", "Lognormal"],
                    horizontal=True, key="emp_custom_pos_dist")

        # --- Superexponential controls ---
        emp_superexp_halflife = None
        emp_superexp_dt_ci_lo = emp_superexp_dt_ci_hi = None
        emp_superexp_pos_lo = emp_superexp_pos_hi = None
        emp_superexp_dt_floor = 10
        emp_is_superexp = False
        if emp_proj_basis == "Superexponential (logit)":
            emp_is_superexp = True
            _emp_pre_se_halflife = 365
            _emp_pre_se_z = 2 ** (_emp_pre_days / _emp_pre_se_halflife)
            _emp_pre_se_X = np.column_stack([np.ones_like(_emp_pre_se_z), _emp_pre_se_z])
            (_emp_pre_se_A, _emp_pre_se_K), *_ = np.linalg.lstsq(_emp_pre_se_X, _emp_pre_logit, rcond=None)
            _emp_pre_se_d_last = _emp_pre_days[-1]
            if _emp_pre_se_K > 0:
                _emp_pre_se_logit_slope = _emp_pre_se_K * np.log(2) * 2 ** (_emp_pre_se_d_last / _emp_pre_se_halflife) / _emp_pre_se_halflife
                _emp_pre_se_dt = round(np.log(2) / _emp_pre_se_logit_slope, 0)
            else:
                _emp_pre_se_dt = _emp_pre_dt
            _emp_default_se_dt_lo = float(round(max(5.0, _emp_pre_se_dt / 2), 0))
            _emp_default_se_dt_hi = float(round(_emp_pre_se_dt * 2, 0))

            with st.expander("RLI advanced options"):
                st.button("Reset to defaults", key="reset_emp_superexp",
                          on_click=lambda: st.session_state.update(_reset_emp=True))
                emp_superexp_halflife = _ss_number_input(st,
                    "Rate half-life (days)", "emp_superexp_halflife", 365,
                    min_value=30, max_value=5000, step=30)
                emp_superexp_dt_floor = _ss_number_input(st,
                    "Min odds 2× time (days)", "emp_superexp_dt_floor", 15.0,
                    min_value=1.0, max_value=500.0, step=1.0)
                _emp_se_ci1, _emp_se_ci2 = st.columns(2)
                emp_superexp_dt_ci_lo = _ss_number_input(_emp_se_ci1,
                    "Odds 2× CI low (days)", "emp_superexp_dt_ci_lo", _emp_default_se_dt_lo,
                    min_value=5.0, max_value=2000.0, step=5.0)
                emp_superexp_dt_ci_hi = _ss_number_input(_emp_se_ci2,
                    "Odds 2× CI high (days)", "emp_superexp_dt_ci_hi", _emp_default_se_dt_hi,
                    min_value=5.0, max_value=5000.0, step=5.0)
                if emp_superexp_dt_ci_lo > emp_superexp_dt_ci_hi:
                    st.error("Odds 2× CI low must be ≤ CI high.")
                    st.stop()
                _emp_cur = datasets.rli_frontier_all()[emp_proj_as_of_idx]
                _emp_def_score = _emp_cur['rli_score']
                _emp_se_pos1, _emp_se_pos2 = st.columns(2)
                emp_superexp_pos_lo = _ss_number_input(_emp_se_pos1,
                    "Start spread low (%)", "emp_superexp_pos_lo", round(max(_emp_def_score - 1.0, 0.1), 2),
                    min_value=0.01, max_value=99.9, step=0.1, help=_EMP_POS_HELP)
                emp_superexp_pos_hi = _ss_number_input(_emp_se_pos2,
                    "Start spread high (%)", "emp_superexp_pos_hi", round(_emp_def_score + 1.0, 2),
                    min_value=0.01, max_value=99.9, step=0.1, help=_EMP_POS_HELP)

        # --- Economic model parameters ---
        st.markdown("---")
        st.subheader("Economic Model")
        st.button("Reset to defaults", key="reset_emp_all",
                  on_click=lambda: st.session_state.update(_reset_emp=True))
        emp_rli_coverage = st.slider("RLI Coverage of Remote/Digital Work (%)",
                                      0.0, 100.0, key="emp_rli_coverage",
                                      help="Percent of remote/digital task-hours the RLI benchmark represents.")
        emp_supervision = st.slider("AI Supervision Overhead (%)",
                                     0.0, 50.0, key="emp_supervision_overhead",
                                     help="New overhead for human QA/supervision of AI outputs.")
        emp_remote_share = st.slider("Remote/Digital Share of US Jobs (%)",
                                      0.0, 100.0, key="emp_remote_digital_share",
                                      help="Percent of all US jobs that are remote/digital.")
        emp_base_unemp = st.slider("Base Unemployment Rate (%)",
                                    0.0, 15.0, key="emp_base_unemployment",
                                    help="Baseline unemployment rate before AI displacement.")
        emp_jevons = st.slider("Jevons/Reallocation Recovery (%)",
                                0.0, 100.0, key="emp_jevons_recovery",
                                help="How much displacement gets absorbed by Jevons paradox & reallocation.")
        emp_lag_days = st.slider("Adoption Lag (days)",
                                  0.0, 1460.0, key="emp_adoption_lag", step=30.0,
                                  help="Delay between AI capability and labor market impact. Default ~1 year.")

        st.markdown("---")
        st.subheader("Display")
        emp_display_mode = st.radio("Show as", ["Unemployment Rate (%)", "Jobs Lost Above Baseline"],
                                     horizontal=True, key="emp_display_mode")
        if emp_display_mode == "Jobs Lost Above Baseline":
            emp_labor_force = _ss_number_input(st,
                "US Labor Force (millions)", "emp_labor_force", 167.0,
                min_value=50.0, max_value=500.0, step=1.0,
                help="US civilian labor force size in millions.")
        else:
            emp_labor_force = st.session_state.get("emp_labor_force", 167.0)

        with st.expander("Uncertainty parameters"):
            _emp_bu_c1, _emp_bu_c2 = st.columns(2)
            emp_base_unemp_lo = _ss_number_input(_emp_bu_c1,
                "Base unemp CI low (%)", "emp_base_unemp_lo", 2.5,
                min_value=0.0, max_value=15.0, step=0.5,
                help="80% CI at 1 year. Uncertainty starts at 0 and grows with √time.")
            emp_base_unemp_hi = _ss_number_input(_emp_bu_c2,
                "Base unemp CI high (%)", "emp_base_unemp_hi", 5.5,
                min_value=0.0, max_value=15.0, step=0.5,
                help="80% CI at 1 year. Uncertainty starts at 0 and grows with √time.")
            _emp_jv_c1, _emp_jv_c2 = st.columns(2)
            emp_jevons_lo = _ss_number_input(_emp_jv_c1,
                "Jevons CI low (%)", "emp_jevons_lo", 15.0,
                min_value=0.0, max_value=100.0, step=5.0)
            emp_jevons_hi = _ss_number_input(_emp_jv_c2,
                "Jevons CI high (%)", "emp_jevons_hi", 45.0,
                min_value=0.0, max_value=100.0, step=5.0)
            _emp_lag_c1, _emp_lag_c2 = st.columns(2)
            emp_lag_lo = _ss_number_input(_emp_lag_c1,
                "Lag CI low (days)", "emp_lag_lo", 180.0,
                min_value=0.0, max_value=1460.0, step=30.0)
            emp_lag_hi = _ss_number_input(_emp_lag_c2,
                "Lag CI high (days)", "emp_lag_hi", 730.0,
                min_value=0.0, max_value=1460.0, step=30.0)
            for _ci_name, _ci_lo, _ci_hi in (("Base unemp", emp_base_unemp_lo, emp_base_unemp_hi),
                                             ("Jevons", emp_jevons_lo, emp_jevons_hi),
                                             ("Lag", emp_lag_lo, emp_lag_hi)):
                if _ci_lo > _ci_hi:
                    st.error(f"{_ci_name} CI low must be ≤ {_ci_name} CI high.")
                    st.stop()

        st.markdown("---")
        with st.expander("Projection range"):
            st.selectbox(
                "Project as of",
                datasets.rli_frontier_names(),
                index=datasets.rli_frontier_names().index(emp_proj_as_of_name),
                key='_emp_proj_as_of',
                help="Project from an earlier model's vantage point.",
            )
            _emp_end_year = st.radio(
                "Project through", _end_year_options(),
                horizontal=True, key="emp_end_year")

    # ── Build RLI data arrays ────────────────────────────────────────────
    emp_frontier_used = datasets.rli_frontier_all()[:emp_proj_as_of_idx + 1]
    base_date = datasets.rli_frontier_all()[0]['date']
    days_all = np.array([(m['date'] - base_date).days for m in datasets.rli_frontier_all()], dtype=float)
    logit_all = _logit(np.array([m['rli_score'] / 100 for m in datasets.rli_frontier_all()]))

    _emp_fit_end = emp_proj_as_of_idx + 1
    days_used = days_all[:_emp_fit_end]
    logit_used = logit_all[:_emp_fit_end]
    n_used = len(emp_frontier_used)

    n_emp = N_SAMPLES
    if emp_proj_basis in ("Linear (logit)", "Piecewise linear (logit)"):
        if emp_piecewise_n_segments >= 2:
            _emp_bp_names_used = [m['name'] for m in emp_frontier_used]
            _emp_seg_break_idxs = []
            for bp_name in emp_piecewise_breakpoints:
                if bp_name in _emp_bp_names_used:
                    _emp_seg_break_idxs.append(_emp_bp_names_used.index(bp_name))
            _emp_last_seg_start = _emp_seg_break_idxs[-1] if _emp_seg_break_idxs else 0
            _emp_last_seg_range = list(range(_emp_last_seg_start, n_used))
            _emp_params = fit_line(days_used[_emp_last_seg_range], logit_used[_emp_last_seg_range])
        else:
            _emp_params = fit_line(days_used, logit_used)

        if emp_custom_dt_dist == "Log-log":
            emp_proj_dt = _log_lognormal_from_ci(emp_custom_dt_lo, emp_custom_dt_hi, n_emp)
        elif emp_custom_dt_dist == "Lognormal":
            emp_proj_dt = _lognormal_from_ci(emp_custom_dt_lo, emp_custom_dt_hi, n_emp)
        else:
            emp_proj_dt = _normal_from_ci(emp_custom_dt_lo, emp_custom_dt_hi, n_emp)

        emp_proj_logit_slope = np.log(2) / emp_proj_dt

        emp_proj_start_logit = _rli_start_draws(
            emp_custom_pos_lo, emp_custom_pos_hi, emp_custom_pos_dist, n_emp)

    elif emp_proj_basis == "Superexponential (logit)":
        _emp_se_days = np.array([(m['date'] - base_date).days for m in emp_frontier_used], dtype=float)
        _emp_se_logit = _logit(np.array([m['rli_score'] / 100 for m in emp_frontier_used]))
        _emp_se_z = 2 ** (_emp_se_days / emp_superexp_halflife)
        _emp_se_X = np.column_stack([np.ones_like(_emp_se_z), _emp_se_z])
        (_emp_se_A, _emp_se_K), *_ = np.linalg.lstsq(_emp_se_X, _emp_se_logit, rcond=None)
        _emp_se_current_day = (emp_frontier_used[-1]['date'] - base_date).days
        _emp_se_fitted_logit = _emp_se_A + _emp_se_K * 2 ** (_emp_se_current_day / emp_superexp_halflife)

        emp_proj_dt = _lognormal_from_ci(emp_superexp_dt_ci_lo, emp_superexp_dt_ci_hi, n_emp)
        emp_proj_logit_slope = np.log(2) / emp_proj_dt

        _emp_se_pos_logit_lo = _logit(emp_superexp_pos_lo / 100)
        _emp_se_pos_logit_hi = _logit(emp_superexp_pos_hi / 100)
        _emp_se_pos_sigma = (_emp_se_pos_logit_hi - _emp_se_pos_logit_lo) / (2 * 1.282)
        emp_proj_start_logit = np.random.normal(_emp_se_fitted_logit, max(_emp_se_pos_sigma, 0), n_emp)

    # ── Build RLI trajectories ───────────────────────────────────────────
    emp_current = emp_frontier_used[-1]
    proj_end_date = _proj_end(_emp_end_year, emp_current['date'])
    proj_n_days = (proj_end_date - emp_current['date']).days + 1
    proj_days_arr = np.arange(0, proj_n_days, 1)
    proj_dates = [emp_current['date'] + timedelta(days=int(d)) for d in proj_days_arr]

    n_samples = len(emp_proj_dt)
    if emp_is_superexp:
        all_logit_traj = emp_proj_start_logit[:, None] + np.log(2) * superexp_trajectory(
            proj_days_arr, emp_proj_dt, emp_superexp_halflife, emp_superexp_dt_floor)
    else:
        all_logit_traj = emp_proj_start_logit[:, None] + proj_days_arr[None, :] * emp_proj_logit_slope[:, None]

    # RLI scores as fraction (0-1) for each sample at each timestep
    rli_traj_frac = _inv_logit(all_logit_traj)
    del all_logit_traj  # free (n_samples, n_days) array

    # ── Apply adoption lag ───────────────────────────────────────────────
    # Sample lag per trajectory: at time t, effective RLI = RLI(t - lag).
    # For t < lag, look up historical RLI score from frontier data.
    _lag_sigma = (emp_lag_hi - emp_lag_lo) / (2 * 1.282)
    lag_samples = np.clip(
        np.random.normal(emp_lag_days, max(_lag_sigma, 0), n_samples), 0, None).astype(int)
    max_lag = int(np.max(lag_samples)) if len(lag_samples) > 0 else 0

    # Build daily historical RLI (fraction) for up to max_lag days before projection start.
    # At proj day t with lag L, effective date = emp_current['date'] + t - L.
    # For t < L, that date is before the projection start, so we need history.
    # _hist_rli_daily[d] = RLI fraction at (emp_current['date'] - max_lag + d).
    _hist_rli_daily = np.full(max_lag, 0.004)  # floor: 0.4% before first indexed model
    if max_lag > 0:
        for _hm in datasets.rli_frontier_all():
            _hm_offset = (emp_current['date'] - _hm['date']).days  # days before projection start
            if _hm_offset < 0:
                break  # model is after projection start
            # This model covers days from (max_lag - _hm_offset) onward in the history array
            _hist_start = max_lag - _hm_offset
            if _hist_start < max_lag:
                _hist_rli_daily[max(0, _hist_start):] = _hm['rli_score'] / 100

    n_timesteps = rli_traj_frac.shape[1]
    rli_traj_lagged = np.empty_like(rli_traj_frac)
    for i in range(n_samples):
        lag_i = lag_samples[i]
        if lag_i <= 0:
            rli_traj_lagged[i] = rli_traj_frac[i]
        else:
            # For t < lag_i: effective date is before projection start, use historical RLI
            _fill_n = min(lag_i, n_timesteps)
            _start = max_lag - lag_i
            rli_traj_lagged[i, :_fill_n] = _hist_rli_daily[_start:_start + _fill_n]
            # For t >= lag_i: effective date is within projection, use shifted projection
            if lag_i < n_timesteps:
                rli_traj_lagged[i, lag_i:] = rli_traj_frac[i, :n_timesteps - lag_i]

    # ── Apply economic displacement model ────────────────────────────────
    # Base unemployment: known today, uncertainty grows with sqrt(time).
    # CI bounds define 80% CI at 1 year out; sigma scales as sqrt(days/365).
    _bu_sigma_1yr = (emp_base_unemp_hi - emp_base_unemp_lo) / (2 * 1.282)
    _bu_z = np.random.normal(0, 1, n_samples)                 # (n_samples,)
    _bu_time_scale = np.sqrt(proj_days_arr / 365.0)            # (n_timesteps,)
    base_unemp_arr = np.clip(
        emp_base_unemp + _bu_z[:, None] * _bu_sigma_1yr * _bu_time_scale[None, :],
        0, 15) / 100                                           # (n_samples, n_timesteps)

    _jv_sigma = (emp_jevons_hi - emp_jevons_lo) / (2 * 1.282)
    jevons_samples = np.clip(
        np.random.normal(emp_jevons, _jv_sigma, n_samples), 0, 100) / 100

    rli_cov = emp_rli_coverage / 100
    supervision = emp_supervision / 100
    remote_share = emp_remote_share / 100

    # Collapse displacement cascade into minimal intermediate arrays:
    #   disrupted = lagged_rli * coverage
    #   worker_occupied = (1 - disrupted) + disrupted * supervision
    #   overall_displacement = (1 - min(worker_occupied, 1)) * remote_share
    #   adjusted_unemp = base + overall_disp - overall_disp * jevons
    #                   = base + overall_disp * (1 - jevons)
    disrupted = rli_traj_lagged * rli_cov
    del rli_traj_lagged  # free (n_samples, n_days) array
    overall_displacement = np.maximum(disrupted * (1 - supervision), 0) * remote_share
    del disrupted
    adjusted_unemp = base_unemp_arr + overall_displacement * (1 - jevons_samples[:, None])
    adjusted_unemp_pct = adjusted_unemp * 100
    del overall_displacement

    # Percentiles
    pct5 = np.percentile(adjusted_unemp_pct, 5, axis=0)
    pct10 = np.percentile(adjusted_unemp_pct, 10, axis=0)
    pct25 = np.percentile(adjusted_unemp_pct, 25, axis=0)
    pct50 = np.percentile(adjusted_unemp_pct, 50, axis=0)
    pct75 = np.percentile(adjusted_unemp_pct, 75, axis=0)
    pct90 = np.percentile(adjusted_unemp_pct, 90, axis=0)
    pct95 = np.percentile(adjusted_unemp_pct, 95, axis=0)

    # Also compute RLI percentiles for display
    rli_pct_pct = rli_traj_frac * 100
    rli_p50 = np.percentile(rli_pct_pct, 50, axis=0)

    # ── Jobs lost above baseline ────────────────────────────────────────
    _is_jobs_mode = emp_display_mode == "Jobs Lost Above Baseline"
    if _is_jobs_mode:
        # Jobs above baseline = (adjusted_unemp - base_unemp) * labor_force
        jobs_above_baseline = (adjusted_unemp - base_unemp_arr) * emp_labor_force  # millions
        jobs_pct5  = np.percentile(jobs_above_baseline, 5, axis=0)
        jobs_pct10 = np.percentile(jobs_above_baseline, 10, axis=0)
        jobs_pct25 = np.percentile(jobs_above_baseline, 25, axis=0)
        jobs_pct50 = np.percentile(jobs_above_baseline, 50, axis=0)
        jobs_pct75 = np.percentile(jobs_above_baseline, 75, axis=0)
        jobs_pct90 = np.percentile(jobs_above_baseline, 90, axis=0)
        jobs_pct95 = np.percentile(jobs_above_baseline, 95, axis=0)

    # ── Main content ─────────────────────────────────────────────────────
    _tab_intro("Employment",
               "**How much unemployment could AI's remote-work gains cause?** A simple "
               "displacement model driven by the Remote Labor Index projection and the "
               "sidebar's assumptions.",
               through=[("Remote Labor Index", _newest(m['date'] for m in datasets.rli_all()))])
    cards = st.container()   # the cards are computed after the chart, shown above it

    # ── Fan chart ──────────────────────────────────────────────────────────
    fig = go.Figure()

    if _is_jobs_mode:
        _chart_lo5, _chart_hi95 = jobs_pct5, jobs_pct95
        _chart_lo10, _chart_hi90 = jobs_pct10, jobs_pct90
        _chart_lo25, _chart_hi75 = jobs_pct25, jobs_pct75
        _chart_med = jobs_pct50
    else:
        _chart_lo5, _chart_hi95 = pct5, pct95
        _chart_lo10, _chart_hi90 = pct10, pct90
        _chart_lo25, _chart_hi75 = pct25, pct75
        _chart_med = pct50

    # Fan bands
    bands_spec = [
        (_chart_lo5, _chart_hi95, 'rgba(231,76,60,0.10)', '90% CI'),
        (_chart_lo10, _chart_hi90, 'rgba(231,76,60,0.18)', '80% CI'),
        (_chart_lo25, _chart_hi75, 'rgba(231,76,60,0.28)', '50% CI'),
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

    # Median line
    if _is_jobs_mode:
        hover_med = [f"{dt.strftime('%b %d, %Y')}<br>Jobs lost: {_fmt_jobs(y)}<br>RLI: {r:.1f}%"
                     for dt, y, r in zip(proj_dates, _chart_med, rli_p50)]
        fig.add_trace(go.Scatter(
            x=proj_dates, y=_chart_med.tolist(),
            mode='lines', line=dict(color='#e74c3c', width=2.5),
            name='Median jobs lost',
            hovertext=hover_med, hoverinfo='text',
        ))
    else:
        hover_med = [f"{dt.strftime('%b %d, %Y')}<br>Unemployment: {y:.1f}%<br>RLI: {r:.1f}%"
                     for dt, y, r in zip(proj_dates, _chart_med, rli_p50)]
        fig.add_trace(go.Scatter(
            x=proj_dates, y=_chart_med.tolist(),
            mode='lines', line=dict(color='#e74c3c', width=2.5),
            name='Median unemployment',
            hovertext=hover_med, hoverinfo='text',
        ))

    if not _is_jobs_mode:
        # Base unemployment reference line
        fig.add_trace(go.Scatter(
            x=[proj_dates[0], proj_dates[-1]],
            y=[emp_base_unemp, emp_base_unemp],
            mode='lines', line=dict(color='#7f8c8d', width=1.5, dash='dot'),
            name=f'Base unemployment ({emp_base_unemp:.1f}%)',
            hoverinfo='skip',
        ))

    # Milestone lines
    if _is_jobs_mode:
        _jobs_ms = [
            (1,  "1M",  '#888888'),
            (5,  "5M",  '#e67e22'),
            (10, "10M", '#c0392b'),
            (20, "20M", '#8e44ad'),
            (30, "30M", '#2c3e50'),
        ]
        _ms_max = max(_chart_hi95[-1], 1) + 1
        for ms_val, ms_label, ms_color in _jobs_ms:
            if ms_val <= _ms_max:
                fig.add_trace(go.Scatter(
                    x=[proj_dates[0], proj_dates[-1]], y=[ms_val, ms_val],
                    mode='lines', line=dict(color=ms_color, width=1, dash='dot'),
                    hoverinfo='skip', showlegend=False,
                ))
                fig.add_annotation(
                    x=1.0, xref='paper', y=ms_val, text=f"  {ms_label}",
                    showarrow=False, xanchor='left', yanchor='middle',
                    font=dict(size=10, color=ms_color))
    else:
        for unemp_val, label, color in [
            (5,  "5%",  '#888888'),
            (10, "10%", '#e67e22'),
            (15, "15%", '#c0392b'),
            (20, "20%", '#8e44ad'),
            (25, "25%", '#2c3e50'),
        ]:
            if unemp_val <= max(_chart_hi95[-1], 10):
                fig.add_trace(go.Scatter(
                    x=[proj_dates[0], proj_dates[-1]], y=[unemp_val, unemp_val],
                    mode='lines', line=dict(color=color, width=1, dash='dot'),
                    hoverinfo='skip', showlegend=False,
                ))
                fig.add_annotation(
                    x=1.0, xref='paper', y=unemp_val, text=f"  {label}",
                    showarrow=False, xanchor='left', yanchor='middle',
                    font=dict(size=10, color=color))

    _add_today_vline(fig)

    if _is_jobs_mode:
        y_max = max(_chart_hi95[-1], 1) + 1
        _y_title = "Jobs Lost Above Baseline (millions)"
        _y_suffix = 'M'
    else:
        y_max = max(_chart_hi95[-1], 10) + 2
        _y_title = "Adjusted Unemployment Rate (%)"
        _y_suffix = '%'

    fig.update_layout(
        height=650,
        margin=dict(l=50, r=140, t=50, b=40),
        font=dict(color='#1a1a2e'),
        xaxis=dict(
            range=[proj_dates[0] - timedelta(days=10),
                   proj_end_date + timedelta(days=30)],
            gridcolor='rgba(0,0,0,0.1)',
            tickfont=dict(color='#1a1a2e'),
            zeroline=False,
        ),
        yaxis=dict(
            title=_y_title,
            range=[0, y_max],
            gridcolor='rgba(0,0,0,0.1)',
            zeroline=False,
            ticksuffix=_y_suffix,
            tickfont=dict(color='#1a1a2e'),
            title_font=dict(color='#1a1a2e'),
        ),
        hovermode='x unified',
        legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01,
                    bgcolor='rgba(255,255,255,0.95)',
                    font=dict(color='#1a1a2e')),
        plot_bgcolor='white',
        paper_bgcolor='white',
    )

    st.plotly_chart(fig, width="stretch")
    st.warning("Warning: incomplete, not final.")

    # ── Projections row ──────────────────────────────────────────────────
    eoy_targets = [
        ("Today", datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)),
    ] + _card_targets(junes=(0,))

    def _emp_at_date(target_date):
        elapsed = (target_date - emp_current['date']).days
        if elapsed < 0:
            elapsed = 0
        idx = min(elapsed, len(proj_days_arr) - 1)
        return adjusted_unemp_pct[:, idx], rli_pct_pct[:, idx], idx

    valid_targets = [(label, d) for label, d in eoy_targets if d <= proj_end_date]
    if valid_targets:
        cols = cards.columns(len(valid_targets))
        for col, (label, target_date) in zip(cols, valid_targets):
            unemp_samples, rli_samples, _t_idx = _emp_at_date(target_date)
            p50_r = np.percentile(rli_samples, 50)
            with col:
                if _is_jobs_mode:
                    _jobs_samples = jobs_above_baseline[:, _t_idx]
                    p10_j, p50_j, p90_j = np.percentile(_jobs_samples, [10, 50, 90])
                    st.metric(label=label, value=_fmt_jobs(p50_j),
                              help=(_EMP_TODAY_HELP if label == "Today" else None))
                    st.caption(f"80% CI: {_fmt_jobs(p10_j)} – {_fmt_jobs(p90_j)}\nRLI: {p50_r:.1f}%")
                else:
                    p10_u, p50_u, p90_u = np.percentile(unemp_samples, [10, 50, 90])
                    st.metric(label=label, value=f"{p50_u:.1f}%", help=(
                        f"On a {emp_base_unemp:.1f}% base rate, so the model puts AI "
                        f"displacement so far at about {p50_u - emp_base_unemp:.1f} "
                        "points. " + _EMP_TODAY_HELP if label == "Today" else None))
                    st.caption(f"80% CI: {p10_u:.1f}% – {p90_u:.1f}%\nRLI: {p50_r:.1f}%")

    # ── Model breakdown at a reference date ──────────────────────────────
    with st.expander("Model breakdown"):
        _bd_options = {label: d for label, d in valid_targets}
        _bd_next_eoy = f"End of {datetime.now().year + 1}"
        _bd_default_label = (_bd_next_eoy if _bd_next_eoy in _bd_options
                             else list(_bd_options.keys())[-1])
        _bd_selected = st.selectbox("Reference date", list(_bd_options.keys()),
                                     index=list(_bd_options.keys()).index(_bd_default_label),
                                     key="emp_breakdown_date")
        _ref_date = _bd_options[_bd_selected]
        _ref_elapsed = max((_ref_date - emp_current['date']).days, 0)
        _ref_idx = min(_ref_elapsed, len(proj_days_arr) - 1)
        _ref_rli_raw = np.median(rli_traj_frac[:, _ref_idx]) * 100
        _ref_lag_days = int(emp_lag_days)
        _ref_lag_target_date = _ref_date - timedelta(days=_ref_lag_days)
        if _ref_lag_target_date >= emp_current['date']:
            # Lagged date is within projection range
            _ref_lagged_idx = min((_ref_lag_target_date - emp_current['date']).days, len(proj_days_arr) - 1)
            _ref_rli = np.median(rli_traj_frac[:, _ref_lagged_idx]) * 100
        else:
            # Lagged date falls before projection start — look up historical RLI
            _ref_rli = 0.4  # floor: assume ~0.4% RLI before first indexed model
            for _hist_m in datasets.rli_frontier_all():
                if _hist_m['date'] <= _ref_lag_target_date:
                    _ref_rli = _hist_m['rli_score']
                else:
                    break

        _ref_bu_sigma = _bu_sigma_1yr * np.sqrt(_ref_elapsed / 365.0)
        _ref_base_unemp = emp_base_unemp  # median stays at slider value

        _ref_disrupted = _ref_rli / 100 * rli_cov
        _ref_overhead = _ref_disrupted * supervision
        _ref_worker_occ = (1 - _ref_disrupted) + _ref_overhead
        _ref_headcount = min(_ref_worker_occ, 1.0)
        _ref_remote_disp = 1 - _ref_headcount
        _ref_overall_disp = _ref_remote_disp * remote_share
        _ref_raw_unemp = _ref_base_unemp / 100 + _ref_overall_disp
        _ref_adj_unemp = _ref_raw_unemp - _ref_overall_disp * (emp_jevons / 100)

        _lag_months = _ref_lag_days / 30.4
        st.markdown(f"**Breakdown at {_ref_date.strftime('%b %Y')} (raw RLI = {_ref_rli_raw:.1f}%, lagged RLI = {_ref_rli:.1f}%, lag = {_lag_months:.0f}mo)**")

        if _is_jobs_mode:
            _ref_lf = emp_labor_force  # millions
            _ref_remote_jobs = _ref_lf * remote_share
            _ref_displaced_remote = _ref_remote_jobs * _ref_remote_disp
            _ref_overall_jobs = _ref_lf * _ref_overall_disp
            _ref_jevons_recovery = _ref_overall_jobs * (emp_jevons / 100)
            _ref_net_jobs_lost = _ref_overall_jobs - _ref_jevons_recovery
            breakdown_rows = [
                {"Step": "0. Raw RLI Score (before lag)", "Value": f"{_ref_rli_raw:.1f}%"},
                {"Step": f"1. Lagged RLI Score (−{_ref_lag_days}d)", "Value": f"{_ref_rli:.1f}%"},
                {"Step": f"2. Disrupted fraction ({_ref_rli:.1f}% × {rli_cov*100:.0f}% coverage)", "Value": f"{_ref_disrupted*100:.1f}%"},
                {"Step": f"3. Overhead hours ({_ref_disrupted*100:.1f}% × {supervision*100:.0f}% supervision)", "Value": f"{_ref_overhead*100:.1f}%"},
                {"Step": f"4. Worker occupied fraction (1 − {_ref_disrupted*100:.1f}% + {_ref_overhead*100:.1f}%)", "Value": f"{_ref_worker_occ*100:.1f}%"},
                {"Step": "5. Headcount needed (capped at 100%)", "Value": f"{_ref_headcount*100:.1f}%"},
                {"Step": f"6. Remote displacement rate (1 − {_ref_headcount*100:.1f}%)", "Value": f"{_ref_remote_disp*100:.1f}%"},
                {"Step": f"7. Remote/digital jobs ({_ref_lf:.0f}M × {remote_share*100:.0f}% remote share)", "Value": f"{_fmt_jobs(_ref_remote_jobs)}"},
                {"Step": f"8. Remote jobs displaced ({_fmt_jobs(_ref_remote_jobs)} × {_ref_remote_disp*100:.1f}%)", "Value": f"{_fmt_jobs(_ref_displaced_remote)} ({_ref_displaced_remote*1e6:.0f})"},
                {"Step": f"9. Overall jobs displaced (= remote displaced)", "Value": f"{_fmt_jobs(_ref_overall_jobs)} ({_ref_overall_jobs*1e6:.0f})"},
                {"Step": f"10. Jevons/reallocation recovery ({_fmt_jobs(_ref_overall_jobs)} × {emp_jevons:.0f}%)", "Value": f"−{_fmt_jobs(_ref_jevons_recovery)}"},
                {"Step": f"11. Net jobs lost above baseline ({_fmt_jobs(_ref_overall_jobs)} − {_fmt_jobs(_ref_jevons_recovery)})", "Value": f"{_fmt_jobs(_ref_net_jobs_lost)} ({_ref_net_jobs_lost*1e6:.0f})"},
            ]
        else:
            breakdown_rows = [
                {"Step": "0. Raw RLI Score (before lag)", "Value": f"{_ref_rli_raw:.1f}%"},
                {"Step": f"1. Lagged RLI Score (−{_ref_lag_days}d)", "Value": f"{_ref_rli:.1f}%"},
                {"Step": f"2. Disrupted fraction ({_ref_rli:.1f}% × {rli_cov*100:.0f}% coverage)", "Value": f"{_ref_disrupted*100:.1f}%"},
                {"Step": f"3. Overhead hours ({_ref_disrupted*100:.1f}% × {supervision*100:.0f}% supervision)", "Value": f"{_ref_overhead*100:.1f}%"},
                {"Step": f"4. Worker occupied fraction (1 − {_ref_disrupted*100:.1f}% + {_ref_overhead*100:.1f}%)", "Value": f"{_ref_worker_occ*100:.1f}%"},
                {"Step": "5. Headcount needed (capped at 100%)", "Value": f"{_ref_headcount*100:.1f}%"},
                {"Step": f"6. Remote displacement rate (1 − {_ref_headcount*100:.1f}%)", "Value": f"{_ref_remote_disp*100:.1f}%"},
                {"Step": f"7. Overall displacement ({_ref_remote_disp*100:.1f}% × {remote_share*100:.0f}% remote share)", "Value": f"{_ref_overall_disp*100:.1f}%"},
                {"Step": f"8. Raw unemployment ({_ref_base_unemp:.1f}%±{_ref_bu_sigma:.1f}% base + {_ref_overall_disp*100:.1f}% displacement)", "Value": f"{_ref_raw_unemp*100:.1f}%"},
                {"Step": f"9. Adjusted unemployment ({_ref_raw_unemp*100:.1f}% − {_ref_overall_disp*100:.1f}% × {emp_jevons:.0f}% Jevons)", "Value": f"{_ref_adj_unemp*100:.1f}%"},
            ]
        st.table(breakdown_rows)

    # ── Milestone table ──────────────────────────────────────────────────
    if _is_jobs_mode:
        _emp_milestones = [
            (1,  "1M jobs lost"),
            (5,  "5M jobs lost"),
            (10, "10M jobs lost"),
            (20, "20M jobs lost"),
            (30, "30M jobs lost"),
        ]
        _ms_data = jobs_above_baseline  # (n_samples, n_timesteps)
        _ms_unit = "M"
    else:
        _emp_milestones = [
            (5,  "5% unemployment"),
            (8,  "8% unemployment"),
            (10, "10% unemployment"),
            (15, "15% unemployment"),
            (20, "20% unemployment"),
        ]
        _ms_data = adjusted_unemp_pct
        _ms_unit = "%"

    with st.expander("Milestone details"):
        tcol1, tcol2 = st.columns(2)
        with tcol1:
            st.markdown("**Probabilities**")
            rows = []
            for threshold, ms_label in _emp_milestones:
                row = {"Milestone": ms_label}
                for eoy_label, target_date in valid_targets:
                    _, _, _t_idx = _emp_at_date(target_date)
                    if _is_jobs_mode:
                        _ms_samples = jobs_above_baseline[:, _t_idx]
                    else:
                        _ms_samples, _, _ = _emp_at_date(target_date)
                    prob = np.mean(_ms_samples >= threshold) * 100
                    row[eoy_label] = f"{prob:.0f}%"
                rows.append(row)
            st.table(rows)

        with tcol2:
            st.markdown("**Estimated arrival**")
            arrival_rows = []
            for threshold, ms_label in _emp_milestones:
                arrival_rows.append(_arrival_row(_ms_data, threshold,
                                                 emp_current['date'], ms_label))
            st.table(arrival_rows)

    _fn_caption(
        "A simple economic displacement model \u2014 what it assumes, and what "
        "it leaves out. RLI data from remotelabor.ai. These are projections, "
        "not forecasts.",
        ("what it assumes", "AI automation displaces remote/digital work "
                            "proportional to a lagged RLI score, with partial "
                            "recovery from Jevons paradox and worker "
                            "reallocation."),
        ("what it leaves out", "Labor-market dynamics, wage effects, new job "
                               "creation and policy responses."),
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))
