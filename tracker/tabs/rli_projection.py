"""The RLI projection the RLI and Employment tabs both run: its sidebar controls,
the trend and starting-score draws, and the trajectories, all in logit space so
scores stay between 0 and 100%.

Each tab's settings live under its own key prefix (`rli_`, `emp_`).
"""

import numpy as np
import streamlit as st

from tracker import datasets
from tracker.config import N_SAMPLES
from tracker.stats import _inv_logit, _logit, _lognormal_from_ci, fit_line, superexp_trajectory
from tracker.widgets import _reset_on_as_of_change, _ss_number_input
from tracker.data.rli import _rli_start_draws, _rli_start_interval
from tracker.projection import (
    _sample_ci, _superexp_fit,
)

_RLI_BASES = ["Linear (logit)", "Piecewise linear (logit)", "Superexponential (logit)"]


def _rli_projection_controls(p, *, basis_help, expander, start_label, start_help,
                             se_start_label, se_start_help=None, subheader=None):
    """The projection's sidebar controls under key prefix `p`, drawn inside the
    sidebar; returns its settings as a dict. The wording is the tab's own."""
    names = datasets.rli_frontier_names()
    as_of_name = st.session_state.get(f'_{p}_proj_as_of', names[-1])
    if as_of_name not in names:
        as_of_name = names[-1]
    as_of_idx = names.index(as_of_name)
    _reset_on_as_of_change(f"_{p}_as_of_seen", as_of_name, [
        f"{p}_{k}" for k in ("custom_dt_lo", "custom_dt_hi", "custom_pos_lo",
                             "custom_pos_hi", "superexp_dt_ci_lo", "superexp_dt_ci_hi",
                             "superexp_pos_lo", "superexp_pos_hi", "bp1_select",
                             "bp2_select")])

    if subheader:
        st.subheader(subheader)
    basis = st.radio("Projection basis", _RLI_BASES, key=f"{p}_proj_basis", help=basis_help)

    def request_reset():
        st.session_state[f"_reset_{p}"] = True

    cfg = dict(as_of_name=as_of_name, as_of_idx=as_of_idx, basis=basis,
               dt_lo=None, dt_hi=None, pos_lo=None, pos_hi=None,
               dt_dist="Lognormal", pos_dist="Normal", n_segments=1, breakpoints=[],
               halflife=None, se_dt_lo=None, se_dt_hi=None, se_pos_lo=None, se_pos_hi=None,
               dt_floor=10, superexp=False)
    if basis == "Piecewise linear (logit)":
        cfg['n_segments'] = 2

    # The OLS doubling time of the odds, for data-driven defaults
    pre_fr = datasets.rli_frontier_all()[:as_of_idx + 1]
    pre_base = datasets.rli_frontier_all()[0]['date']
    pre_days = np.array([(m['date'] - pre_base).days for m in pre_fr], dtype=float)
    pre_logit = _logit(np.array([m['rli_score'] / 100 for m in pre_fr]))
    pre_params = fit_line(pre_days, pre_logit) if len(pre_fr) >= 2 else np.array([0, 0.007])
    pre_dt = round(np.log(2) / pre_params[1]) if pre_params[1] > 0 else 100

    if basis in ("Linear (logit)", "Piecewise linear (logit)"):
        with st.expander(expander):
            st.button("Reset to defaults", key=f"reset_{p}_linear", on_click=request_reset)

            bp_names = [m['name'] for m in pre_fr]
            if basis == "Piecewise linear (logit)":
                seg_options = [1, 2, 3] if len(bp_names) >= 5 else [1, 2]
                if st.session_state.get(f"{p}_piecewise_n_seg", 1) < 2:
                    st.session_state[f"{p}_piecewise_n_seg"] = 2
                cfg['n_segments'] = st.radio("Segments", seg_options,
                                             horizontal=True, key=f"{p}_piecewise_n_seg")
            else:
                # Plain Linear: one segment, and no stale segment count
                cfg['n_segments'] = 1
                st.session_state.pop(f"{p}_piecewise_n_seg", None)
            if cfg['n_segments'] >= 2:
                default_bp1 = bp_names[len(bp_names) // 2]
                bp1_idx = (bp_names.index(default_bp1) if default_bp1 in bp_names
                           else len(bp_names) // 2)
                bp1_name = st.selectbox("Breakpoint", bp_names[1:],
                                        index=max(0, bp1_idx - 1), key=f"{p}_bp1_select")
                cfg['breakpoints'].append(bp1_name)
            if cfg['n_segments'] >= 3:
                remaining = bp_names[bp_names.index(bp1_name) + 1:]
                bp2_name = st.selectbox("Breakpoint 2", remaining[:-1],
                                        index=len(remaining[:-1]) // 2, key=f"{p}_bp2_select")
                cfg['breakpoints'].append(bp2_name)

            # Doubling-time defaults from the last segment
            if cfg['n_segments'] >= 2 and cfg['breakpoints']:
                last_bp_idx = (bp_names.index(cfg['breakpoints'][-1])
                               if cfg['breakpoints'][-1] in bp_names else 0)
                seg_days = pre_days[last_bp_idx:]
                seg_logit = pre_logit[last_bp_idx:]
                if len(seg_days) >= 2:
                    seg_params = fit_line(seg_days, seg_logit)
                    seg_dt = round(np.log(2) / seg_params[1]) if seg_params[1] > 0 else pre_dt
                else:
                    seg_dt = pre_dt
                default_dt_lo = float(round(max(5.0, seg_dt / 2), 0))
                default_dt_hi = float(round(seg_dt * 2, 0))
            else:
                default_dt_lo = float(round(max(5.0, pre_dt / 2), 0))
                default_dt_hi = float(round(pre_dt * 2, 0))

            # A new segment configuration re-derives the doubling-time defaults
            seg_config = (cfg['n_segments'], tuple(cfg['breakpoints']))
            if st.session_state.get(f"_{p}_seg_config") != seg_config:
                st.session_state[f"_{p}_seg_config"] = seg_config
                st.session_state.pop(f"{p}_custom_dt_lo", None)
                st.session_state.pop(f"{p}_custom_dt_hi", None)

            dt_lo_col, dt_hi_col = st.columns(2)
            cfg['dt_lo'] = _ss_number_input(dt_lo_col,
                "Odds 2× time CI low (days)", f"{p}_custom_dt_lo", default_dt_lo,
                min_value=5.0, max_value=2000.0, step=5.0,
                help="Fast scenario: days for odds p/(1-p) to double.")
            cfg['dt_hi'] = _ss_number_input(dt_hi_col,
                "Odds 2× time CI high (days)", f"{p}_custom_dt_hi", default_dt_hi,
                min_value=5.0, max_value=5000.0, step=5.0,
                help="Slow scenario: days for odds to double.")
            if cfg['dt_lo'] > cfg['dt_hi']:
                st.error("Odds 2× time CI low must be ≤ CI high.")
                st.stop()

            # Where the frontier stands, an 80% interval the projection centres on
            # (`_rli_start_interval`: blended anchor plus release scatter).
            def_lo, def_hi = _rli_start_interval(pre_fr, pre_params[1])
            pos_lo_col, pos_hi_col = st.columns(2)
            cfg['pos_lo'] = _ss_number_input(pos_lo_col,
                f"{start_label} low (%)", f"{p}_custom_pos_lo",
                round(max(100 * _inv_logit(def_lo), 0.1), 2),
                min_value=0.01, max_value=99.9, step=0.1, help=start_help)
            cfg['pos_hi'] = _ss_number_input(pos_hi_col,
                f"{start_label} high (%)", f"{p}_custom_pos_hi",
                round(100 * _inv_logit(def_hi), 2),
                min_value=0.01, max_value=99.9, step=0.1, help=start_help)

            cfg['dt_dist'] = st.radio("Trend distribution", ["Normal", "Lognormal", "Log-log"],
                                      horizontal=True, key=f"{p}_custom_dt_dist")
            cfg['pos_dist'] = st.radio("Position distribution", ["Normal", "Lognormal"],
                                       horizontal=True, key=f"{p}_custom_pos_dist")

    if basis == "Superexponential (logit)":
        cfg['superexp'] = True
        # The fit at the default half-life, for the doubling-time defaults
        pre_hl = 365
        pre_A, pre_K, _ = _superexp_fit(pre_days, pre_logit, pre_hl)
        if pre_K > 0:
            pre_slope = pre_K * np.log(2) * 2 ** (pre_days[-1] / pre_hl) / pre_hl
            pre_se_dt = round(np.log(2) / pre_slope, 0)
        else:
            pre_se_dt = pre_dt
        default_se_dt_lo = float(round(max(5.0, pre_se_dt / 2), 0))
        default_se_dt_hi = float(round(pre_se_dt * 2, 0))

        with st.expander(expander):
            st.button("Reset to defaults", key=f"reset_{p}_superexp", on_click=request_reset)
            cfg['halflife'] = _ss_number_input(st,
                "Rate half-life (days)", f"{p}_superexp_halflife", 365,
                min_value=30, max_value=5000, step=30,
                help="How quickly rate grows. Lower = faster.")
            cfg['dt_floor'] = _ss_number_input(st,
                "Min odds 2× time (days)", f"{p}_superexp_dt_floor", 15.0,
                min_value=1.0, max_value=500.0, step=1.0,
                help="Rate can't exceed this. Prevents runaway projections.")
            ci1, ci2 = st.columns(2)
            cfg['se_dt_lo'] = _ss_number_input(ci1,
                "Odds 2× CI low (days)", f"{p}_superexp_dt_ci_lo", default_se_dt_lo,
                min_value=5.0, max_value=2000.0, step=5.0)
            cfg['se_dt_hi'] = _ss_number_input(ci2,
                "Odds 2× CI high (days)", f"{p}_superexp_dt_ci_hi", default_se_dt_hi,
                min_value=5.0, max_value=5000.0, step=5.0)
            if cfg['se_dt_lo'] > cfg['se_dt_hi']:
                st.error("Odds 2× CI low must be ≤ CI high.")
                st.stop()
            score = datasets.rli_frontier_all()[as_of_idx]['rli_score']
            pos1, pos2 = st.columns(2)
            cfg['se_pos_lo'] = _ss_number_input(pos1,
                f"{se_start_label} low (%)", f"{p}_superexp_pos_lo", round(max(score - 1.0, 0.1), 2),
                min_value=0.01, max_value=99.9, step=0.1, help=se_start_help)
            cfg['se_pos_hi'] = _ss_number_input(pos2,
                f"{se_start_label} high (%)", f"{p}_superexp_pos_hi", round(score + 1.0, 2),
                min_value=0.01, max_value=99.9, step=0.1, help=se_start_help)
    return cfg


def _rli_projection_draws(cfg):
    """The fitted record and the projection's draws for `cfg`: a dict of the used
    frontier and its arrays, the doubling times of the odds (`dt`), their logit
    slopes, the starting logits and, superexponential, the fit."""
    frontier_all = datasets.rli_frontier_all()
    used = frontier_all[:cfg['as_of_idx'] + 1]
    base_date = frontier_all[0]['date']
    days_all = np.array([(m['date'] - base_date).days for m in frontier_all], dtype=float)
    logit_all = _logit(np.array([m['rli_score'] for m in frontier_all]) / 100)
    out = dict(used=used, base_date=base_date, n_used=len(used),
               days_used=days_all[:cfg['as_of_idx'] + 1],
               logit_used=logit_all[:cfg['as_of_idx'] + 1])
    n = N_SAMPLES
    if cfg['basis'] in ("Linear (logit)", "Piecewise linear (logit)"):
        out['dt'] = _sample_ci(cfg['dt_dist'], cfg['dt_lo'], cfg['dt_hi'], n)
        out['slope'] = np.log(2) / out['dt']        # logit slope = ln 2 / doubling time
        out['start'] = _rli_start_draws(cfg['pos_lo'], cfg['pos_hi'], cfg['pos_dist'], n)
    else:
        # In logit space: logit = A + K * 2^(d / halflife)
        hl = cfg['halflife']
        se_days = np.array([(m['date'] - base_date).days for m in used], dtype=float)
        se_logit = _logit(np.array([m['rli_score'] / 100 for m in used]))
        A, K, _ = _superexp_fit(se_days, se_logit, hl)
        current_day = (used[-1]['date'] - base_date).days
        fitted_logit = A + K * 2 ** (current_day / hl)
        out.update(se_A=A, se_K=K, se_dt_fitted=(
            np.log(2) / (K * np.log(2) * 2 ** (current_day / hl) / hl) if K > 0 else float('inf')))
        out['dt'] = _lognormal_from_ci(cfg['se_dt_lo'], cfg['se_dt_hi'], n)
        out['slope'] = np.log(2) / out['dt']
        # Position: normal noise in logit space
        sigma = (_logit(cfg['se_pos_hi'] / 100) - _logit(cfg['se_pos_lo'] / 100)) / (2 * 1.282)
        out['start'] = np.random.normal(fitted_logit, max(sigma, 0), n)
    return out


def _rli_logit_trajectories(cfg, draws, proj_days_arr):
    """Every draw's logit path over `proj_days_arr`: (draws, days)."""
    if cfg['superexp']:
        return draws['start'][:, None] + np.log(2) * superexp_trajectory(
            proj_days_arr, draws['dt'], cfg['halflife'], cfg['dt_floor'])
    return draws['start'][:, None] + proj_days_arr[None, :] * draws['slope'][:, None]
