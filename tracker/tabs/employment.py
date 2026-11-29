"""The Employment tab (`render_employment`)."""

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.dates import _today
from tracker.config import PROJ_DISCLAIMER
from tracker.fmt import _fmt_jobs
from tracker.stats import (
    _inv_logit,
)
from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.widgets import (
    _arrival_row, _card_targets, _default_end_year, _end_year_options, _proj_end,
    _ss_number_input,
)
from tracker.today_forward import _add_today_vline
from tracker.projection import (
    _add_fan_bands, _fc_add_edge_label, _fc_add_level_trace, _fc_layout, _fc_milestone_tables,
    _fc_prob_rows, _fc_proj_grid, _fc_yaxis, _init_tab_state,
)
from tracker.tabs.rli_projection import (
    _rli_logit_trajectories, _rli_projection_controls, _rli_projection_draws,
)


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


def _emp_sidebar():
    """The tab's sidebar, drawn into the current container: the RLI projection's
    settings and the economic model's; returns them as a dict."""
    st.header("Employment Model")

    cfg = _rli_projection_controls(
        "emp", basis_help="Controls how the RLI score is projected forward.",
        expander="RLI advanced options", subheader="RLI Projection",
        start_label="Start CI", start_help=_EMP_START_HELP,
        se_start_label="Start spread", se_start_help=_EMP_POS_HELP)
    emp_proj_as_of_name = cfg['as_of_name']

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
    return dict(cfg=cfg, emp_rli_coverage=emp_rli_coverage, emp_supervision=emp_supervision,
                emp_remote_share=emp_remote_share, emp_base_unemp=emp_base_unemp,
                emp_jevons=emp_jevons, emp_lag_days=emp_lag_days,
                emp_display_mode=emp_display_mode, emp_labor_force=emp_labor_force,
                emp_base_unemp_lo=emp_base_unemp_lo, emp_base_unemp_hi=emp_base_unemp_hi,
                emp_jevons_lo=emp_jevons_lo, emp_jevons_hi=emp_jevons_hi,
                emp_lag_lo=emp_lag_lo, emp_lag_hi=emp_lag_hi, _emp_end_year=_emp_end_year)


def _emp_simulate(sb):
    """The RLI projection's draws run through the adoption lag and the
    displacement model: every draw's unemployment (and jobs lost) by day,
    with their percentiles."""
    cfg, emp_rli_coverage, emp_supervision = sb['cfg'], sb['emp_rli_coverage'], sb['emp_supervision']
    emp_remote_share, emp_base_unemp, emp_jevons = sb['emp_remote_share'], sb['emp_base_unemp'], sb['emp_jevons']
    emp_lag_days, emp_display_mode, emp_labor_force = sb['emp_lag_days'], sb['emp_display_mode'], sb['emp_labor_force']
    emp_base_unemp_lo, emp_base_unemp_hi, emp_jevons_lo = sb['emp_base_unemp_lo'], sb['emp_base_unemp_hi'], sb['emp_jevons_lo']
    emp_jevons_hi, emp_lag_lo, emp_lag_hi = sb['emp_jevons_hi'], sb['emp_lag_lo'], sb['emp_lag_hi']
    _emp_end_year = sb['_emp_end_year']
    # ── The RLI projection's draws ───────────────────────────────────────
    draws = _rli_projection_draws(cfg)
    emp_frontier_used = draws['used']
    emp_proj_dt = draws['dt']

    # ── Build RLI trajectories ───────────────────────────────────────────
    emp_current = emp_frontier_used[-1]
    proj_end_date = _proj_end(_emp_end_year, emp_current['date'])
    proj_days_arr, proj_dates = _fc_proj_grid(proj_end_date, emp_current['date'])

    n_samples = len(emp_proj_dt)
    all_logit_traj = _rli_logit_trajectories(cfg, draws, proj_days_arr)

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
    out = dict(emp_frontier_used=emp_frontier_used, emp_current=emp_current,
               proj_end_date=proj_end_date, proj_days_arr=proj_days_arr, proj_dates=proj_dates,
               rli_traj_frac=rli_traj_frac, _bu_sigma_1yr=_bu_sigma_1yr, rli_cov=rli_cov,
               supervision=supervision, remote_share=remote_share,
               adjusted_unemp_pct=adjusted_unemp_pct, pct5=pct5, pct10=pct10, pct25=pct25,
               pct50=pct50, pct75=pct75, pct90=pct90, pct95=pct95, rli_pct_pct=rli_pct_pct,
               rli_p50=rli_p50, _is_jobs_mode=_is_jobs_mode)
    if _is_jobs_mode:
        out.update(jobs_above_baseline=jobs_above_baseline, jobs_pct5=jobs_pct5, jobs_pct10=jobs_pct10,
                   jobs_pct25=jobs_pct25, jobs_pct50=jobs_pct50, jobs_pct75=jobs_pct75,
                   jobs_pct90=jobs_pct90, jobs_pct95=jobs_pct95)
    return out


def _emp_chart(sim, emp_base_unemp):
    """The fan chart of unemployment, or of jobs lost above the base rate."""
    proj_dates, proj_end_date, rli_p50 = sim['proj_dates'], sim['proj_end_date'], sim['rli_p50']
    _is_jobs_mode = sim['_is_jobs_mode']
    fig = go.Figure()

    _pre = 'jobs_pct' if _is_jobs_mode else 'pct'
    _chart_lo5, _chart_hi95 = sim[_pre + '5'], sim[_pre + '95']
    _chart_lo10, _chart_hi90 = sim[_pre + '10'], sim[_pre + '90']
    _chart_lo25, _chart_hi75 = sim[_pre + '25'], sim[_pre + '75']
    _chart_med = sim[_pre + '50']

    # Fan bands
    _add_fan_bands(fig, proj_dates, [(_chart_lo5, _chart_hi95), (_chart_lo10, _chart_hi90), (_chart_lo25, _chart_hi75)], "231,76,60")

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
                _fc_add_level_trace(fig, ms_val, ms_color, proj_dates[0], proj_dates[-1], width=1)
                _fc_add_edge_label(fig, ms_val, ms_label, ms_color)
    else:
        for unemp_val, label, color in [
            (5,  "5%",  '#888888'),
            (10, "10%", '#e67e22'),
            (15, "15%", '#c0392b'),
            (20, "20%", '#8e44ad'),
            (25, "25%", '#2c3e50'),
        ]:
            if unemp_val <= max(_chart_hi95[-1], 10):
                _fc_add_level_trace(fig, unemp_val, color, proj_dates[0], proj_dates[-1], width=1)
                _fc_add_edge_label(fig, unemp_val, label, color)

    _add_today_vline(fig)

    if _is_jobs_mode:
        y_max = max(_chart_hi95[-1], 1) + 1
        _y_title = "Jobs Lost Above Baseline (millions)"
        _y_suffix = 'M'
    else:
        y_max = max(_chart_hi95[-1], 10) + 2
        _y_title = "Adjusted Unemployment Rate (%)"
        _y_suffix = '%'

    _fc_layout(fig, [proj_dates[0] - timedelta(days=10), proj_end_date + timedelta(days=30)],
               _fc_yaxis(_y_title, [0, y_max], ticksuffix=_y_suffix))
    return fig


def _emp_cards(cards, sim, emp_base_unemp):
    """One card per target date (in `cards`, above the chart); returns the
    targets inside the projection."""
    emp_current, proj_days_arr, proj_end_date = sim['emp_current'], sim['proj_days_arr'], sim['proj_end_date']
    adjusted_unemp_pct, rli_pct_pct, _is_jobs_mode = sim['adjusted_unemp_pct'], sim['rli_pct_pct'], sim['_is_jobs_mode']
    jobs_above_baseline = sim.get('jobs_above_baseline')
    # ── Projections row ──────────────────────────────────────────────────
    eoy_targets = [
        ("Today", _today()),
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
    return valid_targets


def _emp_breakdown(sim, sb, valid_targets):
    """*Model breakdown*: the displacement model step by step at a chosen date."""
    emp_current, proj_days_arr, rli_traj_frac = sim['emp_current'], sim['proj_days_arr'], sim['rli_traj_frac']
    _bu_sigma_1yr, rli_cov, supervision = sim['_bu_sigma_1yr'], sim['rli_cov'], sim['supervision']
    remote_share, _is_jobs_mode = sim['remote_share'], sim['_is_jobs_mode']
    emp_lag_days, emp_base_unemp, emp_jevons = sb['emp_lag_days'], sb['emp_base_unemp'], sb['emp_jevons']
    emp_labor_force = sb['emp_labor_force']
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
                {"Step": "9. Overall jobs displaced (= remote displaced)", "Value": f"{_fmt_jobs(_ref_overall_jobs)} ({_ref_overall_jobs*1e6:.0f})"},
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


def _emp_milestone_tables(sim, valid_targets):
    """*Milestone details*: each level's probability by date, and its arrival."""
    emp_current, proj_days_arr, adjusted_unemp_pct = sim['emp_current'], sim['proj_days_arr'], sim['adjusted_unemp_pct']
    _is_jobs_mode = sim['_is_jobs_mode']
    jobs_above_baseline = sim.get('jobs_above_baseline')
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

    _fc_milestone_tables(
        _fc_prob_rows(_emp_milestones, valid_targets, emp_current['date'],
                      lambda elapsed: _ms_data[:, min(max(elapsed, 0), len(proj_days_arr) - 1)]),
        [_arrival_row(_ms_data, threshold, emp_current['date'], ms_label)
         for threshold, ms_label in _emp_milestones])


def render_employment():
    _init_tab_state("_reset_emp", _EMP_RESET_KEYS, _EMP_DEFAULTS)

    with st.sidebar:
        sb = _emp_sidebar()

    sim = _emp_simulate(sb)

    # ── Main content ─────────────────────────────────────────────────────
    _tab_intro("Employment",
               "**How much unemployment could AI's remote-work gains cause?** A simple "
               "displacement model driven by the Remote Labor Index projection and the "
               "sidebar's assumptions.",
               through=[("Remote Labor Index", _newest(m['date'] for m in datasets.rli_all()))])
    cards = st.container()   # the cards are computed after the chart, shown above it

    fig = _emp_chart(sim, sb['emp_base_unemp'])
    st.plotly_chart(fig, width="stretch")
    st.warning("Warning: incomplete, not final.")

    valid_targets = _emp_cards(cards, sim, sb['emp_base_unemp'])
    _emp_breakdown(sim, sb, valid_targets)
    _emp_milestone_tables(sim, valid_targets)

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
