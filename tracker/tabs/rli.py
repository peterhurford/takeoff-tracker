"""The Remote Labor Index tab (`render_rli`)."""

from datetime import timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.config import PROJ_DISCLAIMER
from tracker.stats import (
    _inv_logit, _logit, fit_line,
)
from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.widgets import (
    _default_end_year, _end_year_options, _proj_end,
)
from tracker.today_forward import _add_today_vline, _tf
from tracker.backtest import _add_backtest_traces, _backtest_summary
from tracker.projection import (
    _add_fan_bands, _add_level_line, _breakpoint_positions, _fc_add_also_ran,
    _fc_add_frontier_point, _fc_add_segment_fits, _fc_add_trend, _fc_arrival_row, _fc_backtest,
    _fc_card_targets, _fc_cards, _fc_layout, _fc_milestone_tables, _fc_prob_rows,
    _fc_proj_grid, _fc_yaxis, _init_tab_state, _piecewise_segments,
)
from tracker.tabs.rli_projection import (
    _rli_logit_trajectories, _rli_projection_controls, _rli_projection_draws,
)


# Round RLI scores (%); the milestone lines are the next four above the record.
_RLI_MILESTONE_LEVELS = (5, 10, 25, 50, 75, 90, 95, 99)
_RLI_MILESTONE_COLORS = ('#888888', '#666666', '#c0392b', '#8e44ad')


def _rli_next_milestones(record):
    """[(score, label, color)] for the round levels above `record`, at most four."""
    ahead = [v for v in _RLI_MILESTONE_LEVELS if v > record]
    return [(v, f"RLI {v}%", c) for v, c in zip(ahead, _RLI_MILESTONE_COLORS)]


_RLI_RESET_KEYS = [
    "rli_custom_dt_lo", "rli_custom_dt_hi",
    "rli_custom_pos_lo", "rli_custom_pos_hi",
    "rli_piecewise_n_seg", "rli_bp1_select",
    "rli_bp2_select", "rli_custom_dt_dist",
    "rli_custom_pos_dist",
    "rli_superexp_halflife",
    "rli_superexp_dt_floor", "rli_superexp_dt_ci_lo",
    "rli_superexp_dt_ci_hi", "rli_superexp_pos_lo",
    "rli_superexp_pos_hi",
    "rli_proj_basis", "rli_milestones", "rli_labels",
    "rli_log_scale", "_rli_proj_as_of", "rli_end_year",
    "_rli_seg_config",
]

_RLI_DEFAULTS = {
    "rli_proj_basis": "Linear (logit)",
    "rli_piecewise_n_seg": 1,
    "rli_custom_dt_dist": "Lognormal",
    "rli_custom_pos_dist": "Normal",
    "rli_milestones": True,
    "rli_labels": True,
    "rli_log_scale": False,
    "rli_end_year": _default_end_year([m['date'] for m in datasets.rli_frontier_all()]),
}


def _rli_score_at(elapsed_days, start_logit, logit_slopes, record, superexp=False, hl=None,
                  slope_floor_val=None):
    """Each draw's RLI score (%) `elapsed_days` on, floored at the measured `record`."""
    if superexp and hl is not None:
        if slope_floor_val is not None and slope_floor_val > 0:
            t_cap = np.where(logit_slopes < slope_floor_val, hl * np.log2(slope_floor_val / logit_slopes), 0.0)
            se_phase = np.minimum(elapsed_days, t_cap)
            logit_se = (hl / np.log(2)) * logit_slopes * (2**(se_phase / hl) - 1)
            logit_lin = np.maximum(elapsed_days - t_cap, 0) * slope_floor_val
            logit_total = logit_se + logit_lin
        else:
            logit_total = (hl / np.log(2)) * logit_slopes * (2**(elapsed_days / hl) - 1)
    else:
        logit_total = elapsed_days * logit_slopes
    # The frontier is a running max: no reading falls below the measured
    # record, though the start draws below it (`_rli_start_interval`).
    return np.maximum(_inv_logit(start_logit + logit_total) * 100, record)


def _rli_days_to(logit_needed, logit_slopes, superexp, hl, dt_floor):
    """Days each draw takes to gain `logit_needed` in log-odds, never negative."""
    if superexp and hl is not None:
        slope_fl = np.log(2) / dt_floor
        t_cap = np.where(logit_slopes < slope_fl, hl * np.log2(slope_fl / logit_slopes), 0.0)
        logit_at_cap = (hl / np.log(2)) * logit_slopes * (2**(t_cap / hl) - 1)
        arg = 1 + logit_needed * np.log(2) / (logit_slopes * hl)
        arg = np.maximum(arg, 1e-10)
        days_se_only = hl * np.log2(arg)
        leftover = np.maximum(logit_needed - logit_at_cap, 0)
        days_with_floor = t_cap + leftover / slope_fl
        days_to = np.where(logit_needed <= logit_at_cap, days_se_only, days_with_floor)
    else:
        days_to = logit_needed / logit_slopes
    return np.maximum(days_to, 0)


def _rli_cards_and_tables(cards, cfg, draws, rli_current, rli_milestones):
    """The score cards (in `cards`, above the chart) and *Milestone details*."""
    rli_current_score = rli_current['rli_score']
    rli_proj_logit_slope, rli_proj_start_logit = draws['slope'], draws['start']
    rli_is_superexp, rli_superexp_halflife = cfg['superexp'], cfg['halflife']
    rli_superexp_dt_floor = cfg['dt_floor']
    # ── Projections row ───────────────────────────────────────────────────
    rli_start_logit = rli_proj_start_logit
    eoy_targets = _fc_card_targets()
    _rli_slope_floor = np.log(2) / rli_superexp_dt_floor if rli_is_superexp else None

    def _proj_rli_at(elapsed_days):
        """Each draw's RLI score (%) `elapsed_days` after the current model."""
        return _rli_score_at(elapsed_days, rli_start_logit, rli_proj_logit_slope,
                             rli_current_score, rli_is_superexp, rli_superexp_halflife,
                             _rli_slope_floor)

    def _show_card(label, display_s, p10_s, p90_s, measured, _date):
        st.metric(label=label, value=f"{display_s:.1f}%")
        st.caption("measured" if measured
                   else f"80% CI: {p10_s:.1f}% \u2013 {p90_s:.1f}%")

    _fc_cards(cards, rli_current, rli_current['name'], eoy_targets, _proj_rli_at,
              rli_current_score, _show_card)

    rli_milestone_thresholds = [(s, l) for s, l, _c in rli_milestones]
    _fc_milestone_tables(
        _fc_prob_rows(rli_milestone_thresholds, eoy_targets, rli_current['date'], _proj_rli_at),
        [_fc_arrival_row(ms_label, _rli_days_to(
            _logit(score_threshold / 100) - rli_start_logit, rli_proj_logit_slope,
            rli_is_superexp, rli_superexp_halflife, rli_superexp_dt_floor),
            rli_current['date'], score_threshold <= rli_current_score)
         for score_threshold, ms_label in rli_milestone_thresholds])


def render_rli():
    _init_tab_state("_reset_rli", _RLI_RESET_KEYS, _RLI_DEFAULTS)

    # ── RLI Sidebar controls ─────────────────────────────────────────────
    with st.sidebar:
        st.header("RLI Projection")

        cfg = _rli_projection_controls(
            "rli", basis_help="All projections use logit-space fitting to keep scores bounded 0–100%.",
            expander="Advanced options", start_label="Pos CI",
            start_help="Where the frontier stands at its newest record, 80% range. Default: "
                       "the newest record averaged with the one before carried on the "
                       "trend, widened by how far releases scatter around it.",
            se_start_label="Pos CI")
        rli_proj_as_of_name, rli_proj_as_of_idx = cfg['as_of_name'], cfg['as_of_idx']

        st.markdown("---")
        rli_show_milestones = st.toggle("Milestones", key="rli_milestones")
        rli_show_labels = st.toggle("Labels", key="rli_labels")
        rli_use_log_scale = st.toggle("Log scale", key="rli_log_scale")

        st.markdown("---")
        with st.expander("Projection range"):
            st.selectbox(
                "Project as of",
                datasets.rli_frontier_names(),
                index=datasets.rli_frontier_names().index(rli_proj_as_of_name),
                key='_rli_proj_as_of',
                help="Backtest: project from an earlier model's vantage point.",
            )
            _rli_end_year = st.radio(
                "Project through", _end_year_options(),
                horizontal=True, key="rli_end_year")

    # ── The projection's draws ───────────────────────────────────────────
    draws = _rli_projection_draws(cfg)
    rli_frontier_used, base_date, n_used = draws['used'], draws['base_date'], draws['n_used']
    days_used, logit_used = draws['days_used'], draws['logit_used']
    rli_proj_basis, rli_is_superexp = cfg['basis'], cfg['superexp']
    rli_piecewise_n_segments, rli_piecewise_breakpoints = cfg['n_segments'], cfg['breakpoints']
    rli_custom_dt_lo, rli_custom_dt_hi = cfg['dt_lo'], cfg['dt_hi']
    rli_superexp_halflife = cfg['halflife']
    rli_superexp_dt_ci_lo, rli_superexp_dt_ci_hi = cfg['se_dt_lo'], cfg['se_dt_hi']
    rli_proj_dt = draws['dt']
    if rli_is_superexp:
        _rli_se_A, _rli_se_K = draws['se_A'], draws['se_K']
        rli_superexp_dt_fitted = draws['se_dt_fitted']

    # ── Current SOTA ──────────────────────────────────────────────────────
    rli_current = rli_frontier_used[-1]
    rli_current_score = rli_current['rli_score']

    # ── Build trajectories ────────────────────────────────────────────────
    proj_end_date = _proj_end(_rli_end_year, rli_current['date'])
    proj_days_arr, proj_dates = _fc_proj_grid(proj_end_date, rli_current['date'])

    all_logit_traj = _rli_logit_trajectories(cfg, draws, proj_days_arr)

    # Convert to percentage space, floored at the record as the cards are.
    all_trajectories = np.maximum(_inv_logit(all_logit_traj) * 100, rli_current_score)
    rli_median_traj = np.median(all_trajectories, axis=0)

    pct5 = np.percentile(all_trajectories, 5, axis=0)
    pct10 = np.percentile(all_trajectories, 10, axis=0)
    pct25 = np.percentile(all_trajectories, 25, axis=0)
    pct75 = np.percentile(all_trajectories, 75, axis=0)
    pct90 = np.percentile(all_trajectories, 90, axis=0)
    pct95 = np.percentile(all_trajectories, 95, axis=0)

    fig = go.Figure()

    # --- Fan bands ---
    _add_fan_bands(fig, proj_dates, [(pct5, pct95), (pct10, pct90), (pct25, pct75)], "52,152,219")

    # --- Trend line (in logit space, converted back) ---
    def _rli_curve(base_dt, days, logit):
        """A trend line's (dates, scores %, hovers) from logits by day."""
        y_trend = _inv_logit(logit) * 100
        dates = [base_dt + timedelta(days=int(d)) for d in days]
        return dates, y_trend.tolist(), [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%"
                                         for dt, y in zip(dates, y_trend)]

    def _rli_add_median(name):
        """The projection line: the fan's median, from its blended start."""
        hover_proj = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%"
                      for dt, y in zip(proj_dates, rli_median_traj)]
        _fc_add_trend(fig, proj_dates, rli_median_traj.tolist(), hover_proj, name, 'proj')

    if rli_proj_basis in ("Linear (logit)", "Piecewise linear (logit)"):
        _rli_pw = rli_piecewise_n_segments >= 2
        _rli_segments = (_piecewise_segments(_breakpoint_positions(
            [m['name'] for m in rli_frontier_used], rli_piecewise_breakpoints), n_used)
            if _rli_pw else [slice(None)])
        _last = _fc_add_segment_fits(
            fig, _rli_segments, days_used,
            lambda idx: fit_line(days_used[idx], logit_used[idx]),
            lambda params: f"2× odds:{(np.log(2) / params[1] if params[1] > 0 else float('inf')):.0f}d",
            _rli_curve, base_date, _rli_pw)
        if _last is not None:
            _user_dt_center = float(np.median(rli_proj_dt))
            _rli_add_median(f'Projection (2× odds:{_user_dt_center:.0f}d, CI {rli_custom_dt_lo}\u2013{rli_custom_dt_hi}d)')
    elif rli_proj_basis == "Superexponential (logit)":
        # Historical portion: fit curve through data
        d_start = int(days_used[0])
        d_last = int(days_used[-1])
        days_hist = np.arange(d_start, d_last + 1, 1)
        dates_hist, y_hist, hover_hist = _rli_curve(
            base_date, days_hist, _rli_se_A + _rli_se_K * 2 ** (days_hist / rli_superexp_halflife))
        _fc_add_trend(fig, dates_hist, y_hist, hover_hist,
                      f'Superexp fit (2× odds:{rli_superexp_dt_fitted:.0f}d, HL={rli_superexp_halflife}d)')
        _rli_user_dt = float(np.median(rli_proj_dt))
        _rli_add_median(f'Projection (2× odds:{_rli_user_dt:.0f}d, CI {rli_superexp_dt_ci_lo}\u2013{rli_superexp_dt_ci_hi}d)')

    # --- Milestone hlines ---
    _rli_milestones = _rli_next_milestones(datasets.rli_frontier_all()[-1]['rli_score'])
    if rli_show_milestones:
        x_lo = datasets.rli_all()[0]['date'] - timedelta(days=30)
        x_hi = proj_end_date
        for score_val, label, color in _rli_milestones:
            _add_level_line(fig, score_val, label, color, x_lo, x_hi)

    _add_today_vline(fig)

    # --- Backtesting ---
    rli_is_backtesting, rli_backtest_results, _rli_bt_lookup = _fc_backtest(
        datasets.rli_frontier_all(), rli_proj_as_of_idx, all_trajectories, rli_current['date'],
        proj_end_date, lambda m: m['rli_score'], lambda m: m['name'])

    # --- Data points ---
    for m in datasets.rli_all():
        if m['is_frontier']:
            continue
        hover = f"{m['name']}<br>{m['date'].strftime('%b %d, %Y')}<br>RLI: {m['rli_score']:.2f}%"
        _fc_add_also_ran(fig, m['date'], m['rli_score'], hover, name=m['name'],
                         show_labels=rli_show_labels)

    for idx_m, m in enumerate(datasets.rli_frontier_all()):
        hover = f"{m['name']}<br>{m['date'].strftime('%b %d, %Y')}<br>RLI: {m['rli_score']:.2f}%"
        _fc_add_frontier_point(fig, m['date'], m['rli_score'], m['name'], hover, 'top right',
                               rli_show_labels, used=idx_m <= rli_proj_as_of_idx,
                               selected=idx_m == rli_proj_as_of_idx,
                               bt=_rli_bt_lookup.get(m['name']))

    # --- Backtest overlay ---
    if rli_is_backtesting and rli_backtest_results:
        _add_backtest_traces(fig, rli_backtest_results, rli_current['date'])

    # --- Layout ---
    if rli_use_log_scale:
        _rli_y_min_data = min(m['rli_score'] for m in datasets.rli_all())
        y_min = _rli_y_min_data * 0.5
        y_max = min(max(pct95[-1], max(m['rli_score'] for m in datasets.rli_all()) + 2, 55) + 5, 105)
        yaxis_cfg = _fc_yaxis("RLI Score (%, log scale)", [np.log10(y_min), np.log10(y_max)],
                              type='log', ticksuffix='%')
    else:
        y_max = min(max(pct95[-1], max(m['rli_score'] for m in datasets.rli_all()) + 2, 55) + 5, 105)
        yaxis_cfg = _fc_yaxis("RLI Score (%)", [0, y_max], ticksuffix='%')
    _fc_layout(fig, [datasets.rli_all()[0]['date'] - timedelta(days=30),
                     proj_end_date + timedelta(days=30)], yaxis_cfg)

    # ── Render chart + metrics ──────────────────────────────────────────────
    _tab_intro(
        "Remote Labor Index",
        "**How much paid remote work can AI already do?** The Remote Labor Index "
        "scores the share of real freelance projects an AI completes to a standard "
        "a client would accept. Scores are fitted in log-odds, so the trend slows "
        "as it nears 100%.",
        through=[("Remote Labor Index", _newest(m['date'] for m in datasets.rli_all()))])
    cards = st.container()   # the cards are computed after the chart, shown above it
    st.plotly_chart(_tf(fig), width="stretch")
    if rli_is_backtesting and rli_backtest_results:
        _backtest_summary(rli_backtest_results)

    _rli_cards_and_tables(cards, cfg, draws, rli_current, _rli_milestones)

    _fn_caption(
        "RLI = Remote Labor Index (remotelabor.ai), fitted in logit space. "
        "These are projections, not forecasts.",
        ("fitted in logit space", "Which keeps projected scores bounded "
                                  "0\u2013100%."),
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))
