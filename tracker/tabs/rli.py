"""The Remote Labor Index tab (`render_rli`)."""

from datetime import datetime, timedelta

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
    _card_targets, _default_end_year, _end_year_options, _proj_end,
)
from tracker.today_forward import _add_today_vline, _tf
from tracker.backtest import _add_backtest_traces, _backtest_stats, _backtest_summary, _bt_color_for
from tracker.projection import _add_fan_bands, _breakpoint_positions, _init_tab_state, _piecewise_segments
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
    rli_superexp_halflife, rli_superexp_dt_floor = cfg['halflife'], cfg['dt_floor']
    rli_superexp_dt_ci_lo, rli_superexp_dt_ci_hi = cfg['se_dt_lo'], cfg['se_dt_hi']
    rli_proj_dt, rli_proj_logit_slope, rli_proj_start_logit = draws['dt'], draws['slope'], draws['start']
    if rli_is_superexp:
        _rli_se_A, _rli_se_K = draws['se_A'], draws['se_K']
        rli_superexp_dt_fitted = draws['se_dt_fitted']

    # ── Current SOTA ──────────────────────────────────────────────────────
    rli_current = rli_frontier_used[-1]
    rli_current_score = rli_current['rli_score']

    # ── Build trajectories ────────────────────────────────────────────────
    proj_end_date = _proj_end(_rli_end_year, rli_current['date'])
    proj_n_days = (proj_end_date - rli_current['date']).days + 1
    proj_days_arr = np.arange(0, proj_n_days, 1)
    proj_dates = [rli_current['date'] + timedelta(days=int(d)) for d in proj_days_arr]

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
    if rli_proj_basis in ("Linear (logit)", "Piecewise linear (logit)"):
        _seg_colors = ['#e74c3c', '#f39c12', '#27ae60']
        if rli_piecewise_n_segments >= 2:
            _rli_bp_names_used = [m['name'] for m in rli_frontier_used]
            _rli_break_idxs = _breakpoint_positions(_rli_bp_names_used, rli_piecewise_breakpoints)
            _rli_segments = _piecewise_segments(_rli_break_idxs, n_used)
            for si, seg_idx in enumerate(_rli_segments):
                if len(seg_idx) < 2:
                    continue
                seg_params = fit_line(days_used[seg_idx], logit_used[seg_idx])
                seg_dt = np.log(2) / seg_params[1] if seg_params[1] > 0 else float('inf')
                is_last = (si == len(_rli_segments) - 1)
                if is_last:
                    # Historical portion: OLS through data points
                    d0 = int(days_used[seg_idx[0]])
                    d_last = int(days_used[seg_idx[-1]])
                    days_range = np.arange(d0, d_last + 1, 1)
                    logit_trend = seg_params[0] + seg_params[1] * days_range
                    y_trend = _inv_logit(logit_trend) * 100
                    dates_seg = [base_date + timedelta(days=int(d)) for d in days_range]
                    hover_seg = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%" for dt, y in zip(dates_seg, y_trend)]
                    fig.add_trace(go.Scatter(
                        x=dates_seg, y=y_trend.tolist(),
                        mode='lines', line=dict(color='#2c3e50', width=2.5),
                        name=f'Segment {si+1} (2× odds:{seg_dt:.0f}d)',
                        hovertext=hover_seg, hoverinfo='text',
                    ))
                    # Projected portion: the fan's median, from its blended start
                    _user_dt_center = float(np.median(rli_proj_dt))
                    y_proj = rli_median_traj
                    dates_proj = proj_dates
                    hover_proj = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%" for dt, y in zip(dates_proj, y_proj)]
                    fig.add_trace(go.Scatter(
                        x=dates_proj, y=y_proj.tolist(),
                        mode='lines', line=dict(color='#2980b9', width=2.5),
                        name=f'Projection (2× odds:{_user_dt_center:.0f}d, CI {rli_custom_dt_lo}\u2013{rli_custom_dt_hi}d)',
                        hovertext=hover_proj, hoverinfo='text',
                    ))
                else:
                    d0 = int(days_used[seg_idx[0]])
                    d1 = int(days_used[seg_idx[-1]])
                    days_range = np.arange(d0, d1 + 1, 1)
                    logit_trend = seg_params[0] + seg_params[1] * days_range
                    y_trend = _inv_logit(logit_trend) * 100
                    dates_seg = [base_date + timedelta(days=int(d)) for d in days_range]
                    hover_seg = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%" for dt, y in zip(dates_seg, y_trend)]
                    fig.add_trace(go.Scatter(
                        x=dates_seg, y=y_trend.tolist(),
                        mode='lines', line=dict(color=_seg_colors[si % len(_seg_colors)], width=2, dash='dash'),
                        name=f'Segment {si+1} (2× odds:{seg_dt:.0f}d)',
                        hovertext=hover_seg, hoverinfo='text',
                    ))
        else:
            rli_ols_params = fit_line(days_used, logit_used)
            rli_ols_dt = np.log(2) / rli_ols_params[1] if rli_ols_params[1] > 0 else float('inf')
            # Historical portion: OLS through data points
            d0 = int(days_used[0])
            d_last = int(days_used[-1])
            days_range = np.arange(d0, d_last + 1, 1)
            logit_trend = rli_ols_params[0] + rli_ols_params[1] * days_range
            y_trend = _inv_logit(logit_trend) * 100
            dates_seg = [base_date + timedelta(days=int(d)) for d in days_range]
            hover_seg = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%" for dt, y in zip(dates_seg, y_trend)]
            fig.add_trace(go.Scatter(
                x=dates_seg, y=y_trend.tolist(),
                mode='lines', line=dict(color='#2c3e50', width=2.5),
                name=f'OLS trend (2× odds:{rli_ols_dt:.0f}d)',
                hovertext=hover_seg, hoverinfo='text',
            ))
            # Projected portion: the fan's median, from its blended start
            _user_dt_center = float(np.median(rli_proj_dt))
            y_proj = rli_median_traj
            dates_proj = proj_dates
            hover_proj = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%" for dt, y in zip(dates_proj, y_proj)]
            fig.add_trace(go.Scatter(
                x=dates_proj, y=y_proj.tolist(),
                mode='lines', line=dict(color='#2980b9', width=2.5),
                name=f'Projection (2× odds:{_user_dt_center:.0f}d, CI {rli_custom_dt_lo}\u2013{rli_custom_dt_hi}d)',
                hovertext=hover_proj, hoverinfo='text',
            ))
    elif rli_proj_basis == "Superexponential (logit)":
        # Historical portion: fit curve through data
        d_start = int(days_used[0])
        d_last = int(days_used[-1])
        days_hist = np.arange(d_start, d_last + 1, 1)
        logit_hist = _rli_se_A + _rli_se_K * 2 ** (days_hist / rli_superexp_halflife)
        y_hist = _inv_logit(logit_hist) * 100
        dates_hist = [base_date + timedelta(days=int(d)) for d in days_hist]
        hover_hist = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%" for dt, y in zip(dates_hist, y_hist)]
        fig.add_trace(go.Scatter(
            x=dates_hist, y=y_hist.tolist(),
            mode='lines', line=dict(color='#2c3e50', width=2.5),
            name=f'Superexp fit (2× odds:{rli_superexp_dt_fitted:.0f}d, HL={rli_superexp_halflife}d)',
            hovertext=hover_hist, hoverinfo='text',
        ))
        # Projected portion: the fan's median
        _rli_user_dt = float(np.median(rli_proj_dt))
        y_proj = rli_median_traj
        dates_proj = proj_dates
        hover_proj = [f"{dt.strftime('%b %d, %Y')}<br>Trend: {y:.2f}%" for dt, y in zip(dates_proj, y_proj)]
        fig.add_trace(go.Scatter(
            x=dates_proj, y=y_proj.tolist(),
            mode='lines', line=dict(color='#2980b9', width=2.5),
            name=f'Projection (2× odds:{_rli_user_dt:.0f}d, CI {rli_superexp_dt_ci_lo}\u2013{rli_superexp_dt_ci_hi}d)',
            hovertext=hover_proj, hoverinfo='text',
        ))

    # --- Milestone hlines ---
    _rli_milestones = _rli_next_milestones(datasets.rli_frontier_all()[-1]['rli_score'])
    if rli_show_milestones:
        x_lo = datasets.rli_all()[0]['date'] - timedelta(days=30)
        x_hi = proj_end_date
        for score_val, label, color in _rli_milestones:
            fig.add_trace(go.Scatter(
                x=[x_lo, x_hi], y=[score_val, score_val],
                mode='lines', line=dict(color=color, width=1.2, dash='dot'),
                hoverinfo='skip', showlegend=False,
            ))
            fig.add_annotation(
                x=1.0, xref='paper', y=score_val, text=f"  {label}",
                showarrow=False, xanchor='left', yanchor='middle',
                font=dict(size=10, color=color))


    _add_today_vline(fig)

    # --- Backtesting ---
    rli_is_backtesting = rli_proj_as_of_idx < len(datasets.rli_frontier_all()) - 1
    rli_backtest_results = []
    _rli_bt_lookup = {}
    if rli_is_backtesting:
        _rli_bt_future = datasets.rli_frontier_all()[rli_proj_as_of_idx + 1:]
        rli_backtest_results = _backtest_stats(
            _rli_bt_future, all_trajectories, rli_current['date'], proj_end_date,
            lambda m: m['rli_score'],
            lambda m: m['name'],
        )
        _rli_bt_lookup = {r['name']: r for r in rli_backtest_results}

    # --- Data points ---
    for m in datasets.rli_all():
        if m['is_frontier']:
            continue
        hover = f"{m['name']}<br>{m['date'].strftime('%b %d, %Y')}<br>RLI: {m['rli_score']:.2f}%"
        fig.add_trace(go.Scatter(
            x=[m['date']], y=[m['rli_score']],
            mode='markers' + ('+text' if rli_show_labels else ''),
            marker=dict(color='#aaaaaa', size=6, symbol='circle-open',
                        line=dict(color='#bbbbbb', width=1)),
            text=[m['name']] if rli_show_labels else None,
            textposition='top right',
            textfont=dict(size=8, color='#bbbbbb'),
            hovertext=hover, hoverinfo='text', showlegend=False,
        ))

    for idx_m, m in enumerate(datasets.rli_frontier_all()):
        is_used = idx_m <= rli_proj_as_of_idx
        is_selected = idx_m == rli_proj_as_of_idx
        hover = f"{m['name']}<br>{m['date'].strftime('%b %d, %Y')}<br>RLI: {m['rli_score']:.2f}%"

        if is_used:
            color = '#e74c3c' if is_selected else '#4F8DFD'
            sym = 'star' if is_selected else 'circle'
            sz = 14 if is_selected else 10
            fig.add_trace(go.Scatter(
                x=[m['date']], y=[m['rli_score']],
                mode='markers' + ('+text' if rli_show_labels else ''),
                marker=dict(color=color, size=sz, symbol=sym,
                            line=dict(color='white', width=1)),
                text=[m['name']] if rli_show_labels else None,
                textposition='top right',
                textfont=dict(size=9, color='#c0392b' if is_selected else '#1a1a2e'),
                hovertext=hover, hoverinfo='text', showlegend=False,
            ))
        else:
            _rli_bt_name = m['name']
            if rli_is_backtesting and _rli_bt_name in _rli_bt_lookup:
                r = _rli_bt_lookup[_rli_bt_name]
                _btc = _bt_color_for(r)
                _bt_label = f"{_rli_bt_name} (p{r['percentile']:.0f})"
                fig.add_trace(go.Scatter(
                    x=[m['date']], y=[m['rli_score']],
                    mode='markers+text',
                    marker=dict(color=_btc, size=12, symbol='diamond',
                                line=dict(color='white', width=1)),
                    text=[_bt_label],
                    textposition='top right',
                    textfont=dict(size=9, color=_btc),
                    hovertext=hover + f"<br>Percentile: {r['percentile']:.0f}%",
                    hoverinfo='text', showlegend=False,
                ))
            else:
                fig.add_trace(go.Scatter(
                    x=[m['date']], y=[m['rli_score']],
                    mode='markers' + ('+text' if rli_show_labels else ''),
                    marker=dict(color='#aaaaaa', size=10, symbol='circle-open',
                                line=dict(color='#777777', width=2)),
                    text=[m['name']] if rli_show_labels else None,
                    textposition='top right',
                    textfont=dict(size=9, color='#999999'),
                    hovertext=hover, hoverinfo='text', showlegend=False,
                ))

    # --- Backtest overlay ---
    if rli_is_backtesting and rli_backtest_results:
        _add_backtest_traces(fig, rli_backtest_results, rli_current['date'])

    # --- Layout ---
    if rli_use_log_scale:
        _rli_y_min_data = min(m['rli_score'] for m in datasets.rli_all())
        y_min = _rli_y_min_data * 0.5
        y_max = min(max(pct95[-1], max(m['rli_score'] for m in datasets.rli_all()) + 2, 55) + 5, 105)
        yaxis_cfg = dict(
            title="RLI Score (%, log scale)",
            type='log',
            range=[np.log10(y_min), np.log10(y_max)],
            gridcolor='rgba(0,0,0,0.1)',
            zeroline=False,
            ticksuffix='%',
            tickfont=dict(color='#1a1a2e'),
            title_font=dict(color='#1a1a2e'),
        )
    else:
        y_max = min(max(pct95[-1], max(m['rli_score'] for m in datasets.rli_all()) + 2, 55) + 5, 105)
        yaxis_cfg = dict(
            title="RLI Score (%)",
            range=[0, y_max],
            gridcolor='rgba(0,0,0,0.1)',
            zeroline=False,
            ticksuffix='%',
            tickfont=dict(color='#1a1a2e'),
            title_font=dict(color='#1a1a2e'),
        )

    fig.update_layout(
        height=650,
        margin=dict(l=50, r=140, t=50, b=40),
        font=dict(color='#1a1a2e'),
        xaxis=dict(
            range=[datasets.rli_all()[0]['date'] - timedelta(days=30),
                   proj_end_date + timedelta(days=30)],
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

    # ── Projections row ───────────────────────────────────────────────────
    rli_start_logit = rli_proj_start_logit
    rli_current_label = rli_current['name']

    eoy_targets = [
        ("Projected today", datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)),
    ] + _card_targets()

    def _proj_rli_at(elapsed_days, start_logit, logit_slopes, superexp=False, hl=None, slope_floor_val=None):
        """Project RLI score forward by elapsed_days. Returns percentage (0-100)."""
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
        return np.maximum(_inv_logit(start_logit + logit_total) * 100, rli_current_score)

    _rli_slope_floor = np.log(2) / rli_superexp_dt_floor if rli_is_superexp else None

    all_targets = [
        (f"{rli_current_label} ({rli_current['date'].strftime('%b %Y')})", rli_current['date']),
    ] + eoy_targets
    n_all_cols = len(all_targets)
    cols = cards.columns([1.2] + [1] * (n_all_cols - 1))
    for col, (label, target_date) in zip(cols, all_targets):
        elapsed = (target_date - rli_current['date']).days
        proj_scores = _proj_rli_at(
            elapsed, rli_start_logit, rli_proj_logit_slope,
            rli_is_superexp, rli_superexp_halflife, _rli_slope_floor)
        p10_s, p50_s, p90_s = np.percentile(proj_scores, [10, 50, 90])
        display_s = rli_current_score if elapsed == 0 else p50_s
        with col:
            st.metric(label=label, value=f"{display_s:.1f}%")
            st.caption("measured" if elapsed == 0
                       else f"80% CI: {p10_s:.1f}% \u2013 {p90_s:.1f}%")

    # Milestone tables
    rli_milestone_thresholds = [(s, l) for s, l, _c in _rli_milestones]

    with st.expander("Milestone details"):
        tcol1, tcol2 = st.columns(2)

        with tcol1:
            st.markdown("**Probabilities**")
            rows = []
            for score_threshold, ms_label in rli_milestone_thresholds:
                row = {"Milestone": ms_label}
                for eoy_label, target_date in eoy_targets:
                    elapsed = (target_date - rli_current['date']).days
                    proj_scores = _proj_rli_at(
                        elapsed, rli_start_logit, rli_proj_logit_slope,
                        rli_is_superexp, rli_superexp_halflife, _rli_slope_floor)
                    prob = np.mean(proj_scores >= score_threshold) * 100
                    row[eoy_label] = f"{prob:.0f}%"
                rows.append(row)
            st.table(rows)

        with tcol2:
            st.markdown("**Estimated arrival**")
            arrival_rows = []
            # For arrival estimates, simulate forward in time
            for score_threshold, ms_label in rli_milestone_thresholds:
                logit_threshold = _logit(score_threshold / 100)
                logit_needed = logit_threshold - rli_start_logit
                if rli_is_superexp and rli_superexp_halflife is not None:
                    slope_fl = np.log(2) / rli_superexp_dt_floor
                    t_cap = np.where(rli_proj_logit_slope < slope_fl,
                                     rli_superexp_halflife * np.log2(slope_fl / rli_proj_logit_slope), 0.0)
                    logit_at_cap = (rli_superexp_halflife / np.log(2)) * rli_proj_logit_slope * (2**(t_cap / rli_superexp_halflife) - 1)
                    arg = 1 + logit_needed * np.log(2) / (rli_proj_logit_slope * rli_superexp_halflife)
                    arg = np.maximum(arg, 1e-10)
                    days_se_only = rli_superexp_halflife * np.log2(arg)
                    leftover = np.maximum(logit_needed - logit_at_cap, 0)
                    days_with_floor = t_cap + leftover / slope_fl
                    days_to = np.where(logit_needed <= logit_at_cap, days_se_only, days_with_floor)
                else:
                    days_to = logit_needed / rli_proj_logit_slope
                days_to = np.maximum(days_to, 0)
                if score_threshold <= rli_current_score:
                    days_to = np.zeros_like(days_to)   # already measured
                p10_d, p50_d, p90_d = np.percentile(days_to, [10, 50, 90])
                med_date = rli_current['date'] + timedelta(days=max(p50_d, 0))
                early_date = rli_current['date'] + timedelta(days=max(p10_d, 0))
                late_date = rli_current['date'] + timedelta(days=max(p90_d, 0))
                arrival_rows.append({
                    "Milestone": ms_label,
                    "Median": med_date.strftime('%b %Y'),
                    "80% CI": f"{early_date.strftime('%b %Y')} \u2013 {late_date.strftime('%b %Y')}",
                })
            st.table(arrival_rows)

    _fn_caption(
        "RLI = Remote Labor Index (remotelabor.ai), fitted in logit space. "
        "These are projections, not forecasts.",
        ("fitted in logit space", "Which keeps projected scores bounded "
                                  "0\u2013100%."),
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))
