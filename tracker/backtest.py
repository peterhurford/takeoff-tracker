"""Backtesting: how later models landed in the bands projected from an earlier vantage point."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st


def _backtest_stats(future_models, all_trajectories, proj_start_date, proj_end_date,
                    get_value, get_name):
    """Compute backtest statistics for future frontier models vs. projected trajectories."""
    results = []
    for m in future_models:
        if m['date'] <= proj_start_date or m['date'] > proj_end_date:
            continue
        day_idx = (m['date'] - proj_start_date).days
        if day_idx < 0 or day_idx >= all_trajectories.shape[1]:
            continue
        traj_col = all_trajectories[:, day_idx]
        val = get_value(m)
        pctile = float(np.mean(traj_col <= val) * 100)
        p5, p10, p25, p75, p90, p95 = np.percentile(traj_col, [5, 10, 25, 75, 90, 95])
        results.append({
            'model': m, 'name': get_name(m), 'date': m['date'], 'value': val,
            'percentile': pctile,
            'within_50': bool(p25 <= val <= p75),
            'within_80': bool(p10 <= val <= p90),
            'within_90': bool(p5 <= val <= p95),
        })
    return results


def _bt_color_for(r):
    """Return color for a backtest result based on CI band membership."""
    if r['within_50']:
        return '#27ae60'
    if r['within_80']:
        return '#f1c40f'
    if r['within_90']:
        return '#e67e22'
    return '#e74c3c'


def _add_backtest_traces(fig, backtest_results, proj_start_date, yconv=None):
    """Add cutoff line and actual trajectory line to a plotly figure."""
    _yc = yconv if yconv else (lambda x: x)
    # Cutoff line
    fig.add_vline(
        x=proj_start_date,
        line=dict(color='#e67e22', width=2, dash='dash'),
        opacity=0.8,
    )
    fig.add_annotation(
        x=proj_start_date, y=1.0, yref='paper',
        text='  Projection start', showarrow=False, textangle=-90,
        font=dict(size=10, color='#e67e22'),
        xanchor='right', yanchor='top',
    )
    # Actual trajectory line
    if len(backtest_results) >= 2:
        dates = [r['date'] for r in backtest_results]
        values = [_yc(r['value']) for r in backtest_results]
        fig.add_trace(go.Scatter(
            x=dates, y=values,
            mode='lines',
            line=dict(color='#27ae60', width=2, dash='dash'),
            name='Actual trajectory',
            hoverinfo='skip', showlegend=True,
        ))


def _backtest_summary(backtest_results):
    """Show st.info() summary bar for backtest results."""
    if not backtest_results:
        return
    n = len(backtest_results)
    n_50 = sum(1 for r in backtest_results if r['within_50'])
    n_80 = sum(1 for r in backtest_results if r['within_80'])
    n_90 = sum(1 for r in backtest_results if r['within_90'])
    mean_pct = np.mean([r['percentile'] for r in backtest_results])
    st.info(
        f"**Backtest: {n} future models.** "
        f"Within 50% CI: {n_50}/{n} | "
        f"Within 80% CI: {n_80}/{n} | "
        f"Within 90% CI: {n_90}/{n} | "
        f"Mean percentile: {mean_pct:.0f}%"
    )
