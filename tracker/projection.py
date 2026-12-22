"""Pieces every projection tab shares: tab state, piecewise segments and
breakpoints, the superexponential fit, the trend sampler, trajectories, fan
bands, trend lines, level lines, frontier markers, backtests, cards and the
milestone tables. The `_fc_` helpers are the forecast tabs' (METR, ECI, RLI,
Revenue, Employment) common skeleton.

Each helper keeps the tabs' arithmetic order, so a tab's numbers are
bit-identical through it.
"""

from datetime import timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker.backtest import _backtest_stats, _bt_color_for
from tracker.dates import _today
from tracker.stats import (
    _log_lognormal_from_ci, _lognormal_from_ci, _normal_from_ci, fit_line, superexp_trajectory,
)
from tracker.widgets import _card_targets


def _init_tab_state(reset_flag, reset_keys, defaults):
    """Apply a pending reset (drop every key in `reset_keys`, restore `defaults`,
    rerun), then fill in any default not yet in session state."""
    if st.session_state.pop(reset_flag, False):
        for k in reset_keys:
            st.session_state.pop(k, None)
        st.session_state.update(defaults)
        st.rerun()
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _breakpoint_positions(names, breakpoints):
    """Positions in `names` of the breakpoints it contains, in breakpoint order."""
    return [names.index(b) for b in breakpoints if b in names]


def _last_piecewise_segment(break_idxs, n):
    """Indices of the last piecewise segment: from the last breakpoint to the end."""
    return list(range(break_idxs[-1] if break_idxs else 0, n))


def _piecewise_segments(break_idxs, n):
    """Index lists of every piecewise segment; a breakpoint ends one segment and
    starts the next."""
    bounds = [0] + break_idxs + [n]
    out = []
    for si in range(len(bounds) - 1):
        end = bounds[si + 1] + 1 if si < len(bounds) - 2 else bounds[si + 1]
        out.append(list(range(bounds[si], min(end, n))))
    return out


def _superexp_fit(days, y, halflife):
    """Least-squares fit of y = A + K * 2^(days / halflife): (A, K, the 2^ terms)."""
    z = 2 ** (days / halflife)
    X = np.column_stack([np.ones_like(z), z])
    (A, K), *_ = np.linalg.lstsq(X, y, rcond=None)
    return A, K, z


def _sample_ci(dist, lo, hi, n):
    """`n` draws whose 80% interval is (lo, hi): "Log-log", "Lognormal" or Normal."""
    if dist == "Log-log":
        return _log_lognormal_from_ci(lo, hi, n)
    if dist == "Lognormal":
        return _lognormal_from_ci(lo, hi, n)
    return _normal_from_ci(lo, hi, n)


def _add_fan_bands(fig, dates, bands, rgb):
    """The 90%, 80% and 50% bands, `bands` as (lo, hi) pairs in that order, in the
    colour `rgb` ("r,g,b")."""
    for (lo, hi), alpha, label in zip(bands, ("0.10", "0.18", "0.28"),
                                      ("90% CI", "80% CI", "50% CI")):
        fig.add_trace(go.Scatter(
            x=dates + dates[::-1], y=list(hi) + list(lo[::-1]),
            fill='toself', fillcolor=f'rgba({rgb},{alpha})',
            line=dict(width=0),
            name=label, hoverinfo='skip', showlegend=True,
        ))


def _fc_add_level_trace(fig, y, color, x_lo, x_hi, width=1.2):
    """A dotted line at `y` from `x_lo` to `x_hi`, unlabelled."""
    fig.add_trace(go.Scatter(
        x=[x_lo, x_hi], y=[y, y],
        mode='lines', line=dict(color=color, width=width, dash='dot'),
        hoverinfo='skip', showlegend=False,
    ))


def _fc_add_edge_label(fig, y, label, color):
    """`label` at height `y` just past the chart's right edge."""
    fig.add_annotation(
        x=1.0, xref='paper', y=y, text=f"  {label}",
        showarrow=False, xanchor='left', yanchor='middle',
        font=dict(size=10, color=color))


def _add_level_line(fig, y, label, color, x_lo, x_hi):
    """A dotted line across the chart at `y`, labelled at the right edge."""
    _fc_add_level_trace(fig, y, color, x_lo, x_hi)
    _fc_add_edge_label(fig, y, label, color)


# ── Sidebar: breakpoints ────────────────────────────────────────────────────

def _fc_breakpoint_selects(names, n_segments, default_idx, key1, key2):
    """The piecewise breakpoints picked from `names`: the first (default at
    `default_idx()`, evaluated only when needed) for two segments, a second from
    the models after it for three."""
    breakpoints = []
    if n_segments >= 2:
        bp1 = st.selectbox("Breakpoint", names[1:],
                           index=max(0, default_idx() - 1), key=key1)
        breakpoints.append(bp1)
    if n_segments >= 3:
        remaining = names[names.index(bp1) + 1:]
        breakpoints.append(st.selectbox("Breakpoint 2", remaining[:-1],
                                        index=len(remaining[:-1]) // 2, key=key2))
    return breakpoints


def _fc_last_segment_slope(names, breakpoints, days, y):
    """The OLS slope of `y` on `days` from the last breakpoint on (from the start
    when it is not in `names`), or None with under two points there."""
    i = names.index(breakpoints[-1]) if breakpoints[-1] in names else 0
    if len(days[i:]) >= 2:
        return fit_line(days[i:], y[i:])[1]
    return None


# ── Trajectories ────────────────────────────────────────────────────────────

def _fc_proj_grid(end_date, start_date):
    """Day offsets from `start_date` through `end_date`, and their dates."""
    days = np.arange(0, (end_date - start_date).days + 1, 1)
    return days, [start_date + timedelta(days=int(d)) for d in days]


def _fc_trajectories(start, rate, days, superexp, halflife=None, floor=None):
    """Each draw's path over `days`: its `start` plus one unit per `rate` days,
    or superexponentially (`superexp_trajectory`) from that rate."""
    if superexp:
        return start[:, None] + superexp_trajectory(days, rate, halflife, floor)
    return start[:, None] + days[None, :] / rate[:, None]


def _fc_growth(elapsed, rate, superexp=False, halflife=None, floor=None):
    """Units gained in `elapsed` days at `rate` days per unit; superexponential,
    the rate doubles every `halflife` days until it reaches `floor`."""
    if superexp and halflife is not None:
        if floor is not None and floor > 0:
            t_cap = np.where(rate > floor, halflife * np.log2(rate / floor), 0.0)
            se_phase = np.minimum(elapsed, t_cap)
            gain_se = (halflife / (rate * np.log(2))) * (2**(se_phase / halflife) - 1)
            gain_lin = np.maximum(elapsed - t_cap, 0) / floor
            return gain_se + gain_lin
        return (halflife / (rate * np.log(2))) * (2**(elapsed / halflife) - 1)
    return elapsed / rate


def _fc_days_to(needed, rate, superexp=False, halflife=None, floor=None):
    """Days each draw takes to gain `needed` units: `_fc_growth` inverted, never
    negative."""
    if superexp and halflife is not None:
        t_cap = np.where(rate > floor, halflife * np.log2(rate / floor), 0.0)
        at_cap = (halflife / (rate * np.log(2))) * (2**(t_cap / halflife) - 1)
        arg = 1 + needed * rate * np.log(2) / halflife
        arg = np.maximum(arg, 1e-10)
        days_se_only = halflife * np.log2(arg)
        leftover = np.maximum(needed - at_cap, 0)
        days_with_floor = t_cap + leftover * floor
        days_to = np.where(needed <= at_cap, days_se_only, days_with_floor)
    else:
        days_to = needed * rate
    return np.maximum(days_to, 0)


# ── Chart traces ────────────────────────────────────────────────────────────

_FC_SEG_COLORS = ['#e74c3c', '#f39c12', '#27ae60']
_FC_LINE_HIT = 20        # px, diameter of a trend line's invisible hover markers
_FC_HOVER_DISTANCE = 8   # px past a marker's edge that still hovers it


def _fc_line_hit(color):
    """Trace settings that make a line hoverable without hiding the dots on it:
    invisible markers larger than a model's, because Plotly gives overlapping
    hovers to the smaller marker. Transparent, not opacity=0, which the legend
    draws faintly."""
    return dict(mode='lines+markers', hoverlabel=dict(bgcolor=color),
                marker=dict(size=_FC_LINE_HIT, color='rgba(0,0,0,0)', line=dict(width=0)))


def _fc_add_trend(fig, dates, y, hover, name, style='fit'):
    """A trend line: 'fit' (the fitted record), 'proj' (the projection) or a
    colour (an earlier piecewise segment, dashed)."""
    if style == 'fit':
        line = dict(color='#2c3e50', width=2.5)
    elif style == 'proj':
        line = dict(color='#2980b9', width=2.5)
    else:
        line = dict(color=style, width=2, dash='dash')
    fig.add_trace(go.Scatter(x=dates, y=y, line=line, name=name, hovertext=hover,
                             hoverinfo='text', **_fc_line_hit(line['color'])))


def _fc_line_curve(curve, base, params, d0, d1):
    """`curve(base, days, y)` along the line `params` from day `d0` to `d1`."""
    days = np.arange(d0, d1 + 1, 1)
    return curve(base, days, params[0] + params[1] * days)


def _fc_line_through(params, d, slope):
    """(intercept, slope) of the line at `slope` through `params`' value at day `d`."""
    at_d = params[0] + params[1] * d
    return np.array([at_d - slope * d, slope])


def _fc_add_segment_fits(fig, segments, days, fit, rate_label, curve, base, piecewise):
    """Each segment's fitted line over its own days, `fit(idx)` giving its
    (intercept, slope) and `rate_label(params)` its legend rate. Piecewise, the
    earlier segments are dashed in `_FC_SEG_COLORS` and one under two points is
    skipped; otherwise the one segment is the 'OLS trend'. Returns the last
    segment's (params, last day), or None when it was skipped."""
    last = None
    for si, idx in enumerate(segments):
        if piecewise and len(idx) < 2:
            continue
        params = fit(idx)
        label = rate_label(params)
        d0, d1 = int(days[idx][0]), int(days[idx][-1])
        is_last = si == len(segments) - 1
        dates, y, hover = _fc_line_curve(curve, base, params, d0, d1)
        _fc_add_trend(fig, dates, y, hover,
                      f'Segment {si+1} ({label})' if piecewise else f'OLS trend ({label})',
                      'fit' if is_last else _FC_SEG_COLORS[si % len(_FC_SEG_COLORS)])
        if is_last:
            last = (params, d1)
    return last


def _fc_add_also_ran(fig, date, y, hover, size=6, name=None, show_labels=False):
    """A model that never set the frontier: small, hollow grey; with `name`,
    labelled when `show_labels`."""
    text = {} if name is None else dict(
        text=[name] if show_labels else None, textposition='top right',
        textfont=dict(size=8, color='#bbbbbb'))
    fig.add_trace(go.Scatter(
        x=[date], y=[y],
        mode='markers' + ('+text' if name is not None and show_labels else ''),
        marker=dict(color='#aaaaaa', size=size, symbol='circle-open',
                    line=dict(color='#bbbbbb', width=1)),
        hovertext=hover, hoverinfo='text', showlegend=False, **text,
    ))


def _fc_add_frontier_point(fig, date, y, name, hover, textpos, show_labels,
                           used, selected=False, bt=None, color='#4F8DFD', symbol='circle'):
    """A frontier model: fitted (`used`; the as-of model a red star), else a
    backtest diamond coloured by its percentile (`bt`, its `_backtest_stats` row),
    else hollow grey."""
    if used:
        fig.add_trace(go.Scatter(
            x=[date], y=[y],
            mode='markers' + ('+text' if show_labels else ''),
            marker=dict(color='#e74c3c' if selected else color,
                        size=14 if selected else 10,
                        symbol='star' if selected else symbol,
                        line=dict(color='white', width=1)),
            text=[name] if show_labels else None,
            textposition=textpos,
            textfont=dict(size=9, color='#c0392b' if selected else '#1a1a2e'),
            hovertext=hover, hoverinfo='text', showlegend=False,
        ))
    elif bt is not None:
        btc = _bt_color_for(bt)
        fig.add_trace(go.Scatter(
            x=[date], y=[y],
            mode='markers+text',
            marker=dict(color=btc, size=12, symbol='diamond',
                        line=dict(color='white', width=1)),
            text=[f"{name} (p{bt['percentile']:.0f})"],
            textposition=textpos,
            textfont=dict(size=9, color=btc),
            hovertext=hover + f"<br>Percentile: {bt['percentile']:.0f}%",
            hoverinfo='text', showlegend=False,
        ))
    else:
        fig.add_trace(go.Scatter(
            x=[date], y=[y],
            mode='markers' + ('+text' if show_labels else ''),
            marker=dict(color='#aaaaaa', size=10, symbol='circle-open',
                        line=dict(color='#777777', width=2)),
            text=[name] if show_labels else None,
            textposition=textpos,
            textfont=dict(size=9, color='#999999'),
            hovertext=hover, hoverinfo='text', showlegend=False,
        ))


def _fc_backtest(frontier, as_of_idx, trajectories, start, end, value_of, name_of):
    """(backtesting?, `_backtest_stats` rows, rows by name) for the frontier
    models after `as_of_idx`."""
    if as_of_idx >= len(frontier) - 1:
        return False, [], {}
    results = _backtest_stats(frontier[as_of_idx + 1:], trajectories, start, end,
                              value_of, name_of)
    return True, results, {r['name']: r for r in results}


def _fc_yaxis(title, y_range, **extra):
    """A projection chart's y-axis."""
    return dict(title=title, range=y_range, **extra, gridcolor='rgba(0,0,0,0.1)',
                zeroline=False, tickfont=dict(color='#1a1a2e'),
                title_font=dict(color='#1a1a2e'))


def _fc_layout(fig, x_range, yaxis, **xaxis):
    """A projection chart's frame: 650px, legend top left, x over `x_range`."""
    fig.update_layout(
        height=650,
        margin=dict(l=50, r=140, t=50, b=40),
        font=dict(color='#1a1a2e'),
        xaxis=dict(**xaxis, range=x_range, gridcolor='rgba(0,0,0,0.1)',
                   tickfont=dict(color='#1a1a2e'), zeroline=False),
        yaxis=yaxis,
        hovermode='closest', hoverdistance=_FC_HOVER_DISTANCE,
        legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01,
                    bgcolor='rgba(255,255,255,0.95)',
                    font=dict(color='#1a1a2e')),
        plot_bgcolor='white',
        paper_bgcolor='white',
    )


# ── Cards and milestone tables ──────────────────────────────────────────────

def _fc_card_targets():
    """The cards' dates after the current model's: today, then `_card_targets()`."""
    return [("Projected today", _today())] + _card_targets()


def _fc_cards(cards, current, current_label, targets, values_at, current_value, show):
    """The current model's card, then one per target, in `cards`.
    `values_at(elapsed)` gives the draws `elapsed` days on; each card calls
    `show(label, value, p10, p90, measured, date)` with the median, or the
    measured `current_value` for the current model."""
    all_targets = [(f"{current_label} ({current['date'].strftime('%b %Y')})",
                    current['date'])] + targets
    cols = cards.columns([1.2] + [1] * (len(all_targets) - 1))
    for col, (label, target_date) in zip(cols, all_targets):
        elapsed = (target_date - current['date']).days
        p10, p50, p90 = np.percentile(values_at(elapsed), [10, 50, 90])
        with col:
            show(label, current_value if elapsed == 0 else p50, p10, p90,
                 elapsed == 0, target_date)


def _fc_prob_rows(thresholds, targets, start, values_at):
    """Per (threshold, label), the share of draws at or above it on each target
    date; `values_at(elapsed)` gives the draws `elapsed` days after `start`."""
    rows = []
    for threshold, ms_label in thresholds:
        row = {"Milestone": ms_label}
        for t_label, target_date in targets:
            prob = np.mean(values_at((target_date - start).days) >= threshold) * 100
            row[t_label] = f"{prob:.0f}%"
        rows.append(row)
    return rows


def _fc_arrival_row(ms_label, days_to, start, reached):
    """A milestone's median and 80% arrival months from each draw's `days_to`;
    all zero when it is already `reached`."""
    if reached:
        days_to = np.zeros_like(days_to)   # already measured
    p10_d, p50_d, p90_d = np.percentile(days_to, [10, 50, 90])
    med_date = start + timedelta(days=max(p50_d, 0))
    early_date = start + timedelta(days=max(p10_d, 0))
    late_date = start + timedelta(days=max(p90_d, 0))
    return {
        "Milestone": ms_label,
        "Median": med_date.strftime('%b %Y'),
        "80% CI": f"{early_date.strftime('%b %Y')} \u2013 {late_date.strftime('%b %Y')}",
    }


def _fc_milestone_tables(prob_rows, arrival_rows):
    """The *Milestone details* expander: probabilities beside arrival dates."""
    with st.expander("Milestone details"):
        tcol1, tcol2 = st.columns(2)
        with tcol1:
            st.markdown("**Probabilities**")
            st.table(prob_rows)
        with tcol2:
            st.markdown("**Estimated arrival**")
            st.table(arrival_rows)
