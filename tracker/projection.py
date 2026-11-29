"""Pieces every projection tab shares: tab state, piecewise segments, the
superexponential fit, the trend sampler, fan bands and level lines.

The arithmetic is exactly each tab's own, so a tab reads the same numbers through
these as it did inline.
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker.stats import _log_lognormal_from_ci, _lognormal_from_ci, _normal_from_ci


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


def _add_level_line(fig, y, label, color, x_lo, x_hi):
    """A dotted line across the chart at `y`, labelled at the right edge."""
    fig.add_trace(go.Scatter(
        x=[x_lo, x_hi], y=[y, y],
        mode='lines', line=dict(color=color, width=1.2, dash='dot'),
        hoverinfo='skip', showlegend=False,
    ))
    fig.add_annotation(
        x=1.0, xref='paper', y=y, text=f"  {label}",
        showarrow=False, xanchor='left', yanchor='middle',
        font=dict(size=10, color=color))
