"""The UK Cyber tab (`render_ukcyber`): AISI narrow cyber tasks and the cyber range."""

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.config import N_SAMPLES, PROJ_DISCLAIMER
from tracker.fmt import _pc_span
from tracker.stats import (
    _inv_logit, _log_lognormal_from_ci, _logit, _lognormal_from_ci, _normal_from_ci, _pctiles,
    fit_line, superexp_trajectory,
)
from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.widgets import _default_end_year, _end_year_options, _ss_number_input
from tracker.today_forward import _add_today_vline
from tracker.backtest import _add_backtest_traces, _backtest_stats, _backtest_summary, _bt_color_for
from tracker.data.ukcyber import (
    _UKC_CONFOUND_PLAIN, _UKC_DAYS_PER_MONTH, _UKC_PROVENANCE, _UKC_TARGET, _ukc_tlo_mtime,
    _UKC_TLO_STEPS, load_ukcyber_tlo, ukc_lag_rows, ukc_open_only_on_tlo, ukc_target_eta,
    ukc_target_eta_direct, ukc_tlo_lag_rows,
)


_UKC_RESET_KEYS = [
    "ukc_proj_basis", "ukc_custom_dt_lo", "ukc_custom_dt_hi",
    "ukc_custom_pos_lo", "ukc_custom_pos_hi", "ukc_custom_dt_dist",
    "ukc_piecewise_n_seg", "ukc_bp1_select", "ukc_bp2_select",
    "ukc_superexp_halflife", "ukc_superexp_dt_floor",
    "ukc_superexp_dt_ci_lo", "ukc_superexp_dt_ci_hi",
    "ukc_labels", "ukc_show_open", "ukc_show_lag",
    "_ukc_proj_as_of", "ukc_end_year", "_ukc_seg_config",
]

_UKC_DEFAULTS = {
    "ukc_proj_basis": "Linear (logit)",
    "ukc_piecewise_n_seg": 1,
    "ukc_custom_dt_dist": "Lognormal",
    "ukc_labels": True,
    "ukc_show_open": True,
    "ukc_show_lag": True,
    "ukc_end_year": _default_end_year([m['date'] for m in datasets.ukc_frontier_all()]),
}

# Open-weight models are coloured by country so the confound stays visible.
# Deliberately not blue: the closed frontier already owns #4F8DFD, and the
# open-vs-closed contrast is the whole point of the tab.
_UKC_OPEN_COLORS = {"China": "#8e44ad", "US": "#e67e22"}


def render_ukcyber():
    if st.session_state.pop("_reset_ukc", False):
        for k in _UKC_RESET_KEYS:
            st.session_state.pop(k, None)
        st.session_state.update(_UKC_DEFAULTS)
        st.rerun()

    for k, v in _UKC_DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ── Sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Cyber Projection")

        ukc_as_of_name = st.session_state.get('_ukc_proj_as_of', datasets.ukc_frontier_names()[-1])
        if ukc_as_of_name not in datasets.ukc_frontier_names():
            ukc_as_of_name = datasets.ukc_frontier_names()[-1]
        ukc_as_of_idx = datasets.ukc_frontier_names().index(ukc_as_of_name)

        ukc_basis = st.radio(
            "Projection basis",
            ["Linear (logit)", "Piecewise linear (logit)", "Superexponential (logit)"],
            key="ukc_proj_basis",
            help="All projections fit in logit space so success rates stay bounded 0–100%.")
        ukc_is_superexp = ukc_basis == "Superexponential (logit)"

        # Pre-fit the closed frontier for data-driven CI defaults.
        _ukc_fr_used = datasets.ukc_frontier_all()[:ukc_as_of_idx + 1]
        _ukc_base = datasets.ukc_frontier_all()[0]['date']
        _ukc_days = np.array([(m['date'] - _ukc_base).days for m in _ukc_fr_used], dtype=float)
        _ukc_logit = _logit(np.array([m['cyber_score'] / 100 for m in _ukc_fr_used]))
        _ukc_params = fit_line(_ukc_days, _ukc_logit) if len(_ukc_fr_used) >= 2 else np.array([0.0, 0.007])
        _ukc_ols_dt = round(np.log(2) / _ukc_params[1]) if _ukc_params[1] > 0 else 100

        ukc_bps = []
        ukc_n_segments = 1
        ukc_dt_lo = ukc_dt_hi = None
        ukc_pos_lo = ukc_pos_hi = None
        ukc_dt_dist = "Lognormal"
        ukc_halflife = ukc_dt_floor = None
        ukc_se_dt_lo = ukc_se_dt_hi = None

        _ukc_names_used = [m['name'] for m in _ukc_fr_used]

        with st.expander("Advanced options"):
            st.button("Reset to defaults", key="reset_ukc",
                      on_click=lambda: st.session_state.update(_reset_ukc=True))

            if ukc_basis == "Piecewise linear (logit)":
                if st.session_state.get("ukc_piecewise_n_seg", 1) < 2:
                    st.session_state["ukc_piecewise_n_seg"] = 2
                _seg_opts = [2, 3] if len(_ukc_names_used) >= 5 else [2]
                ukc_n_segments = st.radio("Segments", _seg_opts, horizontal=True,
                                          key="ukc_piecewise_n_seg")
                if len(_ukc_names_used) >= 3:
                    _bp_choices = _ukc_names_used[1:-1] or _ukc_names_used[1:]
                    _bp1 = st.selectbox("Breakpoint", _bp_choices,
                                        index=len(_bp_choices) // 2, key="ukc_bp1_select")
                    ukc_bps.append(_bp1)
                    # Only the last segment is extrapolated, so a second
                    # breakpoint moves the fit's start later.
                    _bp2_choices = _ukc_names_used[_ukc_names_used.index(_bp1) + 1:-1]
                    if ukc_n_segments >= 3 and _bp2_choices:
                        ukc_bps.append(st.selectbox(
                            "Breakpoint 2", _bp2_choices,
                            index=len(_bp2_choices) // 2, key="ukc_bp2_select"))
            else:
                st.session_state.pop("ukc_piecewise_n_seg", None)

            # Slope defaults come from the last segment actually being extrapolated.
            _seg_start = _ukc_names_used.index(ukc_bps[-1]) if ukc_bps and ukc_bps[-1] in _ukc_names_used else 0
            _seg_days, _seg_logit = _ukc_days[_seg_start:], _ukc_logit[_seg_start:]
            if len(_seg_days) >= 2:
                _seg_params = fit_line(_seg_days, _seg_logit)
                _seg_dt = round(np.log(2) / _seg_params[1]) if _seg_params[1] > 0 else _ukc_ols_dt
            else:
                _seg_dt = _ukc_ols_dt

            # Reset slope CIs when the segmentation changes under them.
            _seg_config = (ukc_basis, ukc_n_segments, tuple(ukc_bps))
            if st.session_state.get("_ukc_seg_config") != _seg_config:
                st.session_state["_ukc_seg_config"] = _seg_config
                st.session_state.pop("ukc_custom_dt_lo", None)
                st.session_state.pop("ukc_custom_dt_hi", None)

            _cur_score = _ukc_fr_used[-1]['cyber_score']

            if ukc_is_superexp:
                _c1, _c2 = st.columns(2)
                ukc_halflife = _ss_number_input(_c1, "Rate half-life (days)",
                    "ukc_superexp_halflife", 365, min_value=30, max_value=5000, step=30,
                    help="How quickly the rate accelerates. Lower = faster.")
                ukc_dt_floor = _ss_number_input(_c2, "Min odds 2× time (days)",
                    "ukc_superexp_dt_floor", 15.0, min_value=1.0, max_value=500.0, step=1.0,
                    help="Rate can't exceed this. Prevents runaway projections.")
                _s1, _s2 = st.columns(2)
                ukc_se_dt_lo = _ss_number_input(_s1, "Odds 2× CI low (days)",
                    "ukc_superexp_dt_ci_lo", float(round(max(5.0, _seg_dt / 2))),
                    min_value=5.0, max_value=2000.0, step=5.0)
                ukc_se_dt_hi = _ss_number_input(_s2, "Odds 2× CI high (days)",
                    "ukc_superexp_dt_ci_hi", float(round(_seg_dt * 2)),
                    min_value=5.0, max_value=5000.0, step=5.0)
                if ukc_se_dt_lo > ukc_se_dt_hi:
                    st.error("Odds 2× CI low must be ≤ CI high.")
                    st.stop()
            else:
                _d1, _d2 = st.columns(2)
                ukc_dt_lo = _ss_number_input(_d1, "Odds 2× time CI low (days)",
                    "ukc_custom_dt_lo", float(round(max(5.0, _seg_dt / 2))),
                    min_value=5.0, max_value=2000.0, step=5.0,
                    help="Fast scenario: days for the odds p/(1-p) to double.")
                ukc_dt_hi = _ss_number_input(_d2, "Odds 2× time CI high (days)",
                    "ukc_custom_dt_hi", float(round(_seg_dt * 2)),
                    min_value=5.0, max_value=5000.0, step=5.0,
                    help="Slow scenario: days for the odds to double.")
                if ukc_dt_lo > ukc_dt_hi:
                    st.error("Odds 2× CI low must be ≤ CI high.")
                    st.stop()
                ukc_dt_dist = st.radio("Trend distribution",
                    ["Normal", "Lognormal", "Log-log"], horizontal=True,
                    key="ukc_custom_dt_dist")

            _p1, _p2 = st.columns(2)
            ukc_pos_lo = _ss_number_input(_p1, "Pos CI low (%)", "ukc_custom_pos_lo",
                round(max(_cur_score - 2.0, 0.1), 2), min_value=0.01, max_value=99.9, step=0.1)
            ukc_pos_hi = _ss_number_input(_p2, "Pos CI high (%)", "ukc_custom_pos_hi",
                round(min(_cur_score + 2.0, 99.9), 2), min_value=0.02, max_value=99.99, step=0.1)
            if ukc_pos_lo > ukc_pos_hi:
                st.error("Position CI low must be ≤ CI high.")
                st.stop()

        st.markdown("---")
        ukc_show_labels = st.toggle("Labels", key="ukc_labels")
        ukc_show_open = st.toggle("Open-weight models", key="ukc_show_open")
        ukc_show_lag = st.toggle("Lag markers", key="ukc_show_lag")

        st.markdown("---")
        with st.expander("Projection range"):
            st.selectbox("Project as of", datasets.ukc_frontier_names(),
                         index=ukc_as_of_idx, key='_ukc_proj_as_of',
                         help="Backtest: project from an earlier model's vantage point.")
            ukc_end_year = st.radio("Project through", _end_year_options(),
                                    horizontal=True, key="ukc_end_year")

    # ── Fit ──────────────────────────────────────────────────────────────
    frontier_used = datasets.ukc_frontier_all()[:ukc_as_of_idx + 1]
    base_date = datasets.ukc_frontier_all()[0]['date']
    days_used = np.array([(m['date'] - base_date).days for m in frontier_used], dtype=float)
    logit_used = _logit(np.array([m['cyber_score'] / 100 for m in frontier_used]))
    n_samples = N_SAMPLES

    _names_used = [m['name'] for m in frontier_used]
    _break_idxs = [_names_used.index(b) for b in ukc_bps if b in _names_used]
    _last_seg_start = _break_idxs[-1] if _break_idxs else 0

    current = frontier_used[-1]
    current_day = (current['date'] - base_date).days

    if ukc_is_superexp:
        z = 2 ** (days_used / ukc_halflife)
        X = np.column_stack([np.ones_like(z), z])
        (se_A, se_K), *_ = np.linalg.lstsq(X, logit_used, rcond=None)
        fitted_logit = se_A + se_K * 2 ** (current_day / ukc_halflife)
        proj_dt = _lognormal_from_ci(ukc_se_dt_lo, ukc_se_dt_hi, n_samples)
    else:
        _fit_days = days_used[_last_seg_start:]
        _fit_logit = logit_used[_last_seg_start:]
        if len(_fit_days) < 2:
            _fit_days, _fit_logit = days_used, logit_used
        seg_params = fit_line(_fit_days, _fit_logit)
        fitted_logit = seg_params[0] + seg_params[1] * current_day
        if ukc_dt_dist == "Log-log":
            proj_dt = _log_lognormal_from_ci(ukc_dt_lo, ukc_dt_hi, n_samples)
        elif ukc_dt_dist == "Lognormal":
            proj_dt = _lognormal_from_ci(ukc_dt_lo, ukc_dt_hi, n_samples)
        else:
            proj_dt = _normal_from_ci(ukc_dt_lo, ukc_dt_hi, n_samples)

    proj_logit_slope = np.log(2) / proj_dt

    # Position uncertainty, sampled in logit space so it respects the bound.
    _pos_lo_logit, _pos_hi_logit = _logit(ukc_pos_lo / 100), _logit(ukc_pos_hi / 100)
    _pos_sigma = max((_pos_hi_logit - _pos_lo_logit) / (2 * 1.282), 0)
    start_logit = np.random.normal(fitted_logit, _pos_sigma, n_samples)

    # ── Trajectories ─────────────────────────────────────────────────────
    proj_end_date = datetime(ukc_end_year, 12, 31)
    proj_n_days = max((proj_end_date - current['date']).days + 1, 2)
    proj_days_arr = np.arange(0, proj_n_days, 1)
    proj_dates = [current['date'] + timedelta(days=int(d)) for d in proj_days_arr]

    if ukc_is_superexp:
        logit_traj = start_logit[:, None] + np.log(2) * superexp_trajectory(
            proj_days_arr, proj_dt, ukc_halflife, ukc_dt_floor)
    else:
        logit_traj = start_logit[:, None] + proj_days_arr[None, :] * proj_logit_slope[:, None]
    all_trajectories = _inv_logit(logit_traj) * 100

    pct = _pctiles(all_trajectories, (5, 10, 25, 50, 75, 90, 95))

    # ── Chart ────────────────────────────────────────────────────────────
    _tab_intro("UK Cyber",
               "**How far do open-weight models trail the closed frontier on AISI's "
               "narrow cyber tasks?** Each point is a model's average success rate; the "
               "fan projects the closed frontier, and the open-weight lag dates when "
               "China reaches the target.",
               through=[("AISI narrow tasks", _newest(m['date'] for m in datasets.ukc_all())),
                        ("AISI/CAISI cyber range", _newest(
                            m['date'] for m in load_ukcyber_tlo(_ukc_tlo_mtime())))])

    # Computed before the chart because the callout below reports on it too.
    lag_rows = ukc_lag_rows(datasets.ukc_all(), datasets.ukc_frontier_all())
    tlo_all, tlo_lag_rows = ukc_tlo_lag_rows()
    _render_ukcyber_newest_open(lag_rows, tlo_all, tlo_lag_rows)

    # ── Time for open-weight models to reach the target ──────────────────
    st.subheader(f"Time for China to reach {_UKC_TARGET:.0f}%")

    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    eta =ukc_target_eta(datasets.ukc_all(), datasets.ukc_frontier_all(), _UKC_TARGET)
    if eta is None:
        st.info(f"The closed frontier has not yet reached {_UKC_TARGET:.0f}%, "
                "so there is no crossing date to lag behind.")
    else:
        _c1, _c2, _c3 = st.columns(3)
        with _c1:
            st.metric("Closed frontier crossed it",
                      eta['frontier_date'].strftime('%b %Y'))
            _btw = [n for n in eta['frontier_between'] if n]
            st.caption(" → ".join(_btw) if len(_btw) > 1 else (_btw[0] if _btw else ""))
        with _c2:
            # One unit after the bracket when both ends share it ("15–17 mo").
            _a, _b = _pc_span(eta['lag_lo']), _pc_span(eta['lag_hi'])
            if _a.split()[1] == _b.split()[1]:
                _a = _a.split()[0]
            st.metric("Measured open-weight lag", f"{_a}–{_b}")
            st.caption("From the two open-weight models observed")
        with _c3:
            _lo, _hi = eta['date_lo'], eta['date_hi']
            _span = (f"{_lo.strftime('%b')}–{_hi.strftime('%b %Y')}"
                     if _lo.year == _hi.year else
                     f"{_lo.strftime('%b %Y')}–{_hi.strftime('%b %Y')}")
            st.metric(f"China reaches {_UKC_TARGET:.0f}%", _span)
            _m_lo = (_lo - today).days / _UKC_DAYS_PER_MONTH
            _m_hi = (_hi - today).days / _UKC_DAYS_PER_MONTH
            _open_hit = any(m['weights'] == 'open' and m['cyber_score'] >= _UKC_TARGET
                            for m in datasets.ukc_all())
            if _m_hi < 0:
                st.caption("Already passed")
            elif _m_lo <= 0:
                # Inside the window: say when it opened and whether any
                # open-weight model has been measured at the target.
                st.caption(f"Window opened {_lo:%b %Y}; " + (
                    f"an open-weight model is measured at {_UKC_TARGET:.0f}%"
                    if _open_hit else
                    f"no open-weight model measured at {_UKC_TARGET:.0f}% yet"))
            else:
                st.caption(f"{_pc_span(_m_lo)}–{_pc_span(_m_hi)} from today")

        _direct = ukc_target_eta_direct(datasets.ukc_all(), _UKC_TARGET)
        _open_dates = sorted(m['date'] for m in datasets.ukc_all() if m['weights'] == 'open')
        _direct_txt = (f" Extrapolating the two open-weight models directly instead gives "
                       f"{_direct.strftime('%b %Y')} — a fragile fit from {len(_open_dates)} points "
                       f"{(_open_dates[-1] - _open_dates[0]).days} days apart, "
                       "shown only as a sanity check."
                       if _direct is not None else "")
        _btw_txt = (f" (interpolated between {eta['frontier_between'][0]} and "
                    f"{eta['frontier_between'][1]})"
                    if all(eta['frontier_between']) else "")
    # The cards' method note, drawn under the chart in *How to read this*.
    _eta_note = None if eta is None else (
        f"The closed frontier reached {_UKC_TARGET:.0f}% around "
        f"{eta['frontier_date'].strftime('%b %Y')}{_btw_txt}; open-weight models "
        f"have trailed it by {eta['lag_lo']:.1f}–{eta['lag_hi']:.1f} "
        "months, so they reach it that much later." + _direct_txt,
        ("trailed it by", "Lags are measured against the frontier's interpolated "
                          "crossing of each score, not against the next model up "
                          "— snapping to the next model up would equate "
                          "scores several points apart."))

    fig = go.Figure()

    for lo, hi, color, label in [
        (pct[5], pct[95], 'rgba(52,152,219,0.10)', '90% CI'),
        (pct[10], pct[90], 'rgba(52,152,219,0.18)', '80% CI'),
        (pct[25], pct[75], 'rgba(52,152,219,0.28)', '50% CI'),
    ]:
        fig.add_trace(go.Scatter(
            x=proj_dates + proj_dates[::-1],
            y=list(hi) + list(lo[::-1]),
            fill='toself', fillcolor=color, line=dict(width=0),
            name=label, hoverinfo='skip', showlegend=True,
        ))

    # Historical OLS through the fitted segment, then the projected slope.
    if not ukc_is_superexp:
        _d0, _d1x = int(_fit_days[0]), int(_fit_days[-1])
        _hd = np.arange(_d0, _d1x + 1, 1)
        _hy = _inv_logit(seg_params[0] + seg_params[1] * _hd) * 100
        _seg_dt_disp = np.log(2) / seg_params[1] if seg_params[1] > 0 else float('inf')
        _hdates = [base_date + timedelta(days=int(d)) for d in _hd]
        fig.add_trace(go.Scatter(
            x=_hdates, y=_hy.tolist(),
            mode='lines', line=dict(color='#2c3e50', width=2.5),
            name=f'Fitted trend (2× odds:{_seg_dt_disp:.0f}d)',
            hovertext=[f"{d.strftime('%b %d, %Y')}<br>Fitted trend: {y:.1f}%"
                       f"<br>Odds 2×: {_seg_dt_disp:.0f}d"
                       for d, y in zip(_hdates, _hy)],
            hoverinfo='text',
        ))

    fig.add_trace(go.Scatter(
        x=proj_dates, y=pct[50].tolist(),
        mode='lines', line=dict(color='#2980b9', width=2.5),
        name='Projection (median)',
        hovertext=[f"{d.strftime('%b %d, %Y')}<br>Median: {v:.1f}%"
                   for d, v in zip(proj_dates, pct[50])],
        hoverinfo='text',
    ))

    today = _add_today_vline(fig)

    # Target threshold the ETA below is measured against.
    fig.add_hline(y=_UKC_TARGET, line=dict(color='#e74c3c', width=1.5, dash='dot'),
                  opacity=0.8)
    fig.add_annotation(x=1.0, xref='paper', y=_UKC_TARGET, text=f'{_UKC_TARGET:.0f}%',
                       showarrow=False, xanchor='right', yanchor='bottom',
                       font=dict(size=10, color='#e74c3c'))

    # Backtesting against later frontier models.
    is_backtesting = ukc_as_of_idx < len(datasets.ukc_frontier_all()) - 1
    backtest_results = []
    _bt_lookup = {}
    if is_backtesting:
        backtest_results = _backtest_stats(
            datasets.ukc_frontier_all()[ukc_as_of_idx + 1:], all_trajectories,
            current['date'], proj_end_date,
            lambda m: m['cyber_score'], lambda m: m['name'])
        _bt_lookup = {r['name']: r for r in backtest_results}

    # Closed models that never set the frontier.
    for m in datasets.ukc_all():
        if m['is_frontier'] or m['weights'] != 'closed':
            continue
        fig.add_trace(go.Scatter(
            x=[m['date']], y=[m['cyber_score']],
            mode='markers' + ('+text' if ukc_show_labels else ''),
            marker=dict(color='#aaaaaa', size=7, symbol='circle-open',
                        line=dict(color='#bbbbbb', width=1)),
            text=[m['name']] if ukc_show_labels else None,
            textposition='top right', textfont=dict(size=8, color='#bbbbbb'),
            hovertext=f"{m['name']}<br>{m['date'].strftime('%b %d, %Y')}<br>"
                      f"Success: {m['cyber_score']:.1f}%<br>{m['organization']} · closed",
            hoverinfo='text', showlegend=False,
        ))

    # The closed frontier itself.
    for idx_m, m in enumerate(datasets.ukc_frontier_all()):
        hover = (f"{m['name']}<br>{m['date'].strftime('%b %d, %Y')}<br>"
                 f"Success: {m['cyber_score']:.1f}%<br>{m['organization']} · closed")
        if idx_m <= ukc_as_of_idx:
            is_sel = idx_m == ukc_as_of_idx
            fig.add_trace(go.Scatter(
                x=[m['date']], y=[m['cyber_score']],
                mode='markers' + ('+text' if ukc_show_labels else ''),
                marker=dict(color='#e74c3c' if is_sel else '#4F8DFD',
                            size=14 if is_sel else 10,
                            symbol='star' if is_sel else 'circle',
                            line=dict(color='white', width=1)),
                text=[m['name']] if ukc_show_labels else None,
                textposition='top right',
                textfont=dict(size=9, color='#c0392b' if is_sel else '#1a1a2e'),
                hovertext=hover, hoverinfo='text', showlegend=False,
            ))
        elif m['name'] in _bt_lookup:
            r = _bt_lookup[m['name']]
            _c = _bt_color_for(r)
            fig.add_trace(go.Scatter(
                x=[m['date']], y=[m['cyber_score']],
                mode='markers+text',
                marker=dict(color=_c, size=12, symbol='diamond',
                            line=dict(color='white', width=1)),
                text=[f"{m['name']} (p{r['percentile']:.0f})"],
                textposition='top right', textfont=dict(size=9, color=_c),
                hovertext=hover + f"<br>Percentile: {r['percentile']:.0f}%",
                hoverinfo='text', showlegend=False,
            ))
        else:
            fig.add_trace(go.Scatter(
                x=[m['date']], y=[m['cyber_score']],
                mode='markers' + ('+text' if ukc_show_labels else ''),
                marker=dict(color='#aaaaaa', size=10, symbol='circle-open',
                            line=dict(color='#777777', width=2)),
                text=[m['name']] if ukc_show_labels else None,
                textposition='top right', textfont=dict(size=9, color='#999999'),
                hovertext=hover, hoverinfo='text', showlegend=False,
            ))

    # Open-weight models, plus the horizontal lag connector back to the frontier.
    if ukc_show_open:
        _legend_seen = set()
        for r in lag_rows:
            _color = _UKC_OPEN_COLORS.get(r['country'], '#8e44ad')
            if r['lag_months'] is None:
                _lag_txt = "<br>Ahead of the closed frontier"
            else:
                _lag_txt = f"<br>Lag: {r['lag_months']:.1f} mo behind frontier"
                if r['lag_lo'] is not None and r['lag_hi'] is not None:
                    _lag_txt += (f"<br>Range: {r['lag_lo']:.1f}–{r['lag_hi']:.1f} mo"
                                 f"<br>(between {r['below_name']} and {r['above_name']})")
            if ukc_show_lag and r['match_date'] is not None:
                fig.add_trace(go.Scatter(
                    x=[r['match_date'], r['date']],
                    y=[r['cyber_score'], r['cyber_score']],
                    mode='lines', line=dict(color=_color, width=1.5, dash='dot'),
                    hoverinfo='skip', showlegend=False,
                ))
                fig.add_annotation(
                    x=r['match_date'] + (r['date'] - r['match_date']) / 2,
                    y=r['cyber_score'], text=f"{r['lag_months']:.1f} mo",
                    showarrow=False, yshift=-14,
                    font=dict(size=10, color=_color))
            _show_legend = r['country'] not in _legend_seen
            _legend_seen.add(r['country'])
            fig.add_trace(go.Scatter(
                x=[r['date']], y=[r['cyber_score']],
                mode='markers' + ('+text' if ukc_show_labels else ''),
                marker=dict(color=_color, size=12, symbol='square',
                            line=dict(color='white', width=1)),
                text=[r['name']] if ukc_show_labels else None,
                textposition='bottom right', textfont=dict(size=9, color=_color),
                name=f"Open-weight ({r['country']})",
                showlegend=_show_legend,
                hovertext=f"{r['name']}<br>{r['date'].strftime('%b %d, %Y')}<br>"
                          f"Success: {r['cyber_score']:.1f}%<br>"
                          f"{r['organization']} · {r['country']} · open{_lag_txt}",
                hoverinfo='text',
            ))

    if is_backtesting and backtest_results:
        _add_backtest_traces(fig, backtest_results, current['date'])

    _y_max = min(max(pct[95][-1], max(m['cyber_score'] for m in datasets.ukc_all()) + 3, 60) + 5, 105)
    fig.update_layout(
        height=650,
        margin=dict(l=50, r=140, t=50, b=40),
        font=dict(color='#1a1a2e'),
        xaxis=dict(range=[datasets.ukc_all()[0]['date'] - timedelta(days=30),
                          proj_end_date + timedelta(days=30)],
                   gridcolor='rgba(0,0,0,0.1)',
                   tickfont=dict(color='#1a1a2e'), zeroline=False),
        yaxis=dict(title="Avg success rate on 70 narrow cyber tasks (%)",
                   range=[0, _y_max], gridcolor='rgba(0,0,0,0.1)',
                   zeroline=False, ticksuffix='%',
                   tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e')),
        hovermode='closest',
        legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01,
                    bgcolor='rgba(255,255,255,0.95)', font=dict(color='#1a1a2e')),
        plot_bgcolor='white', paper_bgcolor='white',
    )

    st.plotly_chart(fig, width="stretch")
    if is_backtesting and backtest_results:
        _backtest_summary(backtest_results)
    if _eta_note is not None:
        with st.expander("How to read this"):
            _fn_caption(*_eta_note)

    # ── Cross-check: the same question on the long-horizon cyber range ───
    _render_ukcyber_tlo(lag_rows)

    _fn_caption(
        "Values are digitized from AISI's published figure \u2014 treat them as "
        "approximate. \u201cChina\u201d here is the two Chinese open-weight "
        "models. These are projections, not forecasts.",
        ("digitized from AISI's published figure", _UKC_PROVENANCE),
        ("\u201cChina\u201d here", _UKC_CONFOUND_PLAIN),
        ("projections, not forecasts", PROJ_DISCLAIMER.strip()))


def _render_ukcyber_newest_open(narrow_lag_rows, tlo_all, tlo_lag_rows):
    """Promote the newest open-weight model when only the cyber range has it.

    Without this the chart below silently omits the most recent open-weight
    release, and the only sign of it is a table at the bottom of the tab. Uses
    the lag bracket rather than the interpolated point estimate: TLO's frontier
    is sparse enough that the point estimate can sit anywhere inside a wide
    bracket, and the bracket is also what is comparable to the narrow-task
    figures elsewhere on the tab.
    """
    r = ukc_open_only_on_tlo(narrow_lag_rows, tlo_lag_rows)
    if r is None:
        return

    _color = _UKC_OPEN_COLORS.get(r['country'], '#8e44ad')
    _lag = (f"{_pc_span(r['lag_lo'])}–{_pc_span(r['lag_hi'])}" if r['lag_hi'] is not None
            else f"≥ {_pc_span(r['lag_lo'])}")
    _fr = [m for m in tlo_all if m['is_frontier']]
    _best = max(_fr, key=lambda m: m['cyber_score']) if _fr else None

    with st.container(border=True):
        _c1, _c2, _c3 = st.columns(3)
        with _c1:
            st.markdown(f"**Newest open-weight model**<br>"
                        f"<span style='font-size:1.6rem;color:{_color}'>{r['name']}</span>",
                        unsafe_allow_html=True)
            st.caption(f"{r['organization']} · {r['country']} · "
                       f"released {r['date'].strftime('%b %d, %Y')}")
        with _c2:
            st.metric("Cyber range score", f"{r['cyber_score']:.1f} / {_UKC_TLO_STEPS} steps")
            st.caption(f"Closed frontier: {_best['cyber_score']:.1f} ({_best['name']})"
                       if _best else "")
        with _c3:
            st.metric("Lag behind closed frontier", _lag)
            _ends = [n for n in (r['above_name'], r['below_name']) if n]
            st.caption(f"Bracketed by {' and '.join(_ends)}" if _ends
                       else "Below every frontier model — lower bound only")

        _fn_caption(
            f"<b>Not on the chart below.</b> AISI/CAISI ran only a selective set on "
            f"{r['name']}, so it has no narrow-task score to plot \u2014 and the "
            "cyber range is the weaker of AISI's two measures.",
            ("a selective set", "ExploitBench and the \u201cThe Last Ones\u201d "
                                "cyber range \u2014 not the 70-task narrow suite "
                                "this chart is built from. It therefore does not "
                                "enter the projection or the lag readout beneath "
                                "it."),
            ("the weaker of AISI's two measures", "Its frontier is far sparser. See "
                                                  "the cross-check at the bottom of "
                                                  "this tab for the full "
                                                  "comparison."))


def _render_ukcyber_tlo(narrow_lag_rows):
    """AISI's other cyber measure, on the same models and the same lag method.

    Kept as a cross-check section rather than a second projection: TLO has only
    ten models and a much sparser frontier, so it is worth showing beside the
    narrow-task lag but not worth fanning out into its own forecast. Together
    the two reproduce AISI's "4 to 7 months" -- narrow tasks give the low end,
    the range gives the high end.
    """
    tlo_all, tlo_lag = ukc_tlo_lag_rows()
    tlo_frontier = [m for m in tlo_all if m['is_frontier']]
    if not tlo_lag:
        return

    st.subheader("Cross-check: long-horizon cyber range")
    _fn_caption(
        "AISI's other cyber measure: average steps completed on \u201cThe Last "
        f"Ones\u201d, a {_UKC_TLO_STEPS}-step simulated corporate-network "
        "attack. Same frontier and lag method as above, applied to steps.",
        ("average steps completed", "10 runs per model, 100M tokens each, scored "
                                    "on autonomous end-to-end execution rather "
                                    "than isolated skills."),
        ("Same frontier and lag method as above", "Applied to steps instead of "
                                                  "percent."))

    fig = go.Figure()
    _fx = [m['date'] for m in tlo_frontier]
    _fy = [m['cyber_score'] for m in tlo_frontier]
    fig.add_trace(go.Scatter(
        x=_fx, y=_fy, mode='lines+markers+text', name='Closed frontier',
        line=dict(color='#2c3e50', width=2), marker=dict(size=9, color='#2c3e50'),
        text=[m['name'] for m in tlo_frontier], textposition='top left',
        textfont=dict(size=9, color='#7f8c8d'),
        hovertext=[f"{m['name']}<br>{m['cyber_score']:.1f} of {_UKC_TLO_STEPS} steps"
                   f"<br>{m['date'].strftime('%b %d, %Y')}" for m in tlo_frontier],
        hoverinfo='text',
    ))
    _seen = set()
    for r in tlo_lag:
        _color = _UKC_OPEN_COLORS.get(r['country'], '#8e44ad')
        if r['match_date'] is not None:
            fig.add_trace(go.Scatter(
                x=[r['match_date'], r['date']], y=[r['cyber_score'], r['cyber_score']],
                mode='lines', line=dict(color=_color, width=1.5, dash='dot'),
                hoverinfo='skip', showlegend=False))
            fig.add_annotation(
                x=r['match_date'] + (r['date'] - r['match_date']) / 2,
                y=r['cyber_score'], text=f"{r['lag_months']:.1f} mo",
                showarrow=False, yshift=-14, font=dict(size=10, color=_color))
        fig.add_trace(go.Scatter(
            x=[r['date']], y=[r['cyber_score']], mode='markers+text',
            name=f"Open weight ({r['country']})",
            marker=dict(size=11, color=_color, symbol='diamond'),
            text=[r['name']], textposition='middle right',
            textfont=dict(size=9, color=_color),
            hovertext=[f"{r['name']}<br>{r['cyber_score']:.1f} of {_UKC_TLO_STEPS} steps"
                       f"<br>{r['lag_months']:.1f} mo behind the frontier"],
            hoverinfo='text', showlegend=r['country'] not in _seen))
        _seen.add(r['country'])

    fig.update_layout(
        height=420, margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="Release date", gridcolor='rgba(0,0,0,0.1)',
                   tickfont=dict(color='#1a1a2e'), zeroline=False),
        yaxis=dict(title=f"Avg steps completed (of {_UKC_TLO_STEPS})",
                   range=[0, _UKC_TLO_STEPS], gridcolor='rgba(0,0,0,0.1)',
                   zeroline=False, tickfont=dict(color='#1a1a2e'),
                   title_font=dict(color='#1a1a2e')),
        hovermode='closest',
        legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01,
                    bgcolor='rgba(255,255,255,0.95)', font=dict(color='#1a1a2e')),
        plot_bgcolor='white', paper_bgcolor='white',
    )
    st.plotly_chart(fig, width="stretch")

    # Side-by-side lag on the two measures, for models that appear on both.
    # Both columns use lag_lo (next model up) so they are on the same footing --
    # see the caption below for why the interpolated estimates are not.
    _narrow_by_name = {r['name']: r for r in narrow_lag_rows}
    rows = []
    for r in tlo_lag:
        _n = _narrow_by_name.get(r['name'])
        rows.append({
            'Model': r['name'],
            'Released': r['date'].strftime('%b %d, %Y'),
            'Steps': f"{r['cyber_score']:.1f} / {_UKC_TLO_STEPS}",
            'Lag — cyber range': (f"≥ {_pc_span(r['lag_lo'])}" if r['lag_hi'] is None
                                  else _pc_span(r['lag_lo'])),
            'Lag — narrow tasks': (_pc_span(_n['lag_lo'])
                                   if _n and _n['lag_lo'] is not None else "not tested"),
        })
    st.table(rows)

    # Compared on lag_lo, the next-model-up convention AISI's own figure titles
    # use. The interpolated point estimates are not comparable across the two
    # datasets: DeepSeek-V4-Pro's narrow score falls in a 10-point frontier gap
    # while its TLO score sits below every frontier model, so on point estimates
    # the ordering flips for reasons about how each frontier is sampled.
    _both = [(r, _narrow_by_name.get(r['name'])) for r in tlo_lag]
    _both = [(a, b) for a, b in _both
             if b and b['lag_lo'] is not None and a['lag_lo'] is not None]
    if _both:
        _tlo_rng = (min(a['lag_lo'] for a, _ in _both),
                    max(a['lag_lo'] for a, _ in _both))
        _nar_rng = (min(b['lag_lo'] for _, b in _both),
                    max(b['lag_lo'] for _, b in _both))
        _fn_caption(
            f"On the models measured both ways the lag is "
            f"{_nar_rng[0]:.1f}\u2013{_nar_rng[1]:.1f} months on narrow tasks but "
            f"{_tlo_rng[0]:.1f}\u2013{_tlo_rng[1]:.1f} months on the cyber range "
            "\u2014 the two ends of AISI's \u201c4 to 7 months\u201d headline.",
            ("measured both ways", "Both figures use the next-model-up convention "
                                   "AISI's own chart titles use, which is the only "
                                   "one comparable across the two datasets."),
            ("the cyber range", "AISI treats it as the weaker evidence of the two: "
                                "it draws on far fewer tasks, and a model stalling "
                                "mid-chain may be failing on long-horizon planning "
                                "rather than on cyber skill. Only ten models have "
                                "been run on it, so the frontier it is measured "
                                "against is correspondingly coarse."))
