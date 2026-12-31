"""The Takeoff tab (`render_takeoff`)."""

from datetime import datetime, timedelta

import numpy as np
import pandas
import plotly.graph_objects as go
import streamlit as st

import takeoff_model as takeoff

from tracker import datasets
from tracker.dates import _today
from tracker.captions import _data_through, _fn_caption, _fn_line, _heading_anchor, _newest
from tracker.widgets import _ss_number_input
from tracker.today_forward import _add_today_diamond, _add_today_vline, _tf, _today_fwd_on
from tracker.fig_memo import _fig_memo
from tracker.url_state import _sync_session_to_url
from tracker.data.rsi import (
    _rsi_auto_fit, _rsi_experiment_window, load_rsi_automation, load_rsi_by_type,
    load_rsi_experiments, load_rsi_survey,
)
from tracker.data.aeci import load_anthropic_aeci, load_metr_aeci
from tracker.ship_lag import _ship_lag, _SHIP_LAG_DEFAULTS, _SHIP_LAG_MAX
from tracker.models.eci import _eci_pace_frontier, _metr_on_eci, _oeci_internal_on_eci
from tracker.models.china import _CC_CALIB_SINCE, _CC_CN_HIST_COMPUTE, _CC_DIFF_ABSORB_YRS
from tracker.models.rsi_evidence import (
    _METR_ACCEL_SOURCE_URL, _metr_local_slope, _METR_PACE_BW_YEARS, _metr_pace_series,
    _METR_WINDOW_FROM, _rsi_dir_fit, _rsi_experiment_fit, _RSI_MAX_END_YEAR, _rsi_survey_fit,
)
from tracker.models.takeoff import (
    _openai_onet_cell, _OPENAI_ONET_FOR_ACTIVITY, _TK_ACTIVITIES, _tk_activity_path, _tk_al_bands, _TK_AL_HUMAN_HOURS,
    _TK_BAR_SPREAD, _TK_CAPABILITY_VIEW, _tk_ci, _tk_clip, _TK_COMPUTE_SLOW_YEAR,
    _tk_copy_worth_today, _tk_count, _tk_date, _tk_dates, _TK_DC_AVG_YEARS, _TK_DEFAULTS,
    _tk_density, _tk_eci_rate_quantiles, _TK_ECI_RATE_VIEW, _tk_eci_rates, _tk_eci_scale,
    _TK_ECI_FLOOR_YEARS, _TK_ECI_TODAY, _TK_ECI_VIEW_PAST_ULTRA, _tk_evidence_chain,
    _tk_evidence_math,
    _TK_FACTOR_VIEW, _tk_fit_workflow, _tk_mult_stops, _tk_flow_dot, _tk_follow_uplift, _TK_FUTURE_NEIGHBORS,
    _tk_gap, _tk_hist_compute_rate, _TK_JUMP_ROWS, _tk_ladder_human_share, _tk_ladder_start,
    _tk_ladder_start_row, _tk_index_speed_odds, _tk_split_al4, _tk_split_draws, _tk_split_path, _TK_STAGE_TRENDS,
    _TK_TREND_MIX, _TK_TREND_SAME, _tk_type_fits,
    _tk_loading, _TK_LOOP_HTML, _TK_ODDS_CAVEAT, _tk_overall_hours, _TK_PACE_BASE,
    _tk_pace_base_parts, _TK_PACE_COLOR, _tk_pace_comparison, _TK_PACE_GUIDES, _tk_pace_history,
    _TK_PACE_VIEW, _TK_R_REF_PARALLEL, _tk_reread_evidence, _tk_reset, _tk_rsi_odds_text,
    _tk_seed, _TK_SIM_END_YEAR, _tk_single_futures, _tk_span, _tk_span_bound, _tk_stage_shares,
    _tk_to, _tk_trained_now, _TK_ULTRA_ECI, _tk_ultra_explainer,
    _TK_ULTRA_JUMP, _tk_ultra_min, _TK_ULTRA_RANGE, _tk_uplift_band, _TK_US, _tk_workforce,
    _tk_workforce_settings, _tk_year_gain, _TK_YEARLY_BASE_YEAR, _TK_YEARLY_COLORS,
    _tk_yearly_progress, _TK_YEARLY_VIEW, _tk_yrs, _tk_first_burst,
)
from tracker.models.takeoff_china import (
    _CN_TK_COMPUTE_OPTIONS, _CN_TK_EXP_FWD_YEARS, _CN_TK_EXP_HIST_YEARS, _cn_tk_pace,
    _CN_TK_RANGES, _cn_tk_source_rows, _cn_tk_start_rows,
)
from tracker.models.takeoff_numbers import num
from tracker.models.takeoff_runs import _cn_tk_run, _tk_al5_at, _tk_run, _tk_speed_prior, _tk_stage_trend
from tracker.tabs.shared import _export_law_input, _ship_lag_inputs
from tracker.tabs.takeoff_evidence import _fill_al5_card, render_rsi
from tracker.tabs.takeoff_china import _cn_tk_fig, _cn_tk_pace_fig


def _tk_render_jump_bar():
    """A row of in-page links to every Takeoff section. Each is a `?to=` URL,
    which the anchor script turns into an in-page scroll."""
    lines = []
    for group, links in _TK_JUMP_ROWS:
        items = " · ".join(f"[{label}](?tab=takeoff&to={_heading_anchor(head)})"
                           for head, label in links)
        lines.append(f"**{group}:** {items}")
    with st.container(border=True, key="tk_jump_bar"):
        st.markdown("  \n".join(lines))


def _tk_render_pace_so_far(today):
    """Research pace so far, by the model's one definition: the frontier's
    smoothed ECI climb (`_metr_local_slope`), less compute's share, over the US
    frontier's 2024-25 average, ending where chart 1 starts."""
    hist = _tk_hist_compute_rate()
    rates = _tk_eci_rates(takeoff.DEFAULTS, hist)
    compute_pts, algo_pts = rates['compute'] * hist, rates['algo_ppy']

    def pace(ppy):
        return (ppy - compute_pts) / algo_pts
    st.markdown("**Research pace so far**")
    _fn_caption(
        "How fast algorithms improve, read off the frontier's ECI: its climb less "
        "what compute growth adds, as a multiple of the 2024–25 average. Chart 1 "
        "starts where this ends.",
        ("its climb less what compute growth adds",
         f"Compute adds ~{compute_pts:.1f} ECI points a year at the frontier-grade "
         f"exchange rate. The US frontier's 2024–25 average was ~{algo_pts + compute_pts:.1f} "
         f"a year, ~{algo_pts:.1f} of it algorithmic: that is 1×. METR found compute "
         "growth did not speed up, so the rise is algorithmic."),
        ("the 2024–25 average",
         "The US frontier on Epoch's ECI, Jan 2024 to Dec 2025. METR's own ~2× is a "
         "different ratio: total AECI growth against Anthropic's slow 2024–25."))
    eci_today = float(st.session_state.get("tk_eci_today", _TK_ECI_TODAY))
    # Built outside `_build`, so the figure memo keys on the data, not only on code.
    series = []
    d, v = _metr_pace_series()
    series.append(("Best US model as trained, any lab: the model's input",
                   d, v, '#c0392b', 3.5, True))
    anth = sorted((r['date'], r['eci']) for r in _metr_on_eci() if r['kind'] != 'not_frontier')
    series.append(("Anthropic's best, internal included", [a for a, _ in anth],
                   [b for _, b in anth], '#d8774f', 2, False))
    fr = [m for m in _eci_pace_frontier("US best") if m['date'] >= _METR_WINDOW_FROM]
    series.append(("Best public US model, any lab", [m['date'] for m in fr],
                   [m['eci_score'] for m in fr], '#95a5a6', 2, False))

    def _build():
        fig = go.Figure()
        fig.add_hline(y=1.0, line=dict(color='#bbb', width=1))
        grid_end = today
        for label, dates, vals, color, width, band in series:
            last = min(dates[-1], grid_end)
            grid = [_TK_PACE_BASE[0] + timedelta(days=int(k))
                    for k in range(0, (last - _TK_PACE_BASE[0]).days + 1, 14)]
            est = _metr_local_slope(dates, vals, grid)
            mid = [pace(m) for m, _ in est]
            if band:
                lo = [pace(m - 1.2816 * e) for m, e in est]
                hi = [pace(m + 1.2816 * e) for m, e in est]
                fig.add_trace(go.Scatter(
                    x=grid + grid[::-1], y=hi + lo[::-1], fill='toself', mode='lines',
                    fillcolor='rgba(192,57,43,0.12)', line=dict(width=0),
                    hoverinfo='skip', showlegend=False))
            if band and grid[-1] < today:
                # From the latest model to today: the line's last value carried
                # flat, dotted, to the diamond that is the model's start.
                fig.add_trace(go.Scatter(
                    x=[grid[-1], today], y=[mid[-1], mid[-1]], mode='lines',
                    line=dict(color=color, width=2, dash='dot'), hoverinfo='skip',
                    showlegend=False))
            fig.add_trace(go.Scatter(
                x=grid, y=mid, mode='lines', name=label,
                line=dict(color=color, width=width, dash=None if band else 'dot'),
                hovertemplate=f"{label}<br>%{{x|%b %Y}}: %{{y:.2f}}× the 2024–25 average"
                              "<extra></extra>"))
        now = pace(eci_today)
        fig.add_trace(go.Scatter(
            x=[today], y=[now], mode='markers+text', showlegend=False,
            text=[f"today (est.) {now:.2f}×: the model's start"], textposition='bottom left',
            textfont=dict(size=12),
            marker=dict(symbol='diamond', size=13, color=_TK_PACE_COLOR,
                        line=dict(color='white', width=1)),
            hovertemplate=f"The model's pace today: {eci_today:g} ECI points a year "
                          f"(*Today's ECI growth*) = {now:.2f}×<extra></extra>"))
        _add_today_vline(fig)
        fig.update_layout(
            height=340, margin=dict(l=50, r=30, t=20, b=20),
            xaxis=dict(title='Date', range=[_TK_PACE_BASE[0] - timedelta(days=20),
                                            today + timedelta(days=30)],
                       gridcolor='rgba(0,0,0,0.10)'),
            yaxis=dict(title='Research pace (× 2024–25 average)', rangemode='tozero',
                       gridcolor='rgba(0,0,0,0.10)'),
            plot_bgcolor='white', paper_bgcolor='white', font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, y=-0.22, yanchor='top', font=dict(size=11)),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)
    smoothed = f"smoothed over ~{12 * _METR_PACE_BW_YEARS:g} months"
    _fn_caption(
        f"Source: [METR]({_METR_ACCEL_SOURCE_URL}) and Epoch's ECI, each climb "
        f"{smoothed}. The model starts from the thick line.",
        (smoothed,
         "Gaussian-kernel local-linear slope, no break imposed; the band is its 80% "
         "interval. The thick line is the US frontier as trained: the best model from "
         "any lab, public ones at release and Anthropic's and OpenAI's internal ones projected onto "
         "Epoch's scale at first internal use. Anthropic alone climbs faster partly "
         "because it was catching up; the public line dates models at release and lags. *Today's ECI growth* in the sidebar sets "
         "the model's start; its default is the thick line at the latest model."))


def _tk_render_pace_vs_metr():
    """The table walking METR's ~2× to the model's pace, under its own
    expander below the evidence-to-pace diagram."""
    eci_today = float(st.session_state.get("tk_eci_today", _TK_ECI_TODAY))
    # Markdown, not st.table: st.table caps a text cell's width, wrapping the
    # long first column while the table still fills the page.
    t = _tk_pace_comparison(eci_today)
    st.markdown("| What is measured | Points a year | Ratio |\n|---|--:|--:|\n" + "\n".join(
        f"| {w} | {p} | {r} |" for w, p, r in zip(*t.values())))
    _fn_caption(
        "METR's ratio and this pace answer different questions: whose models, which "
        "index, against which baseline, and whether compute's share is taken out.",
        ("different questions",
         "Anthropic was catching up in 2024–25, so its ratio against its own slow "
         "baseline is inflated; AECI runs ahead of Epoch's ECI on recent Claude models; "
         "the pace counts algorithms only, so compute's points a year come off first; "
         f"and the smoothed slope reads the latest ~{12 * _METR_PACE_BW_YEARS:g} months, "
         "when the climb levelled, where METR averages everything since Oct 2025."))


def _tk_add_markers(fig, markers, line_color="#b0b0b0", text_color="#888"):
    """The milestones' median dates, `markers` as [(label, date)], as dotted
    verticals labelled at the top, alternate labels a step lower."""
    for i, (label, when) in enumerate(markers):
        fig.add_vline(x=when, line_dash="dot", line_color=line_color, line_width=1)
        fig.add_annotation(x=when, y=1.0 - 0.07 * (i % 2), yref="paper",
                           text=label, showarrow=False, xanchor="left",
                           font=dict(size=11, color=text_color))


def _tk_rgba(color, alpha):
    """A `#rrggbb` colour as an `rgba(...)` string at `alpha`."""
    rgb = tuple(int(color[j:j + 2], 16) for j in (1, 3, 5))
    return f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha})"


def _tk_ci_captions(col, label, bound):
    """The 80% and 90% CI captions under a card, `bound(p)` the text at quantile p."""
    for level, lo, hi in ((80, 0.1, 0.9), (90, 0.05, 0.95)):
        _tk_ci(col, level, label).caption(f"{level}% CI: {bound(lo)} \u2013 {bound(hi)}")


def _tk_pace_fig(result, today, markers=(), history=None,
                 today_note="from today's ECI growth",
                 capability=False):
    """Research pace in multiples of 2025, actual vs AI frozen at today; with
    `capability`, the pace with headcount, compute and difficulty held at today's.

    `markers` is [(label, date)] drawn as dotted verticals: the milestones'
    median dates, so the reader sees where on the curve each one lands.
    `history` is `_tk_pace_history()`'s output, drawn fainter behind a Today
    line since it is reconstructed rather than simulated.
    """
    p = result["workflow_progress"]
    x = _tk_dates(result, today)
    fig = go.Figure()
    if history is not None:
        hx, hq = history
        fig.add_trace(go.Scatter(x=hx, y=hq[:, 0], mode="lines", line=dict(width=0),
                                 name="Reconstructed past: 10th percentile",
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=hx, y=hq[:, 2], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(127,127,127,0.15)",
                                 name="Reconstructed past: middle 80%",
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=hx, y=hq[:, 1], mode="lines", name="Past year (reconstructed from 1\u00d7 in mid-2025)",
            line=dict(color="#7f8c8d", width=2, dash="dot"),
            hovertemplate="%{x|%b %Y}<br>%{y:.2f}\u00d7 the 2025 pace"
                          "<extra>Reconstructed</extra>"))
        fig.add_vline(x=today, line_color="#555", line_width=1.5)
        fig.add_annotation(x=today, y=0.5, yref="paper", showarrow=False,
                           text=f"Today: {hq[-1, 1]:.1f}\u00d7 ({today_note})",
                           xanchor="right", textangle=-90,
                           font=dict(size=11, color="#555"))
    lines = ((("capability_2025_quantiles", "Pace from capability", "#2980b9", None),)
             if capability else
             (("reference_2025_quantiles", "If AI stopped improving today",
               "#7f8c8d", "dash"),
              ("pace_2025_quantiles", "Modeled research pace", "#2980b9", None)))
    view = _TK_CAPABILITY_VIEW if capability else _TK_PACE_VIEW
    for key, name, color, dash in lines:
        q = p[key]
        if dash is None:
            fig.add_trace(go.Scatter(x=x, y=q[:, 0], mode="lines",
                                     line=dict(width=0), hoverinfo="skip",
                                     name=f"{name}: 10th percentile",
                                     showlegend=False))
            fig.add_trace(go.Scatter(x=x, y=q[:, 2], mode="lines",
                                     line=dict(width=0), fill="tonexty",
                                     fillcolor="rgba(41,128,185,0.18)",
                                     name="Middle 80% of scenarios",
                                     hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=x, y=q[:, 1], mode="lines", name=name,
            line=dict(color=color, width=2.5, dash=dash),
            hovertemplate="%{x|%b %Y}<br>%{y:.1f}× the 2025 pace"
                          "<extra>" + name + "</extra>"))
    for level in _TK_PACE_GUIDES:
        fig.add_hline(y=level, line_dash="dot", line_color="#999", line_width=1)
    # A runaway's pace reaches ~1e300: hold the view to the readable range,
    # letting those scenarios run off the top.
    lows = [p[key][:, 0] for key, *_ in lines]
    highs = [p[key][:, 2] for key, *_ in lines]
    if history is not None:
        lows.append(history[1][:, 0])
        highs.append(history[1][:, 2])
    low = max(min(float(np.nanmin(v)) for v in lows), 0.1) / 1.3
    high = min(max(max(float(np.nanmax(v)) for v in highs), 10) * 1.3, view)
    _tk_add_markers(fig, markers)
    fig.update_layout(
        height=420, margin=dict(l=55, r=20, t=30, b=40),
        xaxis=dict(range=[history[0][0] if history is not None else x[0], x[-1]]),
        yaxis=dict(type="log", title="Research pace (× the 2025 pace)",
                   range=[np.log10(low), np.log10(high)],
                   tickvals=[0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000,
                             1e4, 1e5, 1e6],
                   ticktext=["0.5×", "1×", "2×", "5×",
                             "10×", "20×", "50×", "100×",
                             "200×", "500×", "1,000×", "10,000×", "100,000×",
                             "1,000,000×"]),
        legend=dict(orientation="h", y=-0.12), hovermode="closest")
    return fig


def _tk_evidence_fig(params):
    """The three RSI series behind Takeoff's rates, each with its fitted trend
    and the setting it feeds named in the panel title."""
    from plotly.subplots import make_subplots

    def _line(rows, xs, fit):
        base, icpt, slope = fit
        days = np.array([(d - base).days for d in xs], dtype=float)
        return np.exp(icpt + slope * days)

    nxt = datasets.rsi_dir_frontier_all()
    odds = [r['better'] / (100 - r['better']) for r in nxt]
    survey = load_rsi_survey()
    exps = load_rsi_experiments()
    _sbase, s_icpt, s_slope = _rsi_survey_fit(survey)
    panels = [
        (f"Next-step + TasteVal \u2192 judgment {params['taste_slope']:g}",
         nxt, odds, "Win odds vs researcher", _rsi_dir_fit(nxt), True, "#8e44ad"),
        (f"Staff speedup \u2192 coding labor {params['coding_slope']:g}",
         survey, [r['uplift'] for r in survey], "Self-reported output (\u00d7)",
         (survey[0]['date'], s_icpt, s_slope), False, "#d68910"),
        ("Experiments/researcher \u2192 judgment fit",
         exps, [r['mult'] for r in exps], "\u00d7 2025", _rsi_experiment_fit(exps),
         False, _TK_PACE_COLOR),
    ]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[p[0] for p in panels],
                        horizontal_spacing=0.09)
    for col, (title, rows, ys, ytitle, fit, logit, color) in enumerate(panels, 1):
        xs = [r['date'] for r in rows]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name=title.split(" \u2192")[0],
            marker=dict(color=color, size=7), showlegend=False,
            hovertemplate="%{x|%b %Y}<br>%{y:.2f}<extra></extra>"), row=1, col=col)
        grid = [xs[0] + (xs[-1] - xs[0]) * k / 40 for k in range(41)]
        fit_y = (np.exp(fit[1] + fit[2] * np.array([(d - fit[0]).days for d in grid]))
                 if logit else _line(rows, grid, fit))
        if rows is survey:                    # fitted on the gain over no AI
            fit_y = fit_y + 1
        fig.add_trace(go.Scatter(x=grid, y=fit_y, mode="lines", name="Trend",
                                 line=dict(color=color, width=1.5, dash="dash"),
                                 hoverinfo="skip", showlegend=False), row=1, col=col)
        fig.update_yaxes(type="log", title_text=ytitle, row=1, col=col)
    # The experiment trend carried to today, marked at its own value.
    today, pace = params.get("today"), params.get("pace_today")
    if today is not None and pace is not None:
        base, icpt, slope = _rsi_experiment_fit(exps)
        tail = [exps[-1]['date'] + (today - exps[-1]['date']) * k / 20 for k in range(21)]
        fig.add_trace(go.Scatter(
            x=tail, y=np.exp(icpt + slope * np.array([(d - base).days for d in tail])),
            mode="lines", line=dict(color=_TK_PACE_COLOR, width=1.5, dash="dot"),
            hoverinfo="skip", showlegend=False), row=1, col=3)
        trend = float(np.exp(icpt + slope * (today - base).days))
        fig.add_trace(go.Scatter(
            x=[today], y=[trend], mode="markers+text",
            text=[f"today (est.) {trend:.1f}\u00d7: trend"],
            textposition="middle left", textfont=dict(size=11),
            marker=dict(symbol="diamond", size=11, color=_TK_PACE_COLOR,
                        line=dict(color="white", width=1)),
            showlegend=False,
            hovertemplate=f"Today: {trend:.1f}\u00d7 2025 on the experiment trend. It "
                          "feeds the judgment fit, not today's pace (which is "
                          f"{pace:g}\u00d7, from today's ECI growth).<extra></extra>"),
            row=1, col=3)
    fig.update_annotations(font_size=12)
    fig.update_layout(height=280, margin=dict(l=50, r=15, t=40, b=30))
    return fig


def _tk_factors_fig(result, today):
    """What multiplies into the research pace, each relative to today (median
    over scenarios): human labor, AI capabilities and compute (the labor and
    experiments input, split exactly), research judgment, and difficulty,
    drawn as the divisor it is. Their product is the pace."""
    m = result["workflow_progress"]["factor_medians"]
    x = _tk_dates(result, today)
    fig = go.Figure()
    for name, key, color, dash in (
            ("Human researchers", "labor", "#16a085", None),
            ("AI capabilities", "ai", "#d68910", None),
            ("Compute", "compute", "#2980b9", None),
            ("Research judgment", "judgment", "#8e44ad", None),
            ("Harder ideas (divides)", "difficulty", "#c0392b", None),
            ("Net research pace", "pace", "#333", "dot")):
        rel = np.exp(m[key])
        fig.add_trace(go.Scatter(
            x=x, y=rel, mode="lines", name=name,
            line=dict(color=color, width=2.5 if dash is None else 2, dash=dash),
            hovertemplate="%{x|%b %Y}<br>%{y:.3g}\u00d7 today<extra>" + name + "</extra>"))
    fig.add_hline(y=1, line_color="#999", line_width=1)
    fig.update_layout(
        height=340, margin=dict(l=55, r=20, t=20, b=40),
        xaxis=dict(range=[x[0], x[-1]]),
        yaxis=dict(type="log", title="Multiplier vs today (median)",
                   range=[-np.log10(_TK_FACTOR_VIEW), np.log10(_TK_FACTOR_VIEW)]),
        legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    return fig


def _tk_multiply_fig(result, pace_today, at_years, at_label):
    """Today's pace times each factor's median change to `at_years`, as
    stacked steps on a log scale, ending at the net pace's own median."""
    wp = result["workflow_progress"]
    years = np.asarray(wp["years"])
    k = int(np.argmin(np.abs(years - at_years)))
    m = wp["factor_medians"]
    lg = lambda v: float(np.clip(v, -700, 700)) / np.log(10)   # ln -> log10
    steps = [("Today's pace", np.log10(pace_today), _TK_PACE_COLOR, True)] + [
        (name, lg(m[key][k]), color, False) for name, key, color in (
            ("Compute", "compute", "#2980b9"),
            ("Human researchers", "labor", "#16a085"),
            ("AI capabilities", "ai", "#d68910"),
            ("Research judgment", "judgment", "#8e44ad"),
            ("Harder ideas", "difficulty", "#c0392b"))]
    net = float(wp["pace_2025_quantiles"][k, 1])
    names, bases, heights, colors, texts, hovers = [], [], [], [], [], []
    level = 0.0
    for name, step, color, absolute in steps:
        base = 0.0 if absolute else level
        names.append(name)
        bases.append(base)
        heights.append(step)
        colors.append(color)
        level = base + step
        mult = 10 ** step
        texts.append(f"{mult:.3g}×" if absolute or mult >= 1 else f"÷{1 / mult:.3g}")
        hovers.append(f"{name}: {texts[-1]}<br>running product {10 ** level:.3g}× 2025")
    product = 10 ** level
    names.append(f"Net pace ({at_label})")
    bases.append(0.0)
    # A runaway median pace can overflow to inf: hold the bar at the factors' own bound.
    heights.append(lg(np.log(net)) if net > 0 else 0.0)
    colors.append("#333")
    texts.append(f"{net:.3g}×")
    hovers.append(f"Median net pace: {net:.3g}× 2025<br>The product of the medians "
                  f"above is {product:.3g}×; medians don't multiply exactly.")
    fig = go.Figure(go.Bar(
        x=names, y=heights, base=bases, marker_color=colors, text=texts,
        textposition="outside", cliponaxis=False, hovertext=hovers,
        hovertemplate="%{hovertext}<extra></extra>"))
    # Dotted connectors carry the running product from bar to bar.
    for i in range(len(steps)):
        top = bases[i] + heights[i]
        fig.add_shape(type="line", x0=i + 0.4, x1=i + 0.6, y0=top, y1=top,
                      line=dict(color="#999", width=1, dash="dot"))
    tops = [b + h for b, h in zip(bases, heights)] + bases
    lo, hi = np.floor(min(tops)) - 0.3, np.ceil(max(tops)) + 0.5
    ticks = np.arange(np.floor(lo), np.ceil(hi) + 1, max(1, np.ceil((hi - lo) / 12)))
    fig.update_layout(
        height=340, margin=dict(l=55, r=20, t=20, b=40), showlegend=False,
        yaxis=dict(title="× 2025 (log)", range=[lo, hi], tickvals=ticks,
                   ticktext=[f"{10 ** t:g}×" if t >= 0 else f"1/{10 ** -t:g}×"
                             for t in ticks], zeroline=True))
    return fig, product, net


def _tk_compute_fig(result, today, slow_date, hist=None, markers=()):
    """The compute going in: each scenario's largest training run as a
    multiple of today's (median, middle 80%), any post-RSI boost included,
    against the historical trend continued, with the date its growth slows
    marked."""
    years = result["workflow_progress"]["years"]
    x = _tk_dates(result, today)
    level = np.exp(result["workflow_progress"]["compute_log"])
    q = np.quantile(level, [.1, .5, .9], axis=0).T
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=q[:, 0], mode="lines", line=dict(width=0),
                             name="Compute: 10th percentile", hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=q[:, 2], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(41,128,185,0.15)",
                             name="Middle 80% of scenarios", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=x, y=q[:, 1], mode="lines", name="Compute in the model",
        line=dict(color="#2980b9", width=2.5),
        hovertemplate="%{x|%b %Y}<br>%{y:.3g}× today<extra>Median</extra>"))
    if hist:
        fig.add_trace(go.Scatter(
            x=x, y=np.exp(hist * years), mode="lines",
            name=f"Historical trend continued ({np.exp(hist):.1f}×/yr)",
            line=dict(color="#7f8c8d", width=1.5, dash="dash"),
            hovertemplate="%{x|%b %Y}<br>%{y:.3g}× today<extra>Trend</extra>"))
    fig.add_vline(x=slow_date, line_dash="dot", line_color="#b0b0b0", line_width=1)
    fig.add_annotation(x=slow_date, y=0.0, yref="paper", showarrow=False, xanchor="left",
                       yanchor="bottom",
                       text=f"Growth keeps {result['params']['compute_slowdown']:g}% "
                            "of its rate", font=dict(size=11, color="#888"))
    fig.add_vline(x=today, line_color="#555", line_width=1.5)
    _tk_add_markers(fig, markers)
    fig.update_layout(
        height=340, margin=dict(l=55, r=20, t=30, b=40),
        xaxis=dict(range=[x[0], x[-1]]),
        yaxis=dict(type="log", title="Largest training run, × today"),
        legend=dict(orientation="h", y=-0.15), hovermode="closest")
    return fig


def _tk_compute_split_fig(result, today, markers=()):
    """The compute going in, split: `_tk_compute_fig`'s median budget times
    `_tk_split_fig`'s median shares, stacked, as a multiple of today's whole
    budget, so the top edge is the median budget and today's bands are today's
    split. Each part's own per-draw middle 80% is in the hover."""
    wp = result["workflow_progress"]
    x = _tk_dates(result, today)
    level = np.exp(wp["compute_log"])
    total = np.median(level, axis=0)
    train = result["params"]["training_share"] / 100
    agents = wp["agent_share"].astype(float)
    agent_mid = np.median(agents, axis=0)
    fig = go.Figure()
    for name, stacked, draws, color in (
            ("Training", total * train, level * train, "#7f8c8d"),
            ("Experiments", total * (1 - train - agent_mid), level * (1 - train - agents),
             "#2980b9"),
            ("Running AI researchers", total * agent_mid, level * agents, "#d68910")):
        q = np.quantile(draws, [.1, .9], axis=0).T
        fig.add_trace(go.Scatter(
            x=x, y=stacked, mode="lines", stackgroup="parts", name=name,
            line=dict(color=color, width=1), fillcolor=color,
            text=[f"{v:.3g}× (middle 80%: {lo:.3g}–{hi:.3g}×)"
                  for v, (lo, hi) in zip(stacked, q)],
            hovertemplate="%{x|%b %Y}<br>%{text}<extra>" + name + "</extra>"))
    fig.add_vline(x=today, line_color="#555", line_width=1.5)
    _tk_add_markers(fig, markers)
    fig.update_layout(height=340, margin=dict(l=55, r=20, t=30, b=40),
                      xaxis=dict(range=[x[0], x[-1]]),
                      yaxis=dict(type="log", title="× today's total compute"),
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    return fig


def _tk_split_fig(result, today, markers=()):
    """How the compute is split: training's fixed share, and the rest between
    running AI researchers and experiments (median, the AI researchers' middle
    80% in the hover), stacked to 100%."""
    p = result["params"]
    train = p["training_share"] / 100
    pool = 1 - train
    q = result["workflow_progress"]["agent_share_quantiles"]
    x = _tk_dates(result, today)
    agents = q[:, 1]
    fig = go.Figure()
    for name, values, color, hover in (
            ("Training", np.full(len(x), train), "#7f8c8d", None),
            ("Running AI researchers", agents, "#d68910",
             [f"{100 * m:.0f}% (middle 80%: {100 * lo:.0f}\u2013{100 * hi:.0f}%)"
              for lo, m, hi in q]),
            ("Experiments", pool - agents, "#2980b9", None)):
        fig.add_trace(go.Scatter(
            x=x, y=100 * values, mode="lines", stackgroup="split", name=name,
            line=dict(color=color, width=1), fillcolor=color,
            text=hover if hover else [f"{100 * v:.0f}%" for v in values],
            hovertemplate="%{x|%b %Y}<br>%{text}<extra>" + name + "</extra>"))
    _tk_add_markers(fig, markers, line_color="#555", text_color="#555")
    fig.update_layout(height=300, margin=dict(l=55, r=20, t=20, b=40),
                      xaxis=dict(range=[x[0], x[-1]]),
                      yaxis=dict(range=[0, 100], ticksuffix="%", title="Share of compute"),
                      legend=dict(orientation="h", y=-0.18), hovermode="x unified")
    return fig


def _tk_dist_fig(rsi, ultra, gap, today, view_end, sim_end):
    """Section 4: density (top) and cumulative share (bottom) of the RSI and
    ultraintelligence dates (left, calendar, cropped to the chart year) and of
    the RSI-to-ultraintelligence gap (right, among draws reaching RSI by
    `sim_end`; a gap past it counts in the denominator, never arriving)."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=2, shared_xaxes="columns", vertical_spacing=0.08,
                        horizontal_spacing=0.09,
                        subplot_titles=["When each milestone arrives",
                                        "RSI \u2192 ultraintelligence", "", ""])
    month = 1 / 12
    view_years = (view_end - today).total_seconds() / (365.25 * 86400)
    # At least one bin on the last day of the chart's year (`test_the_date_chart_draws_on_the_years_last_day`).
    edges = np.arange(0, max(view_years, month / 2) + month, month)
    mids = [today + timedelta(days=float(y * 365.25)) for y in (edges[:-1] + edges[1:]) / 2]
    for name, samples, color in (("RSI", rsi, "#d68910"),
                                 ("Ultraintelligence", ultra, "#c0392b")):
        by_end = 100 * np.mean(samples <= view_years)
        fig.add_trace(go.Scatter(
            x=mids, y=_tk_density(samples, edges) / 12 * 100, mode="lines", name=name,
            line=dict(color=color, width=2.5), fill="tozeroy", legendgroup=name,
            hovertemplate="%{x|%b %Y}: %{y:.1f}% of scenarios<extra>" + name + "</extra>"),
            row=1, col=1)
        fig.add_trace(go.Scatter(
            x=mids, y=100 * takeoff.cdf(samples, (edges[:-1] + edges[1:]) / 2), mode="lines",
            name=name, line=dict(color=color, width=2.5), legendgroup=name, showlegend=False,
            hovertemplate="By %{x|%b %Y}: %{y:.0f}%<extra>" + name
                          + f" ({by_end:.0f}% by the chart's end)</extra>"),
            row=2, col=1)
    # Ultraintelligence before RSI reads 0, as on the gap cards
    # (`test_the_gap_chart_starts_at_zero`).
    gap = np.maximum(gap, 0.0)
    finite = gap[np.isfinite(gap)]
    lo = 0.0
    hi = max(1.0, np.ceil(np.quantile(finite, 0.99))) if finite.size else 5.0
    g_edges = np.arange(lo, hi + month, month)
    g_mids = (g_edges[:-1] + g_edges[1:]) / 2
    spans = [_tk_span(v, sim_end) for v in g_mids]
    fig.add_trace(go.Scatter(
        x=g_mids, y=_tk_density(gap, g_edges) / 12 * 100, mode="lines", customdata=spans,
        name="RSI \u2192 ultraintelligence", line=dict(color="#8e44ad", width=2.5),
        fill="tozeroy", legendgroup="gap",
        hovertemplate="%{customdata}: %{y:.1f}% of scenarios<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Scatter(
        x=g_mids, y=100 * takeoff.cdf(gap, g_mids), mode="lines", showlegend=False,
        name="RSI \u2192 ultraintelligence", line=dict(color="#8e44ad", width=2.5),
        customdata=spans, legendgroup="gap",
        hovertemplate="Within %{customdata}: %{y:.0f}%<extra></extra>"), row=2, col=2)
    # Six months gets its own tick only where the axis is short enough to fit it.
    ticks = [v for v in (-2, -1, 0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10)
             if g_edges[0] <= v <= g_edges[-1] and (v != 0.5 or g_edges[-1] - g_edges[0] <= 4)]
    fig.update_xaxes(tickvals=ticks, col=2, tickangle=0, ticktext=[
        "0" if v == 0 else f"{v:g} yr" if abs(v) >= 1 else _tk_span(v, sim_end)
        for v in ticks])
    fig.add_vline(x=0, line_color="#999", line_width=1, row=1, col=2)
    fig.add_vline(x=0, line_color="#999", line_width=1, row=2, col=2)
    fig.update_yaxes(title_text="% of scenarios per month", row=1, col=1, rangemode="tozero")
    fig.update_yaxes(rangemode="tozero", row=1, col=2)
    fig.update_yaxes(title_text="Cumulative %", range=[0, 100], row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=2)
    fig.update_xaxes(range=[today, view_end], col=1)
    fig.update_xaxes(range=[g_edges[0], g_edges[-1]], col=2)
    fig.update_layout(height=560, margin=dict(l=55, r=20, t=40, b=40),
                      legend=dict(orientation="h", y=-0.12))
    return fig


# Where the 2024-25 pace line leaves the measured frontier.
_TK_BASE_LINE_FROM = datetime(2026, 1, 1)


def _tk_eci_fig(result, today, eci, markers=(), futures=False):
    """Projected ECI (median, middle 80%) against today's trend continued,
    with the measured US frontier since 2024 leading into it; with `futures`,
    the single scenarios `_tk_single_futures` picks as thin lines."""
    x = _tk_dates(result, today)
    years = result["workflow_progress"]["years"]
    q = np.quantile(eci["paths"], [.1, .5, .9], axis=0).T
    fig = go.Figure()
    past = [m for m in eci["frontier"] if m['date'] >= datetime(2024, 1, 1)]
    fig.add_trace(go.Scatter(
        x=[m['date'] for m in past], y=[m['eci_score'] for m in past],
        mode="lines+markers", name="Measured: US frontier",
        line=dict(color=_TK_US["light"], width=1.5, shape="hv"), marker=dict(color=_TK_US["light"], size=6),
        text=[m['name'] for m in past],
        hovertemplate="%{text}<br>%{x|%b %Y}: %{y:.1f}<extra></extra>"))
    # The trained frontier: public models plus the labs' internal ones
    # projected onto Epoch's scale, joined (dotted) to where projections start.
    trained = [m for m in eci.get("trained", []) if m['date'] >= datetime(2024, 1, 1)]
    if trained:
        internal = {r['model'] for r in _metr_on_eci() + _oeci_internal_on_eci()
                    if r['kind'] == 'internal'}
        inner = [m for m in trained if m['name'] in internal]
        fig.add_trace(go.Scatter(
            x=[m['date'] for m in trained] + [today],
            y=[m['eci_score'] for m in trained] + [trained[-1]['eci_score']],
            mode="lines", name="Trained frontier (internal models included)",
            line=dict(color=_TK_US["dark"], width=1.5, shape="hv"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=[m['date'] for m in inner], y=[m['eci_score'] for m in inner],
            mode="markers", name="Internal models (ECI projected)",
            marker=dict(color=_TK_US["dark"], symbol="square-open", size=8, line=dict(width=2)),
            text=[m['name'] for m in inner],
            hovertemplate="%{text} (internal)<br>%{x|%b %d, %Y}: ECI %{y:.1f} "
                          "projected<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[trained[-1]['date'], today], y=[trained[-1]['eci_score'], eci["now"]],
            mode="lines", line=dict(color=_TK_US["line"], width=1.5, dash="dot"),
            hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=q[:, 0], mode="lines", line=dict(width=0),
                             name="Projected ECI: 10th percentile",
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=q[:, 2], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=_TK_US["band"],
                             name="Middle 80% of scenarios", hoverinfo="skip"))
    if futures:
        coding = np.asarray(result["coding_at"], dtype=float)
        rsi = np.asarray(result["events"]["RSI"], dtype=float)
        for i, (pct, s) in enumerate(_tk_single_futures(eci["paths"], rsi)):
            fig.add_trace(go.Scatter(
                x=x, y=eci["paths"][s], mode="lines", name="Single futures",
                legendgroup="futures", showlegend=i == 0, opacity=0.55,
                line=dict(color=_TK_US["line"], width=1),
                hovertemplate=f"{pct}th-percentile RSI date<br>Coding automated "
                              f"{_tk_date(coding[s], today)}, RSI {_tk_date(rsi[s], today)}"
                              "<br>%{x|%b %Y}: ECI %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=x, y=q[:, 1], mode="lines", name="Projected ECI",
        line=dict(color=_TK_US["line"], width=2.5),
        hovertemplate="%{x|%b %Y}<br>ECI %{y:.0f}<extra>Median, best trained "
                      "model</extra>"))
    fig.add_trace(go.Scatter(
        x=x, y=eci["now"] + eci["ppy"] * years, mode="lines",
        name="Today's trend continued", line=dict(color="#7f8c8d", width=1.5, dash="dash"),
        hovertemplate="%{x|%b %Y}<br>ECI %{y:.0f}<extra>Trend</extra>"))
    base_line = _tk_eci_base_line(eci, x[-1])
    if base_line is not None:
        fig.add_trace(go.Scatter(
            x=base_line[0], y=base_line[1], mode="lines", name=base_line[2],
            line=dict(color="#7f8c8d", width=1.5, dash="dot"),
            hovertemplate="%{x|%b %Y}<br>ECI %{y:.0f}<extra>2024\u201325 pace</extra>"))
    fig.add_vline(x=today, line_color="#555", line_width=1.5)
    _tk_add_markers(fig, markers)
    fig.update_layout(
        height=420, margin=dict(l=55, r=20, t=30, b=40),
        xaxis=dict(range=[past[0]['date'] if past else x[0], x[-1]]),
        yaxis=dict(title="ECI (Epoch Capabilities Index)",
                   range=[min(m['eci_score'] for m in past) - 10,
                          eci["ultra_level"] + _TK_ECI_VIEW_PAST_ULTRA]),
        legend=dict(orientation="h", y=-0.12), hovermode="closest")
    return fig


_TK_TREND_LABELS = (("Today's trend continued", "Today's trend"),
                    ("2024\u201325 pace from end-2025", "2024\u201325 pace"))


def _tk_label_trends(fig):
    """Light labels just above each trend line where the view ends (the lines
    run past it), so they survive *Project through*."""
    def secs(v):
        return np.datetime64(str(v)[:19], "s").astype("int64")

    end = fig.layout.xaxis.range[1]
    for trace in fig.data:
        text = next((t for n, t in _TK_TREND_LABELS if (trace.name or "").startswith(n)), None)
        if text is None:
            continue
        xs = np.array([secs(v) for v in trace.x])
        fig.add_annotation(x=end, y=float(np.interp(secs(end), xs, list(trace.y))), text=text,
                           showarrow=False, xanchor="right", yanchor="bottom",
                           font=dict(color="#95a5a6", size=11))
    return fig


def _tk_eci_base_line(eci, end):
    """(dates, ECI, name) of the US frontier's 2024-25 average pace continued
    from its level at the end of 2025 (the trained frontier when there is one,
    the last model trained by then) to `end`; None without a model by then."""
    rows = [m for m in (eci.get("trained") or eci["frontier"]) if m['date'] < _TK_BASE_LINE_FROM]
    if not rows or end <= _TK_BASE_LINE_FROM:
        return None
    start = max(m['eci_score'] for m in rows)
    ppy = _tk_eci_scale(takeoff.DEFAULTS)[2]
    years = (end - _TK_BASE_LINE_FROM).days / 365.25
    return ([_TK_BASE_LINE_FROM, end], [start, start + ppy * years],
            f"2024\u201325 pace from end-2025 ({ppy:.1f}/yr)")


def _tk_eci_rate_fig(result, today, eci, markers=()):
    """ECI points gained a year: the scenarios' median and middle 80%, against
    today's setting and the US frontier's 2024-25 average (the 1x pace).
    None when the view is shorter than the centred window, leaving no points."""
    years = np.asarray(result["workflow_progress"]["years"], dtype=float)
    mid, q = _tk_eci_rate_quantiles(eci, years)
    if not len(mid):
        return None
    x =[today + timedelta(days=float(y * 365.25)) for y in mid]
    q = np.clip(q, 0.1, _TK_ECI_RATE_VIEW * 10)
    base = _tk_eci_scale(takeoff.DEFAULTS)[2]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=q[:, 0], mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=q[:, 2], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=_TK_US["band"],
                             name="Middle 80% of scenarios", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=x, y=q[:, 1], mode="lines", name="ECI gained a year (median)",
        line=dict(color=_TK_US["line"], width=2.5),
        hovertemplate="%{x|%b %Y}<br>%{y:.0f} ECI points a year<extra>Median</extra>"))
    for y, name, dash in ((eci["ppy"], f"Today's setting: {eci['ppy']:g}/yr", "dash"),
                          (base, f"2024–25 average: {base:.1f}/yr", "dot")):
        fig.add_hline(y=y, line=dict(color="#7f8c8d", width=1.2, dash=dash))
        # By hand: on a log axis plotly reads an annotation's y as the exponent.
        fig.add_annotation(xref="x domain", x=0.99, y=np.log10(y), text=name,
                           showarrow=False, xanchor="right", yanchor="bottom",
                           font=dict(color="#7f8c8d", size=11))
    _tk_add_markers(fig, markers)
    fig.add_vline(x=today, line_color="#555", line_width=1.5)
    fig.update_layout(
        height=360, margin=dict(l=55, r=20, t=30, b=40),
        xaxis=dict(range=[today, x[-1]]),
        yaxis=dict(type="log", title="ECI points a year",
                   range=[np.log10(5), np.log10(_TK_ECI_RATE_VIEW)],
                   tickvals=[5, 10, 20, 50, 100, 200, 400],
                   ticktext=["5", "10", "20", "50", "100", "200", "400"]),
        legend=dict(orientation="h", y=-0.15), hovermode="closest")
    return fig


def _tk_yearly_fig(rows, today):
    """Bars of the median years of 2025-level ECI progress made in each
    calendar year, middle 80% as whiskers: the last full year measured, this
    year measured to today then projected, later years projected. Lines at 1
    (2025's own gain), and Forethought's 3 and 10."""
    years = [y for y, _, _ in rows]
    q = np.array([np.quantile(v, [.1, .5, .9]) for _, v, _ in rows])
    shown = np.minimum(q, _TK_YEARLY_VIEW)
    basis = {"measured": "measured", "partly": f"measured to {today:%b %-d}, then projected",
             "projected": "projected"}
    hover = []
    for (y, v, kind), (lo, m, hi) in zip(rows, q):
        text = f"{y} ({basis[kind]}): {_tk_yrs(m)} of 2025-level ECI progress"
        if kind != "measured":
            text += (f" (median)<br>Middle 80%: {_tk_yrs(lo)} to {_tk_yrs(hi)}<br>"
                     f"{100 * np.mean(v >= 3):.0f}% of scenarios make 3+ years, "
                     f"{100 * np.mean(v >= 10):.0f}% make 10+, "
                     f"{100 * np.mean(~np.isfinite(v)):.0f}% run away")
        hover.append(text)
    spread = [k != "measured" for _, _, k in rows]
    fig = go.Figure(go.Bar(
        x=years, y=shown[:, 1], name="Median scenario",
        marker_color=[_TK_YEARLY_COLORS[k] for _, _, k in rows],
        error_y=dict(type="data", symmetric=False,
                     array=np.where(spread, shown[:, 2] - shown[:, 1], 0),
                     arrayminus=np.where(spread, shown[:, 1] - shown[:, 0], 0),
                     color="#555", thickness=1.5),
        hovertext=hover, hoverinfo="text"))
    for level, label in ((1, f"{_TK_YEARLY_BASE_YEAR}'s pace"), (3, "3 years in one"),
                         (10, "10 years in one")):
        fig.add_hline(y=level, line_dash="dash" if level == 1 else "dot",
                      line_color="#777" if level == 1 else "#b0b0b0", line_width=1)
        # On a log axis an annotation's y is the exponent, so place it by hand.
        fig.add_annotation(x=0, xref="paper", xanchor="left", y=np.log10(level),
                           yanchor="bottom", text=label, showarrow=False,
                           font=dict(size=11, color="#888"))
    fig.update_layout(
        height=340, margin=dict(l=55, r=20, t=30, b=40), showlegend=False,
        xaxis=dict(tickmode="array", tickvals=years,
                   ticktext=[f"{y}<br><span style='font-size:10px'>{'measured' if k == 'measured' else 'partly measured' if k == 'partly' else ''}</span>"
                             for y, _, k in rows]),
        yaxis=dict(type="log", title="Years of 2025-level ECI progress",
                   range=[np.log10(0.3), np.log10(_TK_YEARLY_VIEW)]))
    return fig


def _tk_workforce_fig(result, today, markers=()):
    """Left: the research workforce in heads, humans and AI researchers.
    Right: in human full-time equivalents. Medians with middle-80% bands."""
    from plotly.subplots import make_subplots
    humans, hiring, decline, copies0 = _tk_workforce_settings()
    people, ais, fte = _tk_workforce(result, humans, copies0, hiring, decline)
    x = _tk_dates(result, today)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.09,
                        subplot_titles=["Researchers (heads)", "Human full-time equivalents"])
    # One legend entry per concept, shared by both panels (heads on the left,
    # full-time equivalents on the right); the total is right-hand only.
    for col, series in ((1, (("AI researcher copies", ais, "#d68910", "AI researchers"),
                             ("Human researchers", people, "#2980b9", "Human researchers"))),
                        (2, (("AI (FTE)", fte - people, "#d68910", "AI researchers"),
                             ("Humans (FTE)", people, "#2980b9", "Human researchers"),
                             ("Total (humans + AIs)", fte, "#c0392b",
                              "Total (humans + AI), FTE")))):
        for name, values, color, legend in series:
            # The total is a dotted median over the two parts, without a band.
            total = name.startswith("Total")
            q = np.quantile(values, [.1, .5, .9], axis=0)
            if not total:
                fig.add_trace(go.Scatter(x=x, y=q[0], mode="lines", line=dict(width=0),
                                         hoverinfo="skip", showlegend=False,
                                         name=name + " 10%"), row=1, col=col)
                fig.add_trace(go.Scatter(x=x, y=q[2], mode="lines", line=dict(width=0),
                                         fill="tonexty", hoverinfo="skip", showlegend=False,
                                         fillcolor=_tk_rgba(color, 0.15),
                                         name=name + " 90%"), row=1, col=col)
            fig.add_trace(go.Scatter(
                x=x, y=q[1], mode="lines", name=name, legendgroup=legend,
                legendgrouptitle=None, showlegend=(col == 1 or total),
                line=dict(color=color, width=3 if total else 2.5, dash="dash" if total else None),
                text=[_tk_count(v) for v in q[1]],
                hovertemplate="%{x|%b %Y}<br>%{text}<extra>" + name + "</extra>"),
                row=1, col=col)
            if col == 1 or total:
                fig.data[-1].name = legend
    for i, (label, when) in enumerate(markers):
        for col in (1, 2):
            fig.add_vline(x=when, line_dash="dot", line_color="#b0b0b0", line_width=1,
                          row=1, col=col)
        fig.add_annotation(x=when, y=1.0 - 0.07 * (i % 2), yref="paper", xref="x",
                           text=label, showarrow=False, xanchor="left",
                           font=dict(size=11, color="#888"))
    fig.update_yaxes(type="log", row=1, col=1, title_text="Researchers", exponentformat="B")
    fig.update_yaxes(type="log", row=1, col=2, exponentformat="B")
    fig.update_xaxes(range=[x[0], x[-1]])
    fig.update_layout(height=380, margin=dict(l=55, r=20, t=40, b=40),
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    return fig


def _tk_add_eras(fig, first, measured_to, today, end):
    """Shade and head a chart's three eras: past with readings, past without
    (the last reading to today) and future. In today-forward mode the past is
    off the axis and the legend takes the header's place, so nothing is drawn."""
    if _today_fwd_on():
        return
    # The last two headers hang off today, so neither the view's crop nor a
    # narrow no-data stretch runs them together.
    eras = [(first, measured_to, "<b>Past</b><br>measured", None, "center"),
            (measured_to, today, "<b>Past</b><br>no data", "rgba(120,120,120,0.20)", "right"),
            (today, end, "<b>Future</b><br>projected", "rgba(41,128,185,0.045)", "left")]
    for x0, x1, text, fill, side in eras:
        if x1 <= x0:
            continue
        if fill:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=fill, line_width=0, layer="below")
        fig.add_annotation(x=x0 + (x1 - x0) / 2 if side == "center" else today,
                           y=1.01, yref="paper", yanchor="bottom", xanchor=side, align=side,
                           xshift={"left": 6, "right": -6}.get(side, 0),
                           text=text, showarrow=False, font=dict(size=11, color="#555"))
    fig.add_annotation(x=today, y=0.14, yref="paper", xanchor="right", align="right",
                       text=f"<b>Today</b><br>{today:%b} {today.day}", showarrow=False,
                       font=dict(size=11, color="#333"))


def _tk_humans_fig(result, today, ladder=None, markers=(), trend=_TK_TREND_SAME,
                   prior=0.5):
    """The share of baseline human hours each research stage still takes,
    falling toward the RSI bar, with the milestones' median dates marked. With
    `ladder`, each stage's past is drawn faint with the run's own spread on
    its starting hours: solid where the index has a reading, dotted along the
    index's trend from the last one to the run's start today. A split `trend`
    reads each stage's past off its own work's trend (`_tk_split_path`)."""
    p = result["workflow_progress"]
    x = _tk_dates(result, today)
    series = [(name, 100 * p["human_quantiles"][:, :, i], color)
              for i, (name, color) in enumerate(zip(
                  takeoff.WORKFLOW_STAGES, ("#2980b9", "#8e44ad", "#d68910")))]
    fig = go.Figure()
    for name, q, color in series:
        fig.add_trace(go.Scatter(x=x, y=q[:, 0], mode="lines", line=dict(width=0),
                                 name=f"{name}: middle 80%",
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=q[:, 2], mode="lines", line=dict(width=0),
                                 name=f"{name}: middle 80%", fill="tonexty",
                                 fillcolor=_tk_rgba(color, 0.12),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=x, y=q[:, 1], mode="lines", name=name, line=dict(color=color, width=2.5),
            hovertemplate="%{x|%b %Y}<br>%{y:.0f}%<extra>" + name + "</extra>"))
    full_human = result["params"]["full_human"]
    fig.add_hline(y=full_human, line_dash="dash", line_color="#777",
                  annotation_text=f"RSI bar: research direction at or under {full_human:g}% "
                                  "(median; each scenario draws its own)",
                  annotation_position="top right")
    if ladder:
        dates = [r['date'] for r in ladder]
        gap = [dates[-1] + (today - dates[-1]) * k / 8 for k in range(9)]
        if trend == _TK_TREND_SAME:
            past = 100 * np.array([_tk_stage_shares(r) for r in ladder])
            ahead = 100 * np.array([_tk_stage_shares(_tk_ladder_start_row(d)) for d in gap])
        else:
            past, ahead = (100 * _tk_split_path(
                trend, [(d - today).total_seconds() / 86400 for d in ds], prior).T
                for ds in (dates, gap))
        # The run's 80% spread on each stage's starting hours (`simulate`'s `starts`).
        wide = np.exp(1.2816 * result["params"]["uncertainty"] / 100)
        for i, (name, q, color) in enumerate(series):
            faint = _tk_rgba(color, 0.45)
            # The trend's shape, joined to the last reading and to the run's start.
            ends = np.log([past[-1, i] / ahead[0, i], q[0, 1] / ahead[-1, i]])
            bridge = ahead[:, i] * np.exp(np.linspace(*ends, len(gap)))
            for xs, mid, alpha in ((dates, past[:, i], 0.06), (gap, bridge, 0.12)):
                fig.add_trace(go.Scatter(
                    x=list(xs) + list(xs)[::-1],
                    y=np.r_[mid / wide, np.minimum(mid * wide, 100)[::-1]].tolist(),
                    mode="lines", line=dict(width=0), fill="toself",
                    fillcolor=_tk_rgba(color, alpha), name=f"{name}: past middle 80%",
                    hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(
                x=dates, y=past[:, i].tolist(), mode="lines", name=f"{name}: past estimate",
                line=dict(color=faint, width=1.5), showlegend=False,
                hovertemplate="%{x|%b %Y}<br>%{y:.0f}% (estimated from the index)"
                              "<extra>" + name + "</extra>"))
            if dates[-1] < today:
                fig.add_trace(go.Scatter(
                    x=gap, y=bridge.tolist(), mode="lines",
                    name=f"{name}: no data yet", line=dict(color=faint, width=1.5, dash="dot"),
                    hovertemplate="%{x|%b %Y}<br>%{y:.0f}% (index's trend, no reading yet)"
                                  "<extra>" + name + "</extra>", showlegend=False))
        # Legend keys for the two faint styles, in grey since they span the stages.
        for label, dash in (("Past, estimated by stage", None), ("No data yet, on trend", "dot")):
            fig.add_trace(go.Scatter(x=[today], y=[None], mode="lines", name=label,
                                     showlegend=not _today_fwd_on(),
                                     line=dict(color="rgba(90,90,90,0.55)", width=1.5, dash=dash)))
        fig.add_trace(go.Scatter(
            x=dates,
            y=[100 * _tk_ladder_human_share(r, _TK_AL_HUMAN_HOURS) for r in ladder],
            mode="lines+markers", name="Measured: R&D automation index (all stages)",
            line=dict(color="#333", width=1.5), marker=dict(color="#333", size=6),
            hovertemplate="%{x|%b %Y}<br>%{y:.0f}% of R&D hours still human"
                          "<extra>Automation index, all stages</extra>"))
        fig.add_vline(x=today, line_color="#333", line_width=2)
        _tk_add_eras(fig, dates[0], dates[-1], today, x[-1])
        fig.update_xaxes(range=[dates[0] - timedelta(days=15), x[-1]])
    _tk_add_markers(fig, markers)
    fig.update_layout(
        height=440, margin=dict(l=55, r=20, t=50, b=40),
        yaxis=dict(range=[0, 101], ticksuffix="%",
                   title="Human hours still needed"),
        legend=dict(orientation="h", y=-0.12), hovermode="x unified")
    _add_today_diamond(fig, "Research direction", lambda v: f"{v:.0f}%",
                       label="research direction")
    return fig


def _tk_render_china(run, today, view_end, end_date, horizon):
    """Section 5: China's takeoff, the same model run as a follower of the US
    scenarios (`_cn_tk_run`)."""
    st.subheader("5. China's takeoff")
    cn = _cn_tk_run(today, run)
    if cn is None:
        st.info("Not enough ECI data to run China's takeoff.")
        return
    ch, inp, cfg = cn["cal"]["ch"], cn["inputs"], cn["inputs"]["settings"]
    lvl = np.quantile(cn["level"], [.1, .5, .9])
    _fn_caption(
        "China runs the same takeoff model, scenario by scenario beside the US's, starting "
        f"from its own frontier (ECI ~{lvl[1]:.0f}), with its own compute and its own research, "
        "and catching up by distilling US models and absorbing US software.",
        ("same takeoff model",
         "Every structural setting (returns to research, judgment, substitutability, the "
         "software ceiling) takes the same draw as the US scenario it sits beside, so the "
         "lags below compare like with like. China's human research hours are the US "
         "scenario's at the same ECI, run back at each stage's halving where China is "
         "behind it; its coding is automated at the ECI the US scenario automated it at."),
        (f"ECI ~{lvl[1]:.0f}",
         f"China's best trained model today, 80% range {lvl[0]:.1f}–{lvl[2]:.1f}: the "
         "scored frontier's blended anchor, carried to today with the "
         f"{_ship_lag('cn'):.0f} days its models are internal before release (China's "
         "internal lead)."),
        ("its own compute",
         f"Training runs grow on the {cfg['compute'].lower()} "
         f"(median ×{np.exp(np.median(inp['compute_rates'])):.2f}/yr), against "
         f"×{10 ** _CC_CN_HIST_COMPUTE:.2f} behind today's pace. Experiment compute "
         "is a share of China's installed AI compute (most of it serves users), and only "
         "its growth matters: today's level, like headcount, is already in the research "
         "pace China is calibrated to. The share is held, so it grows with the installed "
         "total, smuggled and rented-abroad chips included (usable for experiments, not "
         f"one big run): ×{np.exp(cn['cal']['exp_hist']):.2f} over "
         f"{_CN_TK_EXP_HIST_YEARS[0]}–{str(_CN_TK_EXP_HIST_YEARS[1])[2:]}, projected "
         f"×{np.exp(cn['cal']['exp_fwd']):.2f}/yr to {_CN_TK_EXP_FWD_YEARS[1]}, at the "
         "fitted share of that growth the US model gives its own experiments. Training "
         f"counts {cn['cal']['a_partial']:.1f} ECI per 10×, Pacing's default payoff."),
        ("its own research",
         f"China's measured slope, {ch['obs']:.1f} ECI/yr since "
         f"{_CC_CALIB_SINCE:%b %Y}, splits into compute {ch['compute']:.1f}, distillation "
         f"{ch['distillation']:.1f}, US software diffusing {ch['diffusion']:.1f} and its own "
         f"innovation {ch['innovation']:.1f} (the China tab's split). Only that last is "
         f"China's research, which AI then speeds up (median {np.median(inp['innovation']):.1f}"
         " ECI/yr today: a level above the measured frontier lifts the slope, and the lift "
         "is shared with distillation and the leak in proportion). It is a residual, so "
         "uncertain."),
        ("distilling US models",
         f"Closes {100 * np.median(inp['distill']):.0f}% of the gap to the US's released frontier a "
         f"year ({cfg['distill']:.0%} of today's measured {ch['distillation']:.1f} ECI/yr at "
         "today's gap), so it grows as a racing US pulls ahead and dries up as China closes "
         "in. It never carries China past the US's released frontier."),
        ("absorbing US software",
         f"{100 * np.median(inp['leak']):.0f}% of the US's algorithmic ECI gains reach China "
         f"{_CC_DIFF_ABSORB_YRS:g} year later ({cfg['leak']:.0%} of the measured share: "
         f"China's {ch['diffusion']:.1f} ECI/yr of diffusion over the US frontier's "
         f"{inp['us_algo']:.1f} ECI/yr of algorithmic progress on the same window, the share "
         "the Pacing tab's leak uses too), so a US speeding up leaks faster"
         + (f"; {100 * inp['theft']:.0f}% more is stolen as it happens" if inp["theft"]
            else "; software theft is off") + ". Weight theft is not modeled."))
    # The takeaway first, in words: how far behind, and what carries China.
    gaps = {}
    for key in ("automated coder", "RSI", "ultraintelligence"):
        g, r = _tk_gap(cn["us_when"][key], cn["when"][key], horizon)
        gaps[key] = takeoff.quantile(g[r], 0.5) if r.any() else np.inf
    k27 = min(int(np.searchsorted(cn["years"], (datetime(2028, 12, 31) - today).days
                                  / 365.25)), len(cn["years"]) - 1)
    copied = sum(np.median(cn["sources"][k][:, k27]) for k in
                 ("Distillation", "US software leaked", "US software stolen", "Weights stolen"))
    gained = float(np.median(cn["paths"][:, k27] - cn["level"]))
    _fn_line(
        f"**China trails the US by about {_tk_span(gaps['automated coder'], end_date)} "
        f"to automated coding and {_tk_span(gaps['ultraintelligence'], end_date)} to "
        f"ultraintelligence**, and copying carries it: about "
        f"{100 * min(copied / max(gained, 1e-9), 1):.0f}% of its gains to end-2028 come "
        "from US models and software.",
        ("trails the US", "Median of each scenario's own gap to its US twin; the cards "
                          "below give the ranges."),
        ("copying carries it", "Distillation plus US software leaked or stolen, over "
                               "China's total ECI gain in the median scenario (medians "
                               "need not add up). Without either, China's own takeoff "
                               "lags by years: set both to 0 below."))
    st.markdown("**Where each side starts today**")
    _rows, _how_notes = _cn_tk_start_rows(cn, run["eci"], today)
    st.table(_rows)
    _fn_caption("Each row's *How* in full: United States · China · Gap.", *_how_notes)

    _fn_caption(
        "Every date on this tab compares trained models, not releases.",
        ("trained models",
         "A lab's best model exists before it ships. The US's trained frontier includes "
         "Anthropic's and OpenAI's internal models, whose ECI is projected from each lab's own "
         "index (Takeoff's METR and lab-race sections); China's adds its internal lead before release (China's "
         "settings below) "
         "to its releases. Distillation "
         "learns from what the US has released, a lag behind its trained frontier."))
    cols = st.columns(3)
    labels = (("automated coder", "Automated coder"), ("RSI", "RSI"),
              ("ultraintelligence", "Ultraintelligence"))
    for col, (key, label) in zip(cols, labels):
        cn_t, us_t = cn["when"][key], cn["us_when"][key]
        col.metric(f"China: {label}", _tk_date(takeoff.quantile(cn_t, 0.5, horizon), today),
                   help=f"Median date China's best trained model reaches it; "
                        f"{100 * np.mean(cn_t <= horizon):.0f}% of scenarios by "
                        f"{end_date:%b %Y}. The US's: "
                        f"{_tk_date(takeoff.quantile(us_t, 0.5, horizon), today)}.")
        col.caption(f"80% CI: {_tk_date(takeoff.quantile(cn_t, 0.1, horizon), today)} – "
                    f"{_tk_date(takeoff.quantile(cn_t, 0.9, horizon), today)}")
        gap, reached = _tk_gap(us_t, cn_t, horizon)
        if reached.any():
            g = gap[reached]
            col.caption(f"Behind the US: {_tk_span(takeoff.quantile(g, 0.5), end_date)} "
                        f"(80%: {_tk_span_bound(takeoff.quantile(g, 0.1), end_date)} – "
                        f"{_tk_span_bound(takeoff.quantile(g, 0.9), end_date)})")
    st.plotly_chart(_tf(_cn_tk_fig(cn, today, view_end, run["eci"]["ultra_level"],
                                   run["eci"])),
                    width="stretch")
    st.markdown("**Pace over time**")
    _fn_caption("ECI each side gained in the year to each quarter end: measured to "
                "today, then projected.",
                ("ECI each side gained", "The frontier's level at the quarter end less "
                 "its level a year before, so a quiet stretch between releases reads "
                 "slow. The US's measured line is its trained frontier (Anthropic's "
                 "and OpenAI's internal models in), the one the projection starts from; its releases "
                 "are the lighter line. China's trained frontier is its releases less a "
                 "fixed lag, so they share a line."),
                ("projected", "Each scenario's projected level less its level a year "
                              "earlier (the measured frontier, before today): median "
                              "and middle 80%."))
    st.plotly_chart(_cn_tk_pace_fig(_cn_tk_pace(cn, run["eci"], today), today),
                    width="stretch")
    _fn_caption(
        "Where China's ECI gains come from: each source's median across scenarios, so "
        "the rows do not add up to the total.",
        ("median across scenarios",
         "Compute is training compute's share of China's deployed models; own research its "
         "algorithms; distillation and US software what the US hands it."))
    st.table(_cn_tk_source_rows(cn, today, view_end.year))


def _tk_cn_sidebar(number):
    """The sidebar's *China's takeoff* settings (section 5)."""
    with st.expander("China's takeoff (section 5)"):
        _export_law_input(st)
        _ss_number_input(
            st, "Chinese models' internal lead before release (days)", "cn_ship_lag",
            _SHIP_LAG_DEFAULTS["cn_ship_lag"], min_value=0, max_value=_SHIP_LAG_MAX, step=7,
            help="How long a Chinese lab has a model internally before it ships, which "
                 "puts China's trained frontier this far ahead of its releases. Default "
                 f"{_SHIP_LAG_DEFAULTS['cn_ship_lag']} days: China's labs mostly ship open "
                 "weights soon after a run ends. The "
                 "US's equivalent is the US lag above, plus the internal models "
                 "Anthropic and OpenAI have shown. The Pacing tab uses the same setting.")
        controls, abroad = (f"×{10 ** lo:.1f}–{10 ** hi:.1f}/yr"
                            for lo, hi in (f() for f in _CN_TK_COMPUTE_OPTIONS.values()))
        st.selectbox("China's training-compute growth", list(_CN_TK_COMPUTE_OPTIONS),
                     key="tk_cn_compute",
                     help="Largest-run growth past the catalogued plans, as an 80% range: "
                          f"the export-control band ({controls}) or the band with "
                          f"China's rented sites abroad ({abroad}). Experiments "
                          "use China's whole installed compute either way.")
        number("Distillation (% of the rate measured since 2024)", "cn_distill", *_CN_TK_RANGES["tk_cn_distill"], 5.0,
               "Scales the share of the gap to the US's released frontier China closes a "
               f"year. Default {_TK_DEFAULTS['tk_cn_distill']:.0f}: US labs' new defenses, which the "
               "measured rate mostly predates. Anthropic reports distillers get "
               "[90-99% less](https://www.anthropic.com/news/distillation-defenses) of Claude's "
               "reasoning, and 10× less data costs China about a quarter of the benefit (IFP). "
               "Our judgment: the results are self-reported and may not last. 100 is no "
               "defenses, 0 stops distillation.")
        number("US software leaking (% of the measured share)", "cn_leak", *_CN_TK_RANGES["tk_cn_leak"], 10.0,
               "Scales the share of US algorithmic progress that reaches China a year late "
               "through papers, people and vendors: China's measured diffusion over the "
               "US's algorithmic progress on the same window. Pacing uses the same share.")
        number("US software stolen (% of US algorithmic progress)", "cn_theft", *_CN_TK_RANGES["tk_cn_theft"], 5.0,
               "Copied as it happens, on top of the leak. Weight theft is not modeled.")
        number("Breakthroughs shared with the US (correlation)", "jump_corr", 0.0, 1.0, 0.1,
               "How alike China's breakthroughs are to its paired US scenario's. 1: the "
               "same ideas in the same order, each found when China's own research has "
               "done enough; 0: independent ideas. China's jump rate follows its own "
               "research, like the US's. Unmeasured.")
        number("Chinese breakthroughs reaching the US (%)", "cn_jump_leak",
               *_CN_TK_RANGES["tk_cn_jump_leak"], 10.0,
               "Share of each Chinese breakthrough's new part (1 minus the correlation "
               "above) the US gains, the delay below after China finds it. The US runs "
               "a second time with these arriving. 0 off.")
        number("Delay before a Chinese breakthrough reaches the US (months)", "cn_jump_lag",
               *_CN_TK_RANGES["tk_cn_jump_lag"], 1.0,
               "Publication and replication: DeepSeek-R1's recipe (Jan 2025) was in US "
               "reasoning models within about six months. A judgment.")
        number("Copied ideas use up China's own (share)", "copied_difficulty", 0.0, 1.0, 0.1,
               "Share of what China distills, leaks or steals from the US that counts "
               "toward its own diminishing returns and software ceiling: copied ideas "
               "come from the same pool its research would find. 1 counts them in full, "
               "so copying cannot carry China past the ceiling its own research would "
               "reach; 0 keeps copying a separate stock on top.")


def _tk_number(label, name, low, high, step, help=None, on_change=None):
    """A Takeoff number box on `tk_<name>`, its session value first reset to the
    default when malformed or out of range."""
    key = "tk_" + name
    value = st.session_state[key]
    # Discard malformed or stale URL values before Streamlit creates the
    # widget; combination constraints remain visible and fixable below.
    if not isinstance(value, (int, float)) or not np.isfinite(value) \
            or not low <= value <= high:
        st.session_state[key] = min(max(_TK_DEFAULTS[key], low), high)
    if isinstance(_TK_DEFAULTS[key], int):
        st.session_state[key] = int(st.session_state[key])
    return _ss_number_input(st, label, key, _TK_DEFAULTS[key],
                            min_value=low, max_value=high, step=step, help=help,
                            on_change=on_change)


def _tk_render_intro():
    """The tab's header, the RSI definition, the model's loop and its brakes;
    returns the slot the RSI odds line fills once the scenarios have run."""
    st.header("Takeoff")
    _data_through(("Epoch ECI", _newest(m['date'] for m in datasets.eci_all())),
                  ("METR AECI", _newest(r['date'] for r in load_metr_aeci())),
                  ("Anthropic AECI", _newest(r['date'] for r in load_anthropic_aeci())))
    st.markdown(
        "**\"Runaway recursive self-improvement (RSI)\"** is the idea that, at some "
        "point, an AI system can be as good as or better than top human experts at "
        "the task of researching and developing AI itself. When this skill is "
        "attained, humans will no longer be needed to build future AI systems, and "
        "AI can build AI+, AI+ can build AI++, all the way to very powerful AI "
        "systems that greatly exceed humans at everything - ultraintelligence.")
    rsi_odds = st.empty()  # _tk_rsi_odds_text, once the scenarios have run
    st.markdown(_TK_LOOP_HTML, unsafe_allow_html=True)
    _fn_line(
        "Brakes: **limited compute**, **ideas get harder to find**, and "
        "**people still check the work**.",
        ("limited compute",
         "AI labor and experiment compute combine so the scarcer one limits: "
         "more AI labor alone can at most double throughput. Better research "
         "judgment is not capped this way."),
        ("ideas get harder to find",
         "Pace is divided down as algorithms improve. The loop speeds up only if "
         "each model adds research capacity faster than difficulty rises."),
        ("people still check the work",
         "Direction, experiment design and verification each need a falling "
         "share of human hours as models improve."))
    return rsi_odds


def _tk_sidebar_moves_most(number):
    """The sidebar's *Moves the dates most*: the three controls that move the RSI
    and ultraintelligence medians most in a one-at-a-time sweep (docs/takeoff.md)."""
    with st.expander("Moves the dates most", expanded=True):
        _j_lo_name, _j_lo, _j_hi_name, _j_hi = _TK_ULTRA_JUMP
        _jump = _j_hi - _j_lo
        _trained = _tk_trained_now(float(st.session_state["tk_eci_today"]), _today())
        _ultra_min = _tk_ultra_min()
        number("Ultraintelligence threshold (ECI)", "ultra_eci", _ultra_min,
               _TK_ULTRA_RANGE[1], 5.0,
               f"The ECI level that counts as ultraintelligence. Default "
               f"{_TK_ULTRA_ECI:g} is about {(_TK_ULTRA_ECI - _trained) / _jump:.1f} "
               f"{_j_lo_name}-to-{_j_hi_name}-sized jumps ({_jump:.0f} points each) "
               f"past today's trained frontier, ~{_trained:.0f}; each extra jump is "
               f"about +{_jump:.0f}. The lowest setting, {_ultra_min:g}, is the first "
               "multiple of 5 past a year of today's ECI growth. A model at this "
               "level also counts as having automated coding, so moving it can move "
               "RSI too. The Pacing tab's ultraintelligence milestone uses the same "
               "level.")
        _base = _tk_pace_base_parts()
        number("Today's ECI growth (points a year)", "eci_today", 10.0, 60.0, 0.5,
               on_change=_tk_reread_evidence, help=
               "How fast the trained frontier's ECI climbs today. This sets today's "
               "research pace, so it moves every date: pace = (this, less the "
               f"{_base['compute']:.2f} points a year compute adds) ÷ the "
               f"{_base['algo']:.2f} algorithmic points a year of the US frontier's "
               "2024–25 average. The software doubling time under Advanced "
               "is sped up by that pace. Default: the running best of every US lab's "
               "models on Epoch's scale, Anthropic's and OpenAI's internal ones included, "
               "smoothed, at the latest model "
               f"(*Research pace so far*, section 1). The 2024–25 average, "
               f"{_base['ppy']:.2f}, is 1×. "
               "Changing it re-reads the evidence at that pace: the judgment and coding "
               "elasticities and the calibration's capability growth reset.")
        number("Returns to research (r)", "returns", 0.2, 5.0, 0.1,
               "How many doublings of algorithmic efficiency each doubling of "
               "cumulative research effort buys; below 1 ideas get harder faster "
               f"than effort grows. Default {num('d.returns')}. Experiment compute's "
               "growth is refitted to r so history keeps a steady pace with AI frozen: "
               "a higher r leaves it a smaller share of the frontier's growth. "
               "Forethought counts researcher effort alone: "
               "Eth & Davidson 1\u20134, or 0.5\u20132 with hardware fixed; Davidson & "
               "Houlden 1.2. Sets research difficulty as "
               f"{_TK_R_REF_PARALLEL:g} / r, independent of the parallelization "
               "setting.")


def _tk_sidebar_ultra(number):
    """The sidebar's *What decides ultraintelligence*."""
    with st.expander("What decides ultraintelligence"):
        rho = num("d.substitution").replace("-", "\u2212")
        number("Extra AI research output that transfers (%)", "transfer", 0, 100, 5,
               "Discounts coding and judgment gains beyond today. Zero removes "
               "AI feedback; baseline research and compute can still improve models. "
               f"Nothing measures it. The default makes AI about {num('ai_accel_share')}% of the speed-up "
               "in ECI since 2024\u201325 across all labs, near METR's rough guess of 80% "
               "for Anthropic in Oct 2026. It barely moves the dates: today's pace is measured, and "
               "the judgment evidence is re-read at this share.")
        number("Parallelization exponent", "parallelization", 0.1, 1.0, 0.1,
               "0.5 gives square-root returns to more coding labor or experiment compute.")
        number("How fast AI research judgment improves", "taste_slope", 0.0, 2.0, 0.1,
               "Research quality scales as capability raised to this power. The "
               "default is the geometric mean of three readings: the next-step "
               "study above (win odds against researchers) and TasteVal's compute "
               "multiplier before and after its Dec 2025 break, per ECI point.")
        number("Change in judgment rate per 10\u00d7 capability (%)", "judgment_drift",
               -90.0, 300.0, 5.0,
               "Today's judgment rate is measured on today's models. Above 0, judgment "
               "gains compound as AI passes human level (b falls over time); below 0 "
               "they fade as easy wins run out (b rises). 0 holds today's rate.")
        number("Cap on AI research judgment (\u00d7 today's; 0 = none)", "judgment_cap",
               0.0, 1000.0, 1.0,
               "Stops AI research judgment improving past this multiple of today's. "
               "AI Futures caps AI research taste at about 4\u00d7 the best human "
               "researcher; today's AI judgment sits below the best human's, so their "
               "cap is a larger number on this scale, by an amount nothing measures. "
               "0 leaves it uncapped.")
        number("Labor\u2013compute substitutability (\u03c1)", "substitution", -3.0, 0.5, 0.1,
               "How research labor and experiment compute combine (CES exponent). "
               "\u22121 is a harmonic mean, where unlimited labor at most doubles "
               f"output; at the default {rho} (elasticity {num('elasticity')}: Erdil "
               "et al.'s chess estimate, Davidson's illustration) it at most multiplies "
               f"it about {num('ces_cap')}\u00d7; at \u22120.5, 4\u00d7; 0 or above removes the cap, "
               "which is what a FOOM needs. Contested: Whitfill & Wu's frontier-"
               "experiments fit sits near complements, their baseline near 2.6; each "
               "scenario draws its own over that whole range.")
        number("Algorithmic gains that pay off only at scale (%)", "scale_dependent",
               0.0, 100.0, 5.0,
               "Median share of each algorithmic gain worth anything only once models "
               "train at larger compute (Gundlach et al. 2025: most historical gains, "
               "like Transformers and Chinchilla scaling, grew with compute; Patel & "
               "Han: public recipes held at a small scale gain ~40% as fast as the "
               "frontier). That "
               "share of a gain counts in full once models train at the compute set "
               f"under Advanced (default {num('scale_lag_x')}\u00d7) past the frontier when it was found; "
               "gains at the pace AI-frozen research would make never wait. The labor"
               "\u2013compute setting above is about discovering gains; this is about "
               "when a discovered gain pays off.")
        number("Algorithmic progress arriving as breakthroughs (%)", "jump_share",
               0.0, 95.0, 5.0,
               "This share of expected algorithmic progress comes as rare jumps of "
               f"{num('jump_min_x')}\u00d7 or more at random times, on top of today's "
               "measured pace: the last half year that sets it holds no jump (a 10\u00d7 "
               f"jump is about {num('eci_per_10x_algo')} ECI points; the largest "
               f"four-month gain since 2024 is {num('largest_4mo_gain')}), so at "
               f"{num('d.jump_share')}% expected progress is {num('jump_on_top')}\u00d7 "
               f"today's, and 2027 has a {num('jump2027')}% chance of a jump. Jumps come faster as "
               "research speeds up. 50% would match the historical count, about one "
               f"10\u00d7+ jump every {num('jump_years_at_half')} years at 2012\u20132024's pace (Transformer, "
               "instruction tuning, reasoning RL), but doubles expected progress "
               "over today's, and ECI shows no step that size since 2024. Gundlach et al. 2025 put two shifts, Transformers and "
               "Chinchilla scaling, at 88% of measured gains; Ho et al. 2024 put the "
               "Transformer near 20%. Sizes, resets and the judgment effect are under "
               "Advanced, *Breakthroughs*. 0 keeps progress smooth.")
        number("More AI researchers as algorithms improve (power)", "ai_copies",
               0.0, 2.0, 0.1,
               "Better algorithms let the same compute run more copies of the AI "
               "researcher: AI's share of research labor scales with the deployed "
               "model's algorithmic efficiency to this power, before the square-root "
               "returns and the compute bottleneck. 1 is one more copy per doubling of "
               "efficiency, the loop behind software-intelligence-explosion arguments. "
               "The default, 0, leaves that gain to *AI work rises with capability* "
               "(Advanced), whose estimate already includes it; above 0 adds to it.")
        number("Spread on the gains that skip the wait (%)", "fast_share_spread",
               0, 400, 10,
               "1\u03c3 of that share in log-odds, \u00d7100, around the setting below. "
               f"{num('d.fast_share_spread')} gives an 80% range of about "
               f"{num('fast_lo')}\u2013{num('fast_hi')}% around {num('d.fast_share')}%: "
               "no source measures the share.")
        number("Gains that skip the training-run wait (%)", "fast_share", 0.0, 100.0, 5.0,
               "Share of efficiency gains deployable at once through tooling, kernels "
               "and small updates; the rest wait for a successor's training run and "
               "validation. The same gain never counts in both. With \u03c1 above, this decides most of the gap "
               "to Forethought, whose model has no wait and gives 57% of scenarios "
               "3 years of progress in RSI's first year and 18% 10 years. The "
               "*Progress in RSI's first year* card's help gives this model's shares "
               "at the current settings.")
        number("Share of fast gains that wait for scale", "fast_at_scale", 0.0, 1.0, 0.25,
               "RL post-training needs compute, so at 1 the scale-dependent share of "
               "fast gains pays off only at the compute it ships on, as trained gains "
               "do: a compute-poor lab gains less from shipping often. 0 counts them "
               "all at once, as scale-invariant tooling (the model before this setting).")
        number("Compute growth after RSI (\u00d7 its rate)", "rsi_compute_boost",
               0.5, 5.0, 0.25,
               "Multiplies each scenario's log compute growth after its own RSI "
               "date: AI speeding chip design, fabs and spending. It waits the delay "
               f"under Advanced (default {num('d.rsi_compute_delay')} months: a chip "
               "generation, a fab's build), then ramps in over "
               f"{num('d.rsi_compute_ramp')} months. {num('d.rsi_compute_boost')} turns "
               f"about {num('hist_compute_x')}\u00d7 a year into about "
               f"{num('boost_compute_x')}\u00d7, and the {num('slow_compute_x')}\u00d7 "
               f"after {_TK_COMPUTE_SLOW_YEAR} into about "
               f"{num('boost_slow_compute_x')}\u00d7. 1 is no feedback. No "
               "published estimate gives the size; Forethought's chip-technology and "
               "chip-production loops say the direction and the lag. The frozen-AI "
               "comparison never gets it.")


def _tk_sidebar_rsi(number):
    """The sidebar's *What decides RSI*."""
    with st.expander("What decides RSI"):
        number("Human work at RSI (%)", "full_human", 1.0, 25.0, 1.0,
               "RSI is when research direction (choosing what to try next) falls "
               "to this share of its baseline human hours, after coding is "
               "automated. This is the median: each scenario draws its own bar, "
               "90% of them within "
               f"{float(st.session_state.get('tk_full_human', 5.0)) / _TK_BAR_SPREAD:g}-"
               f"{float(st.session_state.get('tk_full_human', 5.0)) * _TK_BAR_SPREAD:g}% "
               "(kept inside 1-25%). Human hours only approach the persistent floor under "
               "Advanced (now "
               f"{float(st.session_state.get('tk_human_floor', 0.0)):g}%), so a scenario's bar "
               "below it is never reached and RSI reads *Beyond horizon*.")
        st.checkbox("Autopilot from RSI", key="tk_rsi_autopilot",
                    help="On: once research direction crosses the bar, no research "
                         "stage needs people at all; the hours left in experiment "
                         "design and verification are dropped. Off: each stage keeps "
                         "shedding human hours at its own pace.")
        st.selectbox("Automation trend by type of work", list(_TK_STAGE_TRENDS),
                     key="tk_stage_trend",
                     help="Which trend moves each kind of research work up the automation "
                          "levels. The speed comes from Anthropic's R&D automation index or "
                          "from its Dec 2026 split by task type (charted in section 2), "
                          "where every type climbs more slowly and deciding what to work on "
                          "trails. *Weighing both speeds*, the default: each scenario takes "
                          "one or the other, by how well each forecast the last quarter "
                          "of the split and of whole workstreams. *Same trend*: all work follows the index. *Scaled to the "
                          "index*: the split sets who leads and who trails, the total stays "
                          "the index's. *Each at its own rate*: only the split's rates. RSI's "
                          f"median is {num('rsi')} by default, {num('ab.one_trend.rsi')} on "
                          f"one trend, {num('ab.split_scaled.rsi')} scaled and "
                          f"{num('ab.split_own.rsi')} at own rates. The split rests on three "
                          "readings. Reviewing AI's work and verification have no type there "
                          "and stay on the index. A human share set by hand under Advanced is "
                          "kept.")
        if st.session_state.get("tk_stage_trend") == _TK_TREND_MIX:
            number("Prior: types move at the index's speed (%)", "index_speed_prior",
                   0.0, 100.0, 5.0,
                   "The odds, before looking at how the types and whole workstreams moved "
                   "from July to October, that all work speeds up as fast as the automation index. The "
                   "rest goes to each type's own rate. The readings then move it, now to "
                   f"{100 * _tk_index_speed_odds(_tk_speed_prior()):.0f}%. Raise it if you "
                   "trust the index's pace over the split's.")
        number("Delegation follows judgment (power)", "direction_adoption", 0.0, 2.0, 0.1,
               "Labs hand research direction over faster as AI picks experiments "
               "better: direction moves along its human-hours curve J^k times as "
               "fast, J being AI research judgment over today's AI's (1 today, so "
               "today's share is unchanged). At 0.5, AI judgment 4× today's "
               "halves direction's halving time. Unmeasured; 0 keeps the curve's "
               "own pace. It moves RSI more than ultraintelligence, since handing "
               "direction over buys research only as AI judgment grows.")
        st.caption("RSI otherwise follows the coding-automation date, and research "
                   "direction's starting share and halving time under Advanced.")


def _tk_adv_compute_workforce(number):
    """*Advanced*: compute growth, the coding pairing, the software ceiling, staff
    and the workforce readout, the post-RSI compute boost's timing."""
    st.checkbox("Use the Data Centers tab's compute projection", key="tk_dc_compute",
                help="Each scenario's compute grows at the average rate of one "
                     "sampled US largest-training-run trajectory from the Data "
                     "Centers tab (planned sites under slip, then the fitted "
                     f"trend) over the next {_TK_DC_AVG_YEARS} years, whatever the "
                     "chart horizon. Off: the flat rate below.")
    number("Compute growth per year (×)", "compute_growth", 1.0, 5.0, 0.1,
           "Used when the data-center projection is off, as the projection "
           "only: the growth behind today's ECI trend stays the Data Centers fit.")
    number("Coding date tracks research direction (correlation)", "coding_pairing",
           0.0, 1.0, 0.1,
           "How closely each scenario's coding-automation date, from the RSI "
           "evidence section, follows when its research direction could be handed over: a "
           "late date goes with a scenario slow to hand it over. 0 pairs them at "
           "random; 1 matches them exactly. Either way direction waits for coding. "
           f"The automated coder projection's dates are unchanged. {num('d.coding_pairing')} is a judgment: "
           "both read the same progress, but the projection's fits carry "
           "benchmark-specific noise too.")
    number("Software ceiling, low end (orders of magnitude)", "ceiling_low_oom",
           1.0, 60.0, 1.0,
           "Each scenario's limit on algorithmic efficiency, drawn uniformly "
           "between these ends, in orders of magnitude above today's. Returns "
           "to research fall linearly to zero as a scenario nears it, so no "
           "takeoff runs away without bound. Forethought's range is 6\u201316 "
           "orders above full automation.")
    number("Software ceiling, high end (orders of magnitude; 0 = none)",
           "ceiling_high_oom", 0.0, 60.0, 1.0,
           "Upper end of the ceiling's range. 0 removes the ceiling: constant "
           "returns to research forever.")
    number("Compute a scale-dependent gain waits for (orders of magnitude)",
           "scale_lag_oom", 0.1, 5.0, 0.1,
           "How much more compute than the frontier had when a gain was found "
           "models must train at before its scale-dependent share counts. "
           f"{num('d.scale_lag_oom')} is {num('scale_lag_x')}\u00d7, about "
           f"{num('scale_lag_months')} months at today's compute growth. Until compute has "
           "grown this much past today, that share is held to history's ratio of "
           "software to compute whatever the setting, so it moves later years "
           "only. Nothing measures it.")
    number("Human research staff growth until RSI (%/yr)", "hiring_growth",
           -50.0, 200.0, 5.0,
           "More staff finish the share of research work people still do sooner. "
           f"Default {num('d.hiring_growth')}%: Anthropic's headcount grew ~170% in the year to Sep 2026 "
           "(S-1), all functions. Experiment compute's growth is refitted so history still has a "
           "steady pace with AI frozen, so faster hiring means slower experiment "
           "compute, not a faster past.")
    number("Human research staff change after RSI (%/yr)", "staff_after_rsi",
           -90.0, 50.0, 5.0,
           "Negative: staff shrink once autopilot makes them unneeded. On "
           "autopilot people do no work after RSI, so this only shows on the "
           "workforce chart.")
    st.markdown("**Workforce chart (a readout; moves no date)**")
    number("Human AI researchers today", "wf_humans", 100, 1_000_000, 500,
           "Anthropic's research staff: the S-1/A's \"majority\" of ~5,300 "
           "employees in research, engineering and product (Sep 2026).")
    number("AI research-agent copies today", "wf_copies", 100, 100_000_000, 5000,
           f"Copies running today. Default {num('d.wf_copies')}: a reported figure for Anthropic we "
           "could not confirm. Their total worth is set by the automation index's "
           "share of today's work, so this only splits it into heads.")
    number("Delay before AI speeds compute growth (months after RSI)",
           "rsi_compute_delay", 0.0, 60.0, 3.0,
           "How long after a scenario's RSI the compute-growth multiplier "
           "starts: a chip generation is 1\u20132 years, a new fab 2\u20134.")
    number("Ramp to the full multiplier (months)", "rsi_compute_ramp",
           0.0, 60.0, 3.0,
           "After the delay, the multiplier rises linearly to full strength over "
           "this long. 0 switches it on at once.")
    number(f"Compute growth kept after {_TK_COMPUTE_SLOW_YEAR} (%)",
           "compute_slowdown", 0.0, 100.0, 5.0,
           "Share of each scenario's log compute growth that continues from the "
           f"end of {_TK_COMPUTE_SLOW_YEAR}: {num('d.compute_slowdown')} turns about "
           f"{num('hist_compute_x')}\u00d7 a year into about {num('slow_compute_x')}\u00d7. "
           "On the projected trend the largest site's cost outruns what the labs' "
           "revenue (Revenue tab) and hyperscaler capex can fund; no published "
           "estimate gives the rate after. 100 keeps today's growth.")


def _tk_adv_calibration(number):
    """*Advanced*: *Feedback starting today* and *Evidence calibration*."""
    st.markdown("**Feedback starting today**")
    number("Undeployed research today (months of baseline progress)",
           "pipeline_months", 0.0, 12.0, 0.5,
           "Assumed backlog of useful discoveries awaiting fast validation or "
           "successor incorporation. The same-compute reference starts with "
           "the identical backlog. Zero starts with an empty pipeline.")
    number("Coding human hours already automated today (%)", "coding_today", 0.0, 94.0, 1.0,
           "Assumed share, not code authorship. Each scenario's coding-automation "
           "date anchors 95% automation. Between today and that date, remaining "
           "coding hours decline smoothly. For a coding-automation date already "
           "past, the coding milestone is already satisfied.")
    number("Fast validation cycle (months)", "fast_months", 0.25, 12.0, 0.25,
           "Each cycle validates discoveries available at its start. Like successor "
           "training, unfinished work cannot improve the available research system.")
    st.markdown("**Evidence calibration**")

    number("Weight on inherited RSI activity trend (%)", "rsi_trend_weight", 0.0, 100.0, 5.0,
           "Blend the RSI experiment projection with modeled research effort. "
           "These are alternative estimates, not multiplicative gains. Zero keeps "
           "the mechanistic model alone. Zero AI transfer also disables this channel.")
    number("RSI trend weight half-life (months)", "rsi_trend_months", 1.0, 60.0, 1.0,
           "The weight halves over this time as the takeoff model replaces the "
           "near-term extrapolation. The inherited activity chart itself is unchanged.")
    number("Non-compute experiment growth translating to useful effort (%)",
           "rsi_useful_growth", 0.0, 100.0, 5.0,
           "Assumed share of compute-adjusted log activity growth that transfers "
           "to useful research. It does not turn experiment counts into measured "
           "validated discoveries. Existing activity is normalized at today.")
    number("Weight on empirical feedback estimate (%)", "cal_weight", 0.0, 100.0, 5.0,
           "Blends the experiment-based estimate with the research-quality elasticity "
           "prior. Off by default: it counts experiments and assumes each is as useful as "
           "before, so it cannot see AI choosing better ones. Aggregate observations "
           "are confounded, not a causal estimate.")
    number("Compute growth over evidence window (×)", "cal_compute", 1.0, 20.0, 0.1,
           "Assumption: OpenAI reports compute growth but does not quantify it here.")
    number("Effective compute growth over evidence window (×)", "cal_capability", 1.01, 20.0, 0.1,
           f"Training compute × algorithmic efficiency over {_rsi_experiment_window()}, "
           "the yardstick "
           "every evidence reading is measured against. Default: the Data Centers "
           "compute trend times algorithms at today's pace.")
    number("Useful yield per experiment: end / start (×)", "cal_yield", 0.1, 5.0, 0.1,
           "Unmeasured assumption; 1 means unchanged useful yield per experiment.")
    number("Measured validated progress: end / start (×; 0 = unavailable)",
           "cal_validated", 0.0, 20.0, 0.1,
           "Supply a matched-period ratio of independently validated fixed-quality "
           "algorithmic gains per month. A positive value replaces the experiment proxy. "
           "METR's Oct 2026 fit of Anthropic's benchmark trend is one line since Oct "
           "2025, i.e. about 1× over this window, though METR thinks the pace is rising. "
           "At about 1× the fitted judgment elasticity is zero, as it is from the "
           "experiment ratio at the defaults, so the default keeps the experiment ratio.")
    st.caption("Matched-stage calibration: enter mean human hours, including "
               "interventions and rescue work, on comparable projects. Zeros mean "
               "no measurement supplied; no human-hours data are fabricated.")
    number("Matched projects: baseline human hours", "measure_baseline", 0.0, 10000.0, 0.5)
    number("Matched projects: earlier human hours", "measure_before", 0.0, 10000.0, 0.5)
    number("Matched projects: human hours today", "measure_now", 0.0, 10000.0, 0.5)
    for stage, key in zip(takeoff.WORKFLOW_STAGES, takeoff.WORKFLOW_KEYS):
        st.button(f"Fit {stage.lower()} from these hours", key="tk_fit_" + key,
                  on_click=_tk_fit_workflow, args=(key,))
    if st.session_state.get("_tk_fit_message"):
        st.caption(st.session_state["_tk_fit_message"])


def _tk_adv_human_feedback(number, coding_fit):
    """*Advanced*: *Human work*, *Validated research progress* and *Research feedback*."""
    st.markdown("**Human work**")

    for stage, key in zip(takeoff.WORKFLOW_STAGES, takeoff.WORKFLOW_KEYS):
        number(f"{stage}: human work today (%)", "human_" + key, 0.0, 100.0, 5.0,
               "Default set from the R&D automation index's trend today and its split "
               "by type of work, read through an assumed human-time share per level for "
               "this stage (the table in section 2). Left at its default, it moves with "
               "*Automation trend by type of work*.")
        number(f"{stage}: human-work halving time (months)", "half_" + key, 1.0, 60.0, 1.0,
               "Sets this stage's pace along its own curve of human hours (the "
               "automation index's projection read through this stage's hours per "
               "level: an AL4 plateau, then a drop as AL5 arrives). All default to "
               "the index's past-year pace; a stage halving faster than the "
               "stages' weighted average moves along it faster, and only these "
               "ratios matter. "
               "Measured in months of capability progress at today's pace, so "
               "future acceleration shortens calendar time.")
    number("Persistent human-work floor (%)", "human_floor", 0.0, 25.0, 1.0,
           "The share of baseline human hours each stage never drops below. "
           "A scenario whose RSI bar sits under it never reaches RSI; each "
           "scenario draws its bar around *Human work at RSI* (now "
           f"{float(st.session_state.get('tk_full_human', 5.0)):g}%, the median), so "
           "a floor above that rules RSI out in most of them.")
    st.markdown("**Validated research progress**")
    number("Baseline software doubling time (months)", "software_months", 1.0, 60.0, 1.0,
           "Validated algorithmic progress at the 2024–25 average pace, "
           "measured as training compute saved at fixed quality. Today's ECI "
           "growth above speeds it to today's "
           "pace; that already includes today's AI assistance, which is not "
           "multiplied in again. Default: Epoch's estimate (Ho et al. 2024), "
           f"{num('d.software_months')} months, 95% CI 4.5–14.3, from pretraining alone over 2012–2023; "
           "post-training gains are not in it. Changing it re-reads the evidence "
           "against the yardstick it sets.", on_change=_tk_reread_evidence)
    st.markdown("**Research feedback**")
    number("Coding elasticity to capability", "coding_slope", 0.1,
           max(2.0, np.ceil(coding_fit * 10) / 10), 0.1,
           "Default fitted from the staff survey above: the yearly growth in "
           "self-reported output, read as AI coding labor through the model's "
           f"labor equation at *Human uplift from AI coding* below ({coding_fit:.2f} "
           "now), which it follows unless set by hand. The lower the uplift, the "
           "less of the coding gain reaches people's hours, so the higher the "
           "elasticity that reproduces the survey; the box's top rises past 2 "
           "to hold the fit.")
    number("AI research judgment today (× people's)", "judgment_today", 0.25, 4.0, 0.05,
           "AI's judgment against people's on the research direction it does "
           "today. Quality is normalized to 1 today, so it moves only what "
           "handing direction over buys: above 1 each share handed over speeds "
            f"research, below 1 slows it. Default {num('d.judgment_today')} counts them alike; benchmark "
            "claims that AI already out-judges experts (TasteVal's 4.9× "
           "compute multiplier) are deliberately not taken as a level.")



    number("AI speed on automated work (\u00d7)", "ai_speed", 1.0, 1000.0, 5.0,
           "How much faster AI does the research work it has taken over. As "
           "the human share h falls, research labor speeds up by "
           "(h\u2080 + (1\u2212h\u2080)/s) / (h + (1\u2212h)/s): Amdahl's law, "
           "so the last stretch to RSI matters most.")
    number("Every research hour speeds up with capability (power)", "general_speedup",
           0.0, 3.0, 0.05,
           "Better models also speed up the work people still do, on top of taking "
           "more of it over: every research hour, people's included, speeds up as "
           "capability (effective compute over today's) to this power. Each "
           "scenario draws its own, lognormal. 0: work speeds up only as it is "
           "handed to AI and through coding help.")
    number("AI work rises with capability (power)", "speed_slope", 0.0, 3.0, 0.05,
           "The work AI does per unit of inference compute grows as capability "
           "(effective training compute over today's) to this power, from the speed "
           "above: fewer tokens per task, or cheaper ones. Default "
           f"{num('d.speed_slope')}, Trammell & Carey's estimate (Epoch, Dec 2026) from "
           "how far open models are trained past the loss-minimizing size; their "
           "methods give roughly 0.25\u20131, on pretraining alone. Each scenario draws "
           f"its own, lognormal, 1σ ×{num('speed_slope_factor')}. "
           "0 holds the speed fixed.")
    number("AI researchers from inference compute (power)", "copies_compute",
           0.0, 2.0, 0.1,
           "AI researcher copies also grow with the compute running them (total "
           "compute times the agents' share labs re-split toward) to this power, "
           "on top of the algorithms power above for each hour getting cheaper. "
           "1: copies proportional to inference compute. 0 off.")
    number("Experiments cheaper with algorithms (share)", "exp_software",
           0.0, 0.95, 0.05,
           "This share of the deployed model's algorithmic efficiency gain also "
           "multiplies experiment compute: better algorithms make each experiment "
           "cheaper. Each scenario draws its own share, logit-normal, 1σ "
           f"{num('d.exp_software_spread')} in log-odds. 0 off.")
    uplift_lo, uplift_hi = _tk_uplift_band(float(st.session_state["tk_human_uplift"]))
    number("Human uplift from AI coding", "human_uplift", 0.0, 1.0, 0.05,
           "Share of AI's coding gain that also speeds up the work people still "
           "do; the rest speeds only AI's share. 1: every hour speeds up alike. "
           "0: only AI's share does, so the hours people still do hold research "
           "back (Amdahl's law). Each scenario draws its own value around this "
           f"one: 90% between {uplift_lo:.2f} and {uplift_hi:.2f} at this "
           "setting. Human review held for safety is a separate scenario: "
           "Pacing's *Ban runaway RSI* phases.")
    number("Non-AI input growth (% of steady state)", "baseline_inputs", 0.0, 200.0, 10.0,
           "Growth in researchers and spending. 100% is the growth that would "
           "hold today's research pace with AI frozen, as the past trend has; "
           "0 leaves compute as the only growing input.")
    frozen = ("With AI frozen at today's level, research slows toward this share of "
              "today's pace; each scenario draws its share uniformly between the low "
              f"and high settings. Default {num('d.frozen_pace_low')} to "
              f"{num('d.frozen_pace_high')}: the low end is the 2024-25 pace over today's "
              "on Anthropic's AECI (15.0 points a year over 32.6), as Anthropic's AI R&D "
              "Risk Update (Dec 2026) expects progress without AI to slow back toward "
              "historical rates. 1 and 1: today's pace holds, the model before Dec 2026.")
    st.checkbox("Frozen-AI pace from the 2024-25 trend", key="tk_frozen_from_history",
                help="With AI frozen at today's level, research settles where 2024-25's "
                     "inputs held it: the 2024-25 software pace over today's, plus its "
                     "acceleration then over how fast ideas get harder today, read from "
                     "the trained US frontier's pace (Jul 2024 to Jul 2025). Each scenario "
                     "gets its own share from its returns to research: lower where r is "
                     "high, since difficulty then grows more slowly against inputs that "
                     "were already losing ground. Off: the drawn range below.")
    if not st.session_state.get("tk_frozen_from_history"):
        number("Frozen-AI pace, low (× today's)", "frozen_pace_low", 0.05, 2.0, 0.05, frozen)
        number("Frozen-AI pace, high (× today's)", "frozen_pace_high", 0.05, 2.0, 0.05, frozen)
    gb_help = ("A lab that discovers less under a policy (a deployment lag, a freeze, a "
               "ban) finds its next ideas easier, since difficulty grows with what it has "
               "found. Kept 1 keeps all of that give-back; below 1, from the policy's start "
               "and while the lab is behind, its difficulty is that share of its own and "
               "the rest the no-policy run's, as if ideas found elsewhere still raise the "
               "bar; a lab ahead reads its own. Each scenario draws one of three levels at "
               "the weights below. The no-policy path, and so the headline dates, do not "
               "move; every policy's delay grows as the levels fall. Jones et al. and AIFP "
               "give back less than the help a lagging lab loses; this model, at 1, gives "
               "back about twice it (analysis/jones-2026).")
    number("Give-back kept by a lab that falls behind, most scenarios", "giveback_kept",
           0.0, 1.0, 0.1, gb_help + " This level takes the scenarios the two weights leave.")
    number("Give-back kept, second level", "giveback_kept_b", 0.0, 1.0, 0.1, gb_help)
    number("Share of scenarios at the second level", "giveback_weight_b", 0.0, 1.0, 0.05,
           gb_help + " The two shares add to at most 1.")
    number("Give-back kept, third level", "giveback_kept_c", 0.0, 1.0, 0.1, gb_help)
    number("Share of scenarios at the third level", "giveback_weight_c", 0.0, 1.0, 0.05,
           gb_help + " The two shares add to at most 1.")


def _tk_adv_breakthroughs_cycles(number):
    """*Advanced*: *Breakthroughs* and *Compute and successor cycles*."""
    st.markdown("**Breakthroughs**")
    number("Breakthrough size tail (Pareto exponent)", "jump_tail", 0.5, 5.0, 0.1,
           f"Jump sizes above {num('jump_min_x')}\u00d7 fall off as a power law with this exponent: "
           f"at {num('d.jump_tail')}, 1 in {num('jump_100x_one_in')} jumps is 100\u00d7 or more. Lower is a heavier tail. "
           f"No study fits a size distribution; {num('d.jump_tail')} fits about three 10\u00d7+ "
           "innovations and one near 100\u00d7 (the Transformer at 2023 compute) "
           "since 2012.")
    number("Smallest breakthrough (OOM)", "jump_min_oom", 0.3, 2.0, 0.1,
           "Where jumps start, in orders of magnitude of algorithmic efficiency: "
           "1 is 10\u00d7, the size of the Transformer, RLHF and reasoning RL. "
           "Lower makes jumps smaller and more frequent for the same share of "
           "progress; must sit at least 0.5 under the largest.")
    number("Largest breakthrough (OOM)", "jump_cap_oom", 1.5, 6.0, 0.5,
           "Cap on one jump's size, in orders of magnitude: 3 is 1,000\u00d7. "
           "Gundlach et al. put the Transformer at ~350\u00d7 extrapolated to "
           "2023 compute.")
    number("Breakthroughs rise with AI research judgment (power)", "jump_taste",
           0.0, 3.0, 0.1,
           "The jump rate is multiplied by AI research judgment over today's to "
           "this power, on top of research speed: better judgment finds big ideas "
           "more than small ones. This adds expected progress. AI helped prove the "
           "Riemann hypothesis (Nov 2026), while the AI-found ML gains measured so "
           "far are small (AlphaEvolve's kernel ~1%). Unmeasured; 0 off.")
    number("Breakthroughs that reset diminishing returns (%)", "reset_chance",
           0.0, 100.0, 5.0,
           "Chance a jump is a new paradigm: some orders of magnitude (the "
           "range below) of past progress stop counting toward ideas getting "
           "harder, and the software ceiling rises as much. Of the three 10\u00d7+ "
           "innovations since 2012, the Transformer and reasoning RL each opened "
           "a new scaling curve and RLHF did not: 2 of 3, on a sample of three. "
           f"Laplace's rule on that count gives the {num('d.reset_chance')}% default; three cases make it a judgment. Forethought: leaving paradigm shifts out "
           "understates the tails both ways. Unmeasured.")
    number("Smallest reset (OOM)", "reset_min_oom", 0.0, 6.0, 0.5,
           "A reset forgives a size drawn uniformly between this and the largest "
           "below.")
    number("Largest reset (OOM)", "reset_max_oom", 0.0, 6.0, 0.5,
           "At most this much past progress forgiven, and ceiling raised, by one "
           "reset; must be at least the smallest.")
    number("Most resets can raise the ceiling (OOM)", "reset_cap_oom", 0.0, 20.0, 0.5,
           "Total, per scenario, that resets can raise the software ceiling and "
           "forgive of past progress. Without it a runaway taking many jumps "
           f"raises its ceiling without limit. The default {num('d.reset_cap_oom')} "
           "is about one more Transformer-and-scaling era on top of the drawn "
           "ceiling. Unmeasured.")

    st.markdown("**Compute and successor cycles**")


    number("Training duration (months)", "training_months", 0.5, 12.0, 0.5,
           help="How long each successor trains. Shorter runs train on less compute, "
                "so a shorter run is a smaller model, not a faster route to the same "
                "one: dates can come later, not sooner.")
    number("Validation and deployment delay (months)", "validation_months", 0.0, 12.0, 0.5)
    number("Share of validation before internal use", "internal_validation",
           0.0, 1.0, 0.25,
           "How much of validation a finished run waits out before labs use it "
           "internally for research and start the next run. 0: in use when "
           "training ends, validation gating only public release (the ship lag "
           "behind the trained frontier). 1: the whole delay, the model before "
           "this setting.")
    st.checkbox("Labs re-split compute as AI changes", key="tk_reallocate_compute",
                help="On: the compute not used for training is re-split between "
                     "running AI researchers and running experiments as AI changes "
                     "what each is worth (the labor-compute mean's first-order "
                     "condition, anchored at each scenario's split today). When AI "
                     "labor is "
                     "abundant and the two are complements, compute moves to "
                     "experiments. Off: the split stays fixed.")
    st.checkbox("Cycles speed up with AI", key="tk_serial_speedup",
                help="On: a model's validation shrinks as AI takes over verification "
                     "(to about a day on autopilot), and each new training run is "
                     "shorter when capability is growing faster than today, by "
                     "today's growth rate over the current one, so a run never "
                     "outlasts the time better methods take to beat it. Off: every "
                     "cycle keeps the settings above. Today's first run is the same "
                     "either way.")
    number("Compute for training (%)", "training_share", 5, 90, 5)
    number("Compute for experiments (%)", "experiment_share", 5.0, 90.0, 0.5,
           "The median scenario's share today; each scenario moves compute "
           "between experiments and agents by the spread below. The default leaves "
           f"agents {num('agent_share')}%, the geometric mean of OpenAI's measured 2% of research "
           "compute (Nov 2026) and the 20% assumed before it.")
    agents = 100 - st.session_state["tk_training_share"] \
        - st.session_state["tk_experiment_share"]
    st.caption(f"Remaining compute for agents, at the median: {agents:g}%.")
    number("Spread on the agents' share (%)", "agent_share_spread", 0, 400, 10,
           "1\u03c3 of the agents' share of the non-training compute in log-odds, "
           f"\u00d7100. {num('d.agent_share_spread')} gives an 80% range of about "
           f"{num('agent_lo')}\u2013{num('agent_hi')}% of all compute around "
           f"{num('agent_share')}%. Each scenario's inputs are measured from its own "
           "split, so the share moves dates only through re-splitting.")


def _tk_adv_uncertainty(number):
    """*Advanced*: *Uncertainty*, every spread and correlation, and the seed."""
    st.markdown("**Uncertainty**")
    number("Parameter uncertainty (%)", "uncertainty", 0, 100, 5,
           "Independent lognormal spread on research rates, compute growth, cycle "
           f"times, workflow human hours and workflow learning rates: {num('d.uncertainty')} is a "
           f"1\u03c3 of {num('uncertainty_sigma')} in each log, an 80% range of "
           f"{num('uncertainty_lo')}\u2013{num('uncertainty_hi')}\u00d7.")
    number("Spread on returns to research r (%)", "returns_spread", 0, 200, 5,
           f"1\u03c3 of ln r across scenarios, around the setting above. {num('d.returns_spread')} is a "
           f"~90% range of {num('returns_lo')}\u2013{num('returns_hi')}\u00d7 the setting, about Davidson & "
           "Houlden's 0.4\u20133.6 around 1.2.")
    number("Spread on judgment elasticity (%)", "judgment_spread", 0, 200, 5,
           f"1\u03c3 of the log judgment elasticity. {num('d.judgment_spread')} is an 80% range of "
           f"{num('judgment_lo')}\u2013{num('judgment_hi')}\u00d7, wide enough to hold both TasteVal regimes "
           f"and the next-step fit, which disagree by about {num('judgment_disagree')}\u00d7.")
    number("Spread on judgment-rate change (points)", "drift_spread", 0, 200, 5,
           "1\u03c3, in percentage points per 10\u00d7 capability, of the "
           "change in judgment rate. No study measures it; above 0 it is the "
           "channel by which judgment compounds into a runaway.")
    number("Spread on the scale-dependent share (%)", "scale_dependent_spread",
           0, 400, 10,
           f"1\u03c3 of the scale-dependent share in log-odds, \u00d7100. {num('d.scale_dependent_spread')} gives an "
           f"80% range of about {num('scale_lo')}\u2013{num('scale_hi')}% around "
           f"{num('d.scale_dependent')}%: three measurements on small "
           "models put it at 44\u201358%, two of them as upper bounds.")
    number("Correlation: returns to research and the software ceiling",
           "ceiling_returns_corr", 0.0, 1.0, 0.1,
           "A nearer ceiling comes with lower returns to research: algorithms "
           "close to their limits buy less per unit of effort. 0 draws them "
           "independently.")
    number("Correlation: substitutability and the scale-dependent share",
           "compute_bound_corr", 0.0, 1.0, 0.1,
           "Both read how compute-bound algorithmic progress is, so a scenario "
           "where labor stands in for compute well tends to have fewer gains that "
           "need scale. 0 draws them independently. Fattens both tails: more "
           "scenarios where every brake is weak, and more where every one binds.")
    number("Spread on the scale-dependent wait (%)", "scale_lag_spread", 0, 400, 10,
           "1\u03c3 of the log of the compute a scale-dependent gain waits for, "
           f"\u00d7100. {num('d.scale_lag_spread')} gives an 80% range of about "
           f"{num('scale_lag_setting_lo')}\u2013{num('scale_lag_setting_hi')}\u00d7 the setting.")
    number("Spread on labor\u2013compute substitutability (%)",
           "substitution_spread", 0, 200, 5,
           "1\u03c3 of the log elasticity of substitution 1/(1\u2212\u03c1). "
           f"At the default \u03c1, {num('d.substitution_spread')} gives a ~90% range of "
           f"{num('elasticity_lo')}\u2013{num('elasticity_hi')}, around "
           "Whitfill & Wu's two specifications (near 0 and 2.6).")
    number("Random seed", "seed", 0, 4294967295, 1,
           "Seeds every random draw on this tab: the evidence fans, the automated "
           "coder projection's coding dates and the takeoff scenarios, so the same "
           "settings give the same numbers on every run. Change it to see how much "
           "a number moves from sampling alone.")


def _tk_sidebar_advanced(number, coding_fit):
    """The sidebar's *Advanced* expander."""
    with st.expander("Advanced"):
        _tk_adv_compute_workforce(number)
        _tk_adv_calibration(number)
        _tk_adv_human_feedback(number, coding_fit)
        _tk_adv_breakthroughs_cycles(number)
        _tk_adv_uncertainty(number)


def _tk_render_sidebar(number, coding_fit):
    """The sidebar's *Takeoff assumptions*, under the evidence settings."""
    with st.sidebar:
        st.subheader("Takeoff assumptions")
        st.button("Reset takeoff assumptions", key="tk_reset", on_click=_tk_reset)
        st.caption("Coding automation comes from the automated coder projection; "
                   "its settings are in the RSI evidence section.")
        _ship_lag_inputs(st, china=False)
        _tk_sidebar_moves_most(number)
        _tk_sidebar_ultra(number)
        _tk_sidebar_rsi(number)
        _tk_sidebar_advanced(number, coding_fit)
        _tk_cn_sidebar(number)


def _tk_date_card(col, label, samples, help, horizon, today, end_date):
    """A milestone card: the median date, the share by `end_date`, and the 80%
    and 90% CIs."""
    col.metric(label, _tk_date(takeoff.quantile(samples, 0.5, horizon), today),
               help=help + f" {100 * np.mean(samples <= horizon):.0f}% of scenarios "
                           f"by {end_date:%b %Y}.")
    _tk_ci_captions(col, label, lambda p: _tk_date(takeoff.quantile(samples, p, horizon), today))


def _tk_gap_card(col, label, earlier, later, help, horizon, end_date):
    """A card for the time from one milestone to the next, among the scenarios
    reaching the first by `end_date`."""
    gap, reached = _tk_gap(earlier, later, horizon)
    if not reached.any():
        col.metric(label, "\u2014", help=help + " No scenario reaches the first "
                   f"milestone by {end_date:%b %Y}.")
        return
    # A scenario reaching the second milestone first reads 0, not a
    # negative span (`test_gap_cards_never_show_a_negative_span`).
    g = np.maximum(gap[reached], 0.0)
    col.metric(label, _tk_span(takeoff.quantile(g, 0.5), end_date),
               help=help + f" Among the {100 * np.mean(reached):.0f}% of scenarios "
               f"reaching the first by {end_date:%b %Y}; one not reaching the second "
               "by then counts as longer, so late starters read long, and one "
               "reaching the second first counts as 0.")
    _tk_ci_captions(col, label, lambda p: _tk_span_bound(takeoff.quantile(g, p), end_date))


def _tk_render_first_year_card(col, result, eci, eci_base, rsi, end_date):
    """*Progress in RSI's first year*: years of 2025-level ECI progress made in the
    year after RSI, drawn into `col` when any scenario reaches RSI."""
    # In years of 2025-level ECI progress, the yearly chart's unit: 2025's
    # own gain, as a rate of log effective compute through the ECI mapping.
    unit_pts = _tk_year_gain(eci.get("trained") or eci["frontier"],
                             _TK_YEARLY_BASE_YEAR) or eci["ppy"]
    year_rate = eci_base * unit_pts / eci["ppy"]
    burst = takeoff.progress_years(result, unit_pts, level=eci["model"])
    burst = burst[~np.isnan(burst)]
    if burst.size:
        def _yrs(v):
            return "runaway" if not np.isfinite(v) else f"{v:.1f} yr"
        col.metric(
            "Progress in RSI's first year", _yrs(takeoff.quantile(burst, 0.5)),
            help="Forethought's measure of an intelligence explosion: years of "
                 f"{_TK_YEARLY_BASE_YEAR}-level ECI progress made in the year after RSI, in "
                 "the unit of the yearly chart in section 3: the "
                 f"{unit_pts:.1f} ECI points the US frontier gained over "
                 f"{_TK_YEARLY_BASE_YEAR}, about {np.exp(year_rate):.1f}\u00d7 a year of "
                 "effective compute in this model. "
                 f"{100 * np.mean(burst >= 3):.0f}% of scenarios make 3 "
                 f"years or more and {100 * np.mean(burst >= 10):.0f}% make 10. "
                 "Forethought's 57% and 18% use a different yardstick, so compare "
                 "loosely: they count about 10\u00d7 a year of effective compute as a "
                 "year, hold compute fixed after automation, and start at full "
                 "automation of AI R&D, not RSI. Among the "
                 f"{len(burst) / len(rsi):.0%} of scenarios reaching RSI by the end of "
                 f"{end_date.year - 1}; one whose research runs away counts as more.")
        _tk_ci_captions(col, "first year", lambda p: _yrs(takeoff.quantile(burst, p)))


def _tk_render_cards(result, eci, params, rsi, eci_base, horizon, today, end_date):
    """The headline cards: three milestone dates, then two gaps and the first year
    after RSI."""
    a, b, c = st.columns(3)
    _tk_date_card(a, "Full coding automation", result["coding_at"],
                  "The automated coder projection below, each date paired with a scenario of "
                  "matching capability growth, or the month the scenario reaches ECI "
                  f"{eci['ultra_level']:g} if sooner: a model that capable has automated coding.",
                  horizon, today, end_date)
    at_rsi = result["outcomes"]["RSI"]
    with np.errstate(all="ignore"):
        left = {k: 100 * float(np.nanmedian(at_rsi["human_" + k]))
                if np.isfinite(at_rsi["human_" + k]).any() else float("nan")
                for k in ("experiments", "verification")}
    _tk_date_card(b, "RSI: AI directs research", rsi,
                  f"Research direction at or under its scenario's bar (median "
                  f"{params['full_human']:g}%) of its baseline "
                  "human hours, after coding automation: the AI chooses what to try next. "
                  f"At that point experiment design still needs {left['experiments']:.0f}% of its "
                  f"human hours and verification {left['verification']:.0f}% (medians); "
                  "research direction's hours average the dates two independent sources give, "
                  "the automation index's projection (when AL5, no-human, tasks arrive, a level "
                  "never yet rated) and the next-step study (when AI's choice of next step "
                  "nears what a judge shown the finished session picks); "
                  + ("on autopilot (the default) those are dropped, so from RSI on no stage needs "
                     "people." if params["rsi_autopilot"] else
                     "with autopilot off they keep falling at their own pace."),
                  horizon, today, end_date)
    _tk_date_card(c, f"Ultraintelligence: ECI {eci['ultra_level']:g}", eci["ultra"],
                  f"When a scenario's best trained model first reaches ECI {eci['ultra_level']:g}. "
                  f"Today's trained frontier is ~{eci['now']:.0f}: the latest US release "
                  f"({eci['released']:.0f}) plus {_ship_lag('us'):.0f} days of the trend, "
                  "the US trained-to-release lag.", horizon, today, end_date)
    a, b, c = st.columns(3)
    _tk_gap_card(a, "Coding automation \u2192 RSI", result["coding_at"], rsi,
                 "Time from each scenario's coding-automation date (the automated coder projection's, or the "
                 f"month its ECI reaches {eci['ultra_level']:g} if sooner) to its RSI date.",
                 horizon, end_date)
    _tk_gap_card(b, "RSI \u2192 ultraintelligence", rsi, eci["ultra"],
                 "How fast the takeoff is: time from each scenario's RSI date to its "
                 f"ECI reaching {eci['ultra_level']:g}. A model that reaches ECI "
                 f"{eci['ultra_level']:g} counts as having automated coding, so RSI never waits on "
                 "a later coding date from the automated coder projection.", horizon, end_date)
    _tk_render_first_year_card(c, result, eci, eci_base, rsi, end_date)


def _tk_render_headline(top, rsi_odds, bar):
    """Runs the scenarios and draws the headline into `top`: the RSI odds line, the
    cards and the ultraintelligence explainer. Returns what the sections below read,
    `result` and `eci` clipped to the sidebar's year, or None when there is no run."""
    with top.container(key="tk_headline"):
        today = _today()
        end_date = datetime(_TK_SIM_END_YEAR, 12, 31)
        horizon = (end_date - today).total_seconds() / (365.25 * 86400)
        view_end = datetime(int(st.session_state["tk_end_year"]), 12, 31)
        view_years = (view_end - today).total_seconds() / (365.25 * 86400)
        run = _tk_run(today, progress=lambda step: _tk_loading(bar, step))
        if isinstance(run, str) or "error" in run:
            (st.info(run) if isinstance(run, str) else st.error(run["error"]))
            return None
        params, result, eci = run["params"], run["result"], run["eci"]
        rsi, eci_base = result["events"]["RSI"], run["eci_base"]
        experiment_starts, pace_today, pace_yield = (
            run["experiment_starts"], run["pace_today"], run["pace_yield"])
        with rsi_odds.container():
            st.markdown(_tk_rsi_odds_text(rsi, horizon, today, end_date))
            st.caption(_TK_ODDS_CAVEAT)
        _tk_render_cards(result, eci, params, rsi, eci_base, horizon, today, end_date)
        _fill_al5_card(_tk_al5_at(run), today, horizon, end_date)
        with st.expander(f"What “ultraintelligence” means, and why ECI "
                         f"{_TK_ULTRA_ECI:g}"):
            st.markdown(_tk_ultra_explainer(eci["ultra_level"]))
        _tk_loading(bar, 3)
        medians = [(label, takeoff.quantile(samples, 0.5, horizon))
                   for label, samples in (("Coding automated", result["coding_at"]), ("RSI", rsi),
                                          ("Ultraintelligence", eci["ultra"]))]
        markers = [(label, today + timedelta(days=float(t * 365.25)))
                   for label, t in medians if 0 <= t <= view_years]
        # Charts stop at the sidebar's year; everything quoted above runs to the end.
        result = _tk_clip(result, view_years)
        eci = dict(eci, paths=eci["paths"][:, :len(result["workflow_progress"]["years"])])
    return dict(run=run, params=params, result=result, eci=eci, rsi=rsi, today=today,
                view_end=view_end, end_date=end_date, horizon=horizon, markers=markers,
                medians=medians, pace_today=pace_today, experiment_starts=experiment_starts,
                pace_yield=pace_yield)


def _tk_render_inside(params, result, today, pace_today):
    """*Inside the takeoff model*: the evidence trends, research pace so far, the
    evidence-to-pace diagram and its math."""
    st.header("Inside the takeoff model")
    st.subheader("What the evidence feeds in")
    chain = _tk_evidence_chain(params)
    _fn_caption(
        "Each trend below is a yearly growth rate. The model turns each into one setting "
        "by asking how fast it grows per unit of effective compute; the diagram after shows "
        "every step with its number.",
        ("per unit of effective compute",
         "Effective compute is training compute times algorithmic efficiency. An "
         "elasticity e: when effective compute grows c×, the quantity grows as "
         "1 − T + T·c^e, with T the share of AI's gains that transfer to research "
         f"({chain['T']:.0%}). So e = ln((g − 1 + T) / T) ÷ ln c for a quantity growing g× "
         f"a year while effective compute grows c = ×{chain['cap_y']:.1f} a year."))
    st.plotly_chart(_tk_evidence_fig(dict(
        {k: st.session_state["tk_" + k] for k in ("taste_slope", "coding_slope")},
        today=today, pace_today=pace_today)), width="stretch")
    wp = result["workflow_progress"]
    _tk_render_pace_so_far(today)
    st.markdown("**How the evidence reaches the pace**")
    _fn_caption(
        "Read left to right: each piece of evidence is measured as a yearly rate, "
        "converted, and becomes a setting; settings drive five factors; the net pace "
        "is today's pace times those factors.",
        ("today's pace times those factors",
         "Colours match the factor lines in chart 1. Judgment multiplies the whole pace, "
         "so it moves dates most; coding labor works through people and AI's labor, "
         "which matters less when experiment compute is the scarcer input. Compute, "
         "staff growth and returns come from the Data Centers tab and the sidebar."))
    st.graphviz_chart(_tk_flow_dot({
        "chain": chain,
        "taste_set": float(st.session_state["tk_taste_slope"]),
        "taste_used": float(params["taste_slope"]),
        "coding": float(params["coding_slope"]),
        "pace_today": pace_today,
        "cal_weight": float(st.session_state["tk_cal_weight"]),
        "compute_source": ("Data Centers tab\\nUS largest-run projection"
                           if st.session_state["tk_dc_compute"] else
                           "Sidebar compute growth"),
        "compute_growth": float(np.exp(np.interp(
            1.0, wp["years"], np.median(wp["compute_log"], axis=0)))),
        "hiring": float(params["hiring_growth"]),
        "returns": float(st.session_state["tk_returns"]),
    }), width="stretch")
    with st.expander("The math, step by step"):
        st.markdown(_tk_evidence_math(chain))
    with st.expander("Why this isn't METR's ~2×"):
        _tk_render_pace_vs_metr()


def _tk_render_moves_pace(result, today, pace_today, view_end, medians):
    """*What moves the pace*: the factor lines, and the multiplication read at one date."""
    with st.expander("What moves the pace", key="tk_ex_moves"):
        _fn_caption(
            "Multiply the five factors and you get the dotted line.",
            ("five factors",
             "Compute: training and experiment compute with neither AI help nor more "
             "staff. Experiment compute grows at a fixed share of the frontier run's "
             "growth, the rate that makes today's pace steady with "
             "AI frozen, as history had it. Human researchers: what more staff add, as "
             "headcount grows until RSI; they speed only the share of work people still "
             "do, so they count for nothing on autopilot. AI capabilities: AI coding help "
             "and AI taking over research hours, worth less when experiment compute is the "
             "scarcer input. These three split the labor and experiment input exactly, "
             "blended with OpenAI's experiment trend in year one. Research judgment rises with model capability. Harder ideas: each "
             "improvement makes the next harder to find."))
        st.plotly_chart(_tf(_tk_to(_tk_factors_fig(result, today), view_end)), width="stretch")
        meds = dict(medians)

        def when(t):
            return f"{today + timedelta(days=float(t * 365.25)):%b %Y}"
        # The date the multiplication is read at (`tk_mult_at`).
        stops, auto = _tk_mult_stops(today, result["workflow_progress"]["years"][-1],
                                     meds["RSI"])
        labels = [lab for lab, _ in stops]
        # The URL omits the param while the slider sits at this computed start.
        st.session_state.setdefault("_url_auto_defaults", {})["tk_mult_at"] = auto
        if st.session_state.get("tk_mult_at") not in labels:
            st.session_state["tk_mult_at"] = auto

        # A fragment: the slider only redraws this chart from `result`, so moving
        # it reruns this block, not the page (no draws here, so no seed needed).
        # A fragment rerun skips the end-of-run URL sync, so the slider's
        # callback writes the URL; the changed-settings badge catches up on the
        # next full rerun (`test_the_multiplication_slider_reruns_only_its_fragment`).
        @st.fragment
        def _tk_mult_section():
            _at = st.session_state["tk_mult_at"]
            with st.expander("The multiplication at "
                             + ("today" if _at == "Today" else f"the end of {_at}"),
                             key="tk_ex_mult"):
                pick = st.select_slider(
                    "Read the multiplication at", labels, key="tk_mult_at",
                    on_change=_sync_session_to_url,
                    help=f"Today, or the end of any month to {labels[-1]}. Starts at the month "
                         "nearest " + (f"the median RSI ({when(meds['RSI'])})."
                                       if np.isfinite(meds["RSI"]) else
                                       "the median RSI, or the last month when RSI is not "
                                       "reached."))
                at_t = dict(stops)[pick]
                at_label = "today" if pick == "Today" else f"the end of {pick}"
                mult_fig, product, net = _tk_multiply_fig(result, pace_today, at_t, at_label)
                _fn_caption(
                    f"Today's {pace_today:g}\u00d7, then each factor's median change to that "
                    "date, on a log scale: each bar starts where the last ended.",
                    ("each factor's median change",
                     f"The steps multiply to {product:.3g}\u00d7; the last bar is the net "
                     f"pace's own median, {net:.3g}\u00d7, since medians of the factors don't "
                     "multiply exactly to the median of their product. Research judgment and "
                     "harder ideas each run to large multiples and largely cancel."))
                st.plotly_chart(mult_fig, width="stretch")
        _tk_mult_section()


def _tk_render_research_speeds(result, today, markers, view_end, experiment_starts,
                               pace_yield):
    """Section 1: the pace charts, and the compute going in and how it is split."""
    st.subheader("1. Research speeds up")
    pace_history = _tk_pace_history(np.exp(experiment_starts) * pace_yield, today)
    pace_note = "from today's ECI growth"
    st.markdown("**Capability relative to 2025**")
    _fn_caption(
        "Research pace as a multiple of 2025 from AI capabilities and research "
        "judgment alone, with headcount, compute and idea difficulty held at today's.",
        ("headcount, compute and idea difficulty held",
         "The net pace below with its human-researchers, compute and harder-ideas "
         "factors taken back out from today on; today's level still carries the past's. "
         "Medians, with the middle 80% shaded. The axis stops at "
         f"{_TK_CAPABILITY_VIEW:,.0f}\u00d7."))
    st.plotly_chart(_tf(_tk_to(_tk_pace_fig(
        result, today, markers, history=pace_history, today_note=pace_note,
        capability=True), view_end)), width="stretch")
    st.markdown("**Overall net research speedup**")
    _fn_caption(
        "Research pace as a multiple of 2025, with more researchers and harder "
        "ideas. Verticals mark milestone medians.",
        ("Research pace", "Useful work before validation, including work in "
         "progress while successors train. Medians, with the middle 80% shaded. "
         f"The axis stops at {_TK_PACE_VIEW:,}\u00d7; scenarios that run away "
         "leave the top of the chart."))
    st.plotly_chart(_tf(_tk_to(_tk_pace_fig(
        result, today, markers, history=pace_history, today_note=pace_note), view_end)),
        width="stretch")
    with st.expander("Compute", key="tk_ex_compute"):
        st.markdown("**Compute going in**")
        _fn_caption(
            "The compute each scenario trains and experiments with, as a multiple of today's. "
            "Verticals mark milestone medians.",
            ("compute each scenario",
             "One growth rate per scenario: with the sidebar's data-center toggle on (the "
             "default), the average over the next five years of one sampled US "
             "largest-training-run path from the Data Centers tab; off, the flat rate set "
             f"there. From the end of {_TK_COMPUTE_SLOW_YEAR} each keeps the sidebar's share "
             "of its log growth, and from its own RSI date it grows at the sidebar's "
             f"\u00d7{float(st.session_state['tk_rsi_compute_boost']):g} of its rate. Training, "
             "experiments and agents split this one budget."))
        st.plotly_chart(_tf(_tk_to(_tk_compute_fig(
            result, today, datetime(_TK_COMPUTE_SLOW_YEAR, 12, 31), result.get("hist_compute"),
            markers), view_end)), width="stretch")
        st.markdown("**Where the compute goes**")
        _fn_caption(
            "Training, experiments and running AI researchers, stacked as multiples of "
            "today's total compute: the chart above, split as the chart below.",
            ("stacked as multiples",
             "The median compute times the median split, so the top edge is the median "
             "above. The hover gives each part's own middle 80% across scenarios. The axis "
             "is log, so the upper bands look thinner than their share. Today's split is training "
             f"{result['params']['training_share']:g}%, experiments "
             f"{result['params']['experiment_share']:g}%, AI researchers the rest."))
        st.plotly_chart(_tf(_tk_to(_tk_compute_split_fig(result, today, markers), view_end)),
                        width="stretch")
        st.markdown("**How the compute is split**")
        _fn_caption(
            "Training keeps its share; the rest goes to running AI researchers or to "
            "experiments, re-split as AI changes what each is worth.",
            ("re-split as AI changes",
             "The labor-compute mean's first-order condition, anchored at today's split and "
             "driven only by what AI changes. When AI labor is abundant and the two are "
             "complements (most scenarios), compute moves to experiments, so the AI "
             "researchers' share falls even as copies multiply. Sidebar: *Labs re-split "
             "compute as AI changes* (off holds today's split)."))
        st.plotly_chart(_tf(_tk_to(_tk_split_fig(result, today, markers), view_end)),
                        width="stretch")


def _tk_render_people(result, today, markers, view_end):
    """Section 2: each stage's human hours falling toward the RSI bar."""
    st.subheader("2. People step out of the loop")
    ladder = load_rsi_automation()
    last = ladder[-1]["date"]
    _fn_caption(
        "RSI is when research direction is under the bar, after coding is automated. "
        "Verticals mark milestone medians. Black dots are measured; the faint lines are our "
        f"estimate of each stage's past, dotted since the last reading ({last:%b %Y}).",
        ("our estimate of each stage's past",
         "Each month's index reading (the share of tasks at each automation level) times the "
         "human hours we assume each level leaves in each stage, the same table that sets "
         "today's start. The index is measured; its split by stage is not, so the shading "
         "carries the model's own uncertainty about those hours back (the 80% range)."),
        ("dotted since the last reading",
         "The index's fitted trend carried forward to today, which is where the model starts. "
         "The ranges here are as wide as today's; they do not widen for the missing months."),
        ("research direction is under the bar",
         "Checked per scenario, not on the medians. How fast human hours fall "
         "with capability is calibrated on the automation index; how much each "
         "level leaves people in each stage is assumed (table below)."))
    st.plotly_chart(_tf(_tk_to(_tk_humans_fig(result, today, ladder, markers,
                                             _tk_stage_trend(), _tk_speed_prior()),
                               view_end)), width="stretch")
    _tk_render_human_shares()
    _tk_render_type_trends(view_end)


def _tk_types_fig(trend, view_end, seed, prior, n=1000):
    """Each task type's AL4+ share: Figure 5's readings, then the scenarios' median and
    80% band under a split `trend`, dotted from the last reading to today."""
    dates, shares = load_rsi_by_type()
    today = _tk_ladder_start()[0]
    since = (dates[-1] - today).total_seconds() / 86400
    gap = np.linspace(since, 0, 7)
    ahead = np.arange(0.0, max((view_end - today).days, 30) + 10, 10)
    shared, lines = _tk_split_draws(trend, n, seed, prior)
    paths = _tk_split_al4(np.r_[gap, ahead], shared, lines)
    row = {_OPENAI_ONET_FOR_ACTIVITY.get(a[0]): i for i, a in enumerate(_TK_ACTIVITIES)}
    fig = go.Figure()
    colors = {"Decide": "#c0392b", "Design": "#d68910", "Run": "#27ae60",
              "Communicate": "#16a085", "Build": "#2980b9", "Analyze": "#8e44ad"}
    when = [today + timedelta(days=float(d)) for d in np.r_[gap, ahead]]
    k = len(gap)
    for name, color in colors.items():
        path = paths[row[name]].copy()
        # Every scenario leaves from the last reading, which is measured, and is on
        # its own path by today.
        last = np.log(shares[name][-1] / (1 - shares[name][-1]))
        path[:, :k] += (last - path[:, :1]) * np.linspace(1, 0, k)
        lo, mid, hi = 100 / (1 + np.exp(-np.quantile(path, [.1, .5, .9], axis=0)))
        for a, b, alpha in ((0, k, 0.07), (k, len(when), 0.12)):
            fig.add_trace(go.Scatter(
                x=when[a:b] + when[a:b][::-1], y=np.r_[hi[a:b], lo[a:b][::-1]].tolist(),
                mode="lines", line=dict(width=0), fill="toself", fillcolor=_tk_rgba(color, alpha),
                name=f"{name}: middle 80%", legendgroup=name, hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=dates, y=100 * shares[name], mode="lines+markers", name=name,
            line=dict(color=color, width=2), legendgroup=name,
            hovertemplate="%{x|%b %Y}: %{y:.0f}%<extra>" + name + "</extra>"))
        for a, b, label, dash in ((0, k, "no data yet", "dot"),
                                  (k, len(when), "projected", "dash")):
            fig.add_trace(go.Scatter(
                x=when[a:b], y=mid[a:b].tolist(), mode="lines", name=f"{name}, {label}",
                legendgroup=name, showlegend=False, line=dict(color=color, width=2, dash=dash),
                # `text`, not customdata, which today-forward mode fills with its dates.
                text=[f"{p:.0f}\u2013{q:.0f}%" for p, q in zip(lo[a:b], hi[a:b])],
                hovertemplate="%{x|%b %Y}: %{y:.0f}% (80%: %{text}), " + label + "<extra>" + name + "</extra>"))
    _tk_add_eras(fig, dates[0], dates[-1], today, view_end)
    fig.update_xaxes(range=[dates[0] - timedelta(days=12), view_end])
    fig.update_layout(height=460, margin=dict(l=50, r=30, t=50, b=40), hovermode="closest",
                      yaxis=dict(title="Tasks at AL4 or above", range=[0, 101], ticksuffix="%"),
                      legend=dict(orientation="h", y=-0.12, yanchor="top", x=0))
    return fig


def _tk_render_type_trends(view_end):
    """The expander under section 2 on Figure 5's task types."""
    trend, prior = _tk_stage_trend(), _tk_speed_prior()
    shown = _TK_TREND_MIX if trend == _TK_TREND_SAME else trend
    with st.expander("How fast each type of research work is being handed over",
                     key="tk_ex_types"):
        double = {k: np.log(2) / v[1] for k, v in _tk_type_fits().items()}
        index = np.log(2) / _rsi_auto_fit(load_rsi_automation())[2]
        odds = _tk_index_speed_odds(prior)
        dates, shares = load_rsi_by_type()
        notes = [
            ("double every",
             "Fitted to April, July and October 2026 only (January has types at zero). Every "
             f"type is slower here ({min(double.values()):.0f} to {max(double.values()):.0f} days) "
             f"than the automation index ({index:.0f} days), so part of the gap is the dataset, "
             "not the type of work. Anthropic says the two are not directly comparable and "
             "that these labels are not validated against human raters."),
            ("Shading is the middle 80% of scenarios",
             "Each scenario draws its own line per type from the fit's uncertainty (noise "
             "pooled across types, as three readings each say little alone). At the index's "
             "speed the index is taken at its fitted trend, so its own uncertainty is not in "
             "the band.")]
        mix = ""
        if shown == _TK_TREND_MIX:
            mix = (f" {100 * odds:.0f}% of scenarios move at the index's speed and "
                   f"{100 * (1 - odds):.0f}% at each type's own.")
            notes.append(("move at the index's speed",
                          f"From even-handed odds of {100 * prior:.0f}% (the sidebar's prior), "
                          "updated on which speed better forecasts October, for these tasks and "
                          "for whole workstreams grouped from crisp to fuzzy. Tasks "
                          "favor their own rates and workstreams the index's. It is one "
                          "quarter of one dataset, with a judgment for how much a whole "
                          "reading can jump, so the odds are soft."))
        _fn_caption(
            f"Deciding what to work on trails: {100 * shares['Decide'][-1]:.0f}% of "
            f"those tasks were led by AI in {dates[-1]:%b %Y}, and the odds "
            f"double every {double['Decide']:.0f} days.{mix} "
            "Shading is the middle 80% of scenarios. "
            + ("The forecast is set to one trend for all work, not these; *Automation trend by "
               "type of work* under *What decides RSI* switches it."
               if trend == _TK_TREND_SAME else ""),
            *notes)
        st.plotly_chart(_tf(_tk_types_fig(shown, view_end, _tk_seed(), prior)), width="stretch")


def _tk_render_human_shares():
    """The expander under section 2: the automation index's human share today, and
    where people's time goes by activity."""
    with st.expander("Where today's human share comes from, and where people's time goes",
                     key="tk_ex_human"):
        latest = _tk_ladder_start_row()
        hours = _TK_AL_HUMAN_HOURS
        st.markdown("**Where today's human share comes from**")
        _fn_caption(
            f"The R&D automation index's mix of tasks, its trend carried to today ({latest['date']:%b %Y}) "
            f"from its last reading ({load_rsi_automation()[-1]['date']:%b %Y}), times the human "
            f"time each level still takes: people at {1 / _tk_ladder_human_share(latest, hours):.2f}"
            "\u00d7 their unassisted speed.",
            ("human time each level still takes",
             "The index rates who leads a task, not how long people spend on it, so the time "
             "per level and stage is a judgment, used as it stands; the speed-up above is what "
             "it and the index's mix imply. AL0 and AL5 stay at 100% and 0%. "
             "Direction keeps the most: at AL4 AI works from a person's high-level prompt and "
             "the person decides what ships (Anthropic's definition), so direction stays mostly "
             "human until AL5, while experiments are handed over first (Epoch's researcher "
             "interviews and Anthropic's staff studies rank the stages so; none gives numbers)."))
        bands = _tk_al_bands(latest) + [latest['al5'] / 100]
        names = ["AL0", "AL1", "AL2", "AL3", "AL4 (AI leads, person supervises)", "AL5 (no human)"]
        stages = _tk_stage_shares(latest, hours)
        overall = _tk_overall_hours(hours)
        st.dataframe(pandas.DataFrame({
            "Level": names + ["Human share of each stage's work"],
            "Share of tasks": [f"{100 * b:.1f}%" for b in bands] + [""],
            **{f"{name}: human time": [f"{100 * v:.0f}%" for v in row]
               + [f"{100 * share:.1f}%"]
               for name, row, share in zip(takeoff.WORKFLOW_STAGES, hours, stages)},
            "All stages, weighted": [f"{100 * v:.1f}%" for v in overall]
                                    + [f"{100 * _tk_ladder_human_share(latest, hours):.1f}%"],
        }), hide_index=True, width="stretch")
        trend = _tk_stage_trend()
        if trend != _TK_TREND_SAME:
            starts = _tk_split_path(trend, [0.0], _tk_speed_prior())[:, 0]
            _fn_caption(
                "The table gives every stage the same mix of tasks. With work split by type, "
                "the model starts from "
                + ", ".join(f"{100 * v:.0f}% for {name.lower()}"
                            for name, v in zip(takeoff.WORKFLOW_STAGES, starts))
                + f": {100 * float(takeoff.WORKFLOW_WEIGHTS @ starts):.0f}% overall.",
                ("split by type",
                 "Each activity's share of tasks at AL4 comes from its own task type, so "
                 "coordination, which is well ahead of deciding, brings research "
                 "direction's start down even though deciding itself trails."))

        path = _tk_activity_path()
        if path is not None:
            act_hours, years, shares = path
            total = shares.sum(axis=0)
            human = shares[:, 0]

            def on(y):
                return latest['date'] + timedelta(days=365.25 * y)

            def first_under(series, level):
                hit = np.flatnonzero(series < level)
                return f"{on(years[hit[0]]):%b %Y}" if hit.size else "not in view"
            mid_2027 = float(np.interp((datetime(2027, 7, 1) - latest['date']).days / 365.25,
                                       years, total))
            st.markdown("**Where people's time goes, and when it stops being the bottleneck**")
            _fn_caption(
                f"In mid-2027 people still do {100 * mid_2027:.0f}% of the unassisted hours, so "
                f"research can run at most {1 / mid_2027:.1f}\u00d7 however fast AI is; human time "
                f"falls under 5% in {first_under(total, 0.05)} and under 1% in "
                f"{first_under(total, 0.01)}, as AL5 arrives. The OpenAI column is a cross-check.",
                ("The OpenAI column",
                 "Share of OpenAI coding-agent sessions finished with no human intervention, "
                 "by O*NET work category, Aug 1\u2013Nov 24 2026, with its 95% interval "
                 "(OpenAI, Research acceleration, updated Dec 2026). It is success on the tasks "
                 "people chose to delegate, not a share of hours, so it cannot set these "
                 "priors; but it runs the other way: OpenAI's agents do worst on building "
                 "and best on deciding and communicating, where the priors keep people "
                 "longest. The model does not read it."),
                ("at most",
                 "Amdahl's law: with AI infinitely fast on its part, research takes the human "
                 "hours left, so the ceiling is one over their share. A readout of the "
                 "automation index's projection at its median AL4-to-AL5 gap, on the calendar; "
                 "the model moves each scenario along it in capability time and draws its own "
                 "gap, and does not read this table."),
                ("unassisted hours",
                 "Every column is people's hours as a share of an unassisted researcher's total. "
                 "No study measures how AI researchers split their time; the unassisted column "
                 "triangulates Epoch's researcher interviews (2024: direction takes \"relatively "
                 "little dedicated time, but crucial\"; engineering and debugging are the "
                 "time-consuming part) and Microsoft's developer time study (about half the day "
                 "on development, the rest coordination). The level columns follow Anthropic's "
                 "definitions and move time, not just cut it: at AL3 Claude writes the code under "
                 "close direction, so people write none and direct and review more. Each stage's "
                 "activities sum to the model's hours for it."))
            st.dataframe(pandas.DataFrame({
                "Activity": [a[0] for a in _TK_ACTIVITIES],
                "Stage": [dict(zip(takeoff.WORKFLOW_KEYS, takeoff.WORKFLOW_STAGES))[a[1]]
                          for a in _TK_ACTIVITIES],
                "Unassisted": [f"{100 * h[0]:.1f}%" for h in act_hours],
                "At AL3": [f"{100 * h[3]:.1f}%" for h in act_hours],
                "At AL4": [f"{100 * h[4]:.1f}%" for h in act_hours],
                "Today": [f"{100 * v:.1f}%" for v in human],
                "Share of people's time today": [f"{100 * v / human.sum():.0f}%" for v in human],
                "OpenAI: agents finish unaided": [_openai_onet_cell(a[0]) for a in _TK_ACTIVITIES],
            }), hide_index=True, width="stretch")


def _tk_render_workforce(result, today, markers, view_end):
    """The *Anthropic's research workforce* expander: heads and full-time equivalents."""
    with st.expander("Anthropic's research workforce", key="tk_ex_workforce"):
        wf_humans, wf_hiring, wf_decline, wf_copies = _tk_workforce_settings()
        _fn_caption(
            "How many researchers Anthropic has, human and AI, and what they add up to in "
            "human full-time equivalents. Anchored on its S-1.",
            ("Anchored on its S-1",
             "Anthropic's S-1/A: ~5,300 employees at Sep 30, 2026, up ~170% in a year, \"a "
             "majority\" in research, engineering and product; and staff's Claude usage, "
             "valued at list price, grew over 250× from Jan to Sep 2026 and passed cash "
             "payroll in April. List-price spend is not a count of agents; the "
             f"{num('d.wf_copies')} copies default is a reported figure we could not confirm."),
            ("How many researchers",
             f"Human research staff start at {wf_humans:,.0f} (the S-1's majority of ~5,300), "
             f"change {wf_hiring - 1:+.0%} a year while labs "
             f"keep hiring and {wf_decline - 1:+.0%} a year after each scenario's "
             "RSI, once autopilot makes them unneeded; both rates are assumptions. AI research "
             f"agents start at {wf_copies:,.0f} copies running today (an estimate) and grow "
             "with the compute for running agents (total compute times the share labs give "
             "them, which falls as they re-split toward experiments)"
             + (" and with more copies as algorithms improve."
                if result["params"]["ai_copies"] else
                "; better algorithms raise what each copy is worth, not how many run.")),
            ("human full-time equivalents",
             "Today the copies together do the automation index's share of research work, so "
             f"each is worth about {_tk_copy_worth_today(result, wf_humans, wf_copies):.2f} of a "
             "person. Each grows in worth as effective training compute to the power "
             f"{result['params']['speed_slope']:g} (Advanced, *AI work rises with "
             "capability*), drawn per scenario: the power the model's own research "
             "speed uses. The chart is a readout and moves no date."))
        st.plotly_chart(_tf(_tk_to(_tk_workforce_fig(result, today, markers), view_end)),
                        width="stretch")


def _tk_render_eci(result, today, eci, markers, view_end):
    """Section 3: projected ECI against today's trend, then its pace."""
    st.subheader("3. What it does to capability (ECI)")
    rates = result["eci_rates"]
    _fn_caption(
        "Each scenario's model capability, read as Epoch's ECI, against today's "
        "trend continued (dashed) and the 2024\u201325 pace continued from the end of "
        "2025 (dotted); the gap above them is the takeoff.",
        ("read as Epoch's ECI",
         f"The ECI frontier has climbed {eci['ppy']:.1f} points a year; today's "
         "modeled capability growth is mapped to exactly that, so any faster "
         "growth in a scenario reads as faster ECI growth. Capability is the best "
         "deployed model's training compute and algorithmic efficiency, "
         f"read at {rates['compute'] * np.log(10):.1f} ECI per 10\u00d7 compute (the "
         "Compute/capabilities tab's measured exchange rate) and "
         f"{rates['software'] * np.log(10):.1f} per 10\u00d7 algorithms: the rest of the "
         f"frontier's climb, {rates['algo_ppy']:.1f} points a year"
         + (f", against that tab's own fixed-compute fits of {rates['fg_b_time']:.1f} "
            f"(frontier-grade models) and {rates['pooled_b_time']:.1f} (all models)"
            if rates['fg_b_time'] is not None and rates['pooled_b_time'] is not None else "")
         + ". Algorithms earn more per 10\u00d7 because compute explains only "
         f"{eci['ppy'] - rates['algo_ppy']:.1f} of the {eci['ppy']:.1f} points; one rate "
         "for both would also fit the climb but credit an algorithm-driven takeoff less, "
         f"so ultraintelligence would come later. For the first {12 * _TK_ECI_FLOOR_YEARS:g} months ECI is floored at the trend, since no new model has "
         "shipped yet."))
    st.plotly_chart(_tf(_tk_label_trends(_tk_to(_tk_eci_fig(
        result, today, eci, markers,
        futures=st.session_state.get("tk_single_futures", False)), view_end))),
        width="stretch")
    st.checkbox("Show single futures", key="tk_single_futures",
                help="Three scenarios drawn on their own, at the 10th, 50th and 90th "
                     "percentile of RSI date: each the one with the middle end ECI among "
                     f"the {_TK_FUTURE_NEIGHBORS} nearest it in RSI rank. The median is "
                     "smooth because scenarios take off at different dates; a single "
                     "future bends after its own RSI.")
    _tk_render_eci_pace(result, today, eci, markers, view_end)


def _tk_render_eci_pace(result, today, eci, markers, view_end):
    """The expander under section 3: ECI points a year, and 2025-level years per year."""
    with st.expander("How fast ECI climbs, and 2025-level progress each year",
                     key="tk_ex_eci_pace"):
        st.markdown("**How fast ECI climbs**")
        _fn_caption(
            "ECI points gained a year in each scenario, read over six months so single "
            "model releases don't spike it. A rising line is superexponential growth.",
            ("read over six months",
             "Each scenario's ECI change over a centered six-month window, per year; then "
             "the median and middle 80% across scenarios. The dashed line is today's "
             "setting, the dotted one the 2024–25 average (1× pace)."))
        rate_fig = _tk_eci_rate_fig(result, today, eci, markers)
        if rate_fig is None:
            st.caption("Too little of the chart's range is left to read a six-month rate: "
                       "set *Project through* to a later year.")
        else:
            st.plotly_chart(_tf(_tk_to(rate_fig, view_end)), width="stretch")
        st.markdown("**2025-level ECI progress in each year**")
        _fn_caption(
            f"How many years of ECI progress at {_TK_YEARLY_BASE_YEAR}'s pace each calendar year "
            f"makes: {today.year - 1} measured, {today.year} measured to today, later years "
            "projected. Not chart 1's \u00d7 2025, which counts experiments.",
            ("Not chart 1's",
             "Chart 1 measures research by OpenAI's experiments per researcher, about "
             f"{num('experiments_last')}\u00d7 2025 today. This chart measures capability "
             "(ECI) gained: compare the measured bars. Research is also only part of capability "
             f"growth: compute adds {eci['ppy'] - result['eci_rates']['algo_ppy']:.1f} of "
             f"today's {eci['ppy']:.1f} ECI points a year, and most "
             "research gains wait for a training run before they count."),
            (f"{_TK_YEARLY_BASE_YEAR}'s pace",
             f"The ECI points the US frontier gained over {_TK_YEARLY_BASE_YEAR}, "
             f"{_tk_year_gain(eci.get('trained') or eci['frontier'], _TK_YEARLY_BASE_YEAR) or eci['ppy']:.1f}: a year "
             "adding twice that made two years. That is below the frontier's fitted "
             f"{eci['ppy']:.1f} points a year over 2024\u201326, which the ECI chart and the "
             "ultraintelligence date use, so the projected years here read about "
             f"{eci['ppy'] / (_tk_year_gain(eci.get('trained') or eci['frontier'], _TK_YEARLY_BASE_YEAR) or eci['ppy']):.2f}"
             "\u00d7 what they would against that trend. One calendar year is lumpy: a release "
             "landing just before Jan 1 moves it. Bars are the median "
             "scenario, whiskers the middle 80%; the hover gives the share making 3 and 10 "
             "years, Forethought's thresholds. A scenario whose research runs away counts as "
             f"more than any number; the axis stops at {_TK_YEARLY_VIEW}."))
        st.plotly_chart(_tk_yearly_fig(_tk_yearly_progress(result, eci, today, view_end.year),
                                       today), width="stretch")
        _tk_render_first_burst(result, eci, today)


# The multiples of 2025's ECI gain the first-burst table reads, and how many
# year-ends from this one it reads them by.
_TK_BURST_MULTIPLES = (2, 3)
_TK_BURST_YEARS = 3


def _tk_render_first_burst(result, eci, today):
    """The share of scenarios whose first 12 months gaining at least 2x (3x)
    2025's ECI gain begin by each of the next year-ends; a year-end whose
    stretches would end past the chart's range is left out."""
    starts, last = _tk_first_burst(result, eci, _TK_BURST_MULTIPLES)
    ends = [(y, (datetime(y + 1, 1, 1) - today).total_seconds() / (365.25 * 86400))
            for y in range(today.year, today.year + _TK_BURST_YEARS)]
    ends = [(y, t) for y, t in ends if t <= last]
    if not ends:
        return
    st.markdown("**When the first 2\u00d7 and 3\u00d7 year begins**")
    _fn_caption(
        "Take the first 12 months in which frontier ECI gains at least X times what it "
        f"gained in all of {_TK_YEARLY_BASE_YEAR}: the share of scenarios in which that "
        "stretch begins before each year-end.",
        ("first 12 months",
         "Any 12 months, not a calendar year: every start date is tried, and the "
         "earliest whose 12 months reach the multiple counts. The unit is the chart "
         "above's. A scenario whose research runs away counts once it does. "
         f"The first column counts stretches beginning between today and the end of "
         f"{today.year}."))
    head = "| At least | " + " | ".join(f"Before end of {y}" for y, _ in ends) + " |"
    rows = [f"| {m}\u00d7 {_TK_YEARLY_BASE_YEAR}'s gain | "
            + " | ".join(f"{100 * np.mean(starts[m] < t):.0f}%" for _, t in ends) + " |"
            for m in _TK_BURST_MULTIPLES]
    st.markdown("\n".join([head, "|---|" + "--:|" * len(ends), *rows]))


def _tk_render_arrivals(rsi, eci, horizon, today, view_end, end_date):
    """Section 4: arrival dates and the RSI-to-ultraintelligence gap."""
    st.subheader("4. When it happens, and how fast")
    gap, reached = _tk_gap(rsi, eci["ultra"], horizon)
    _fn_caption(
        f"Arrival dates through {view_end:%Y}, and the time from RSI to "
        "ultraintelligence: a short gap is a fast takeoff.",
        ("Arrival dates",
         "Share of all scenarios per month (top) and by each date (bottom). A curve "
         "ending under 100% leaves the rest arriving later or never."),
        ("time from RSI to ultraintelligence",
         f"Among the {100 * np.mean(reached):.0f}% of scenarios reaching RSI by "
         f"{end_date:%Y}; one not reaching ultraintelligence by then stays in the "
         "denominator, and one reaching it before RSI counts as 0."))
    st.plotly_chart(_tf(_tk_dist_fig(rsi, eci["ultra"], gap[reached], today, view_end,
                                     end_date)), width="stretch")


def render_takeoff():
    """The Takeoff tab, behind a loading bar that stays up until its last
    chart is drawn, whichever way the tab returns."""
    loading = []
    try:
        _render_takeoff(loading)
    finally:
        for slot in loading:
            slot.empty()

def _render_takeoff(loading):
    """The tab's body; `loading` collects the loading bar `render_takeoff` clears."""
    # The evidence fans draw from numpy's global generator; the cached coding
    # dates and the simulator seed their own draws from the same value.
    np.random.seed(_tk_seed())
    coding_fit = _tk_follow_uplift()
    for key, default in _TK_DEFAULTS.items():
        st.session_state.setdefault(key, default)
    with st.sidebar:
        _tk_number("Project through (year end)", "end_year", datetime.now().year,
                   _TK_SIM_END_YEAR, 1,
                   "Where the charts stop. The takeoff model's dates, intervals and shares "
                   f"come from scenarios simulated through {_TK_SIM_END_YEAR}, whatever "
                   f"this says; the evidence charts stop by {_RSI_MAX_END_YEAR}.")
    rsi_odds = _tk_render_intro()
    # The headline cards need the evidence's settings first and draw into `top`
    # once computed; the loading bar, sized to the cards (the `stProgress`
    # style), holds their place meanwhile.
    bar = st.empty()
    loading.append(bar)
    _tk_loading(bar, 0)
    top = st.empty()
    _tk_render_jump_bar()
    render_rsi(st.session_state["tk_end_year"])
    st.markdown("---")
    _tk_render_sidebar(_tk_number, coding_fit)
    h = _tk_render_headline(top, rsi_odds, bar)
    if h is None:
        return
    run, params, result, eci, rsi = h["run"], h["params"], h["result"], h["eci"], h["rsi"]
    today, view_end, end_date, horizon = h["today"], h["view_end"], h["end_date"], h["horizon"]
    markers, pace_today = h["markers"], h["pace_today"]
    _tk_render_inside(params, result, today, pace_today)
    _tk_render_moves_pace(result, today, pace_today, view_end, h["medians"])
    _tk_render_research_speeds(result, today, markers, view_end, h["experiment_starts"],
                               h["pace_yield"])
    _tk_render_people(result, today, markers, view_end)
    _tk_render_workforce(result, today, markers, view_end)
    _tk_render_eci(result, today, eci, markers, view_end)
    _tk_render_arrivals(rsi, eci, horizon, today, view_end, end_date)
    _tk_render_china(run, today, view_end, end_date, horizon)
