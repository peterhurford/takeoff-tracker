"""The Lab Acceleration tab (`render_lab_accel`)."""

from datetime import timedelta

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from tracker.captions import _fn_caption, _heading_anchor, _newest, _tab_intro
from tracker.models.eci import _AECI_FINISH_LEAD, _ECI_COMPANIES, _eci_training_finish
from tracker.models.rsi_evidence import _metr_local_slope
from tracker.models.lab_accel import (
    _la_anthropic_internal, _la_pace, _la_rows, _la_us_base, _la_vs_trend,
    _LA_BEND_YEARS, _LA_FROM, _LA_NEAR,
)

# Takeoff's head-to-head section, linked from the lead.
_RACE_HEAD = "Anthropic vs OpenAI on ECI"

_LA_RED, _LA_GREY, _LA_BAR = '#c0392b', '#9a9a9a', '#4472c4'
_LA_INTERNAL_COLOR = '#8c5a2b'
# DeepSeek's ECI blue sits next to Google's on one chart.
_LA_COLOR = {'DeepSeek': '#e377c2'}

_LA_PRO_NOTE = ("OpenAI's Pro models (o3-pro, GPT-5 Pro to 5.5 Pro) are left out: each is a "
                "released model run with more inference compute, so it lifts OpenAI's "
                "frontier for a few months and every later model reads as slow against it. "
                "Gemini's Pro is Google's main tier and stays.")
_LA_START_NOTE = (f"Each lab's series starts at its first model within {_LA_NEAR:.0f} ECI points "
                  "of the best released by then, so catching up from far behind does not "
                  "read as pace (Google's Gemma 7B, 22 behind in Feb 2024, is left out).")


def _la_mo(v):
    return f"{v:+.1f} mo"


def _la_trend_fig(rows):
    """The two-panel chart: each lab's prior trend speed (bar, 80% interval,
    the new-trend rate as a tick) and its latest model against that trend in
    months (dot, the 90% prediction interval as a grey bar)."""
    labs = [r['lab'] for r in rows][::-1]
    tr = [r['trend'] for r in rows][::-1]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.16,
                        column_widths=[0.48, 0.52],
                        subplot_titles=("Trend speed (ECI points a year)",
                                        "Latest model vs. trend (months)"))
    ticks = [f"<b>{lab}</b><br><span style='color:#777'>{t['latest']['name']}</span>"
             for lab, t in zip(labs, tr)]
    fig.add_trace(go.Bar(
        x=[t['rate'] for t in tr], y=ticks, orientation='h', marker_color=_LA_BAR,
        name='prior trend', error_x=dict(type='data', symmetric=False,
                                         array=[t['rate_hi'] - t['rate'] for t in tr],
                                         arrayminus=[t['rate'] - t['rate_lo'] for t in tr],
                                         color='#222', thickness=1.5, width=6),
        hovertemplate=[f"<b>{lab}</b>: {t['rate']:.1f} points a year over {t['n']} earlier "
                       f"frontier models<br>80% interval {t['rate_lo']:.1f}–{t['rate_hi']:.1f}"
                       "<extra></extra>" for lab, t in zip(labs, tr)]), 1, 1)
    fig.add_trace(go.Scatter(
        x=[t['new_rate'] for t in tr], y=ticks, mode='markers', name='if the latest model starts a new trend',
        marker=dict(symbol='line-ns', size=26, line=dict(
            width=4, color=[_LA_RED if t['outside'] else _LA_GREY for t in tr])),
        hovertemplate=[f"<b>{lab}</b>: {t['new_rate']:.1f} points a year if the trend bent "
                       f"{_LA_BEND_YEARS * 12:.0f} months before {t['latest']['name']}"
                       "<extra></extra>" for lab, t in zip(labs, tr)]), 1, 1)
    for tick, t in zip(ticks, tr):
        fig.add_annotation(
            x=1.0, xref='x domain', y=tick, yref='y', xanchor='left', showarrow=False,
            text=(f"<b>{t['rate']:.1f}</b> → " + (f"<b style='color:{_LA_RED}'>{t['new_rate']:.1f}</b>"
                                                  if t['outside'] else
                                                  f"<span style='color:#888'>{t['new_rate']:.1f}</span>")),
            font=dict(size=14))
    fig.add_trace(go.Bar(
        x=[t['months_hi'] - t['months_lo'] for t in tr], base=[t['months_lo'] for t in tr],
        y=ticks, orientation='h', marker_color='rgba(0,0,0,0.10)', name='90% prediction interval',
        hoverinfo='skip'), 1, 2)
    fig.add_trace(go.Scatter(
        x=[t['months'] for t in tr], y=ticks, mode='markers+text', showlegend=False,
        text=[f"<b>{_la_mo(t['months'])}</b>" for t in tr], textposition='middle right',
        textfont=dict(size=14),
        marker=dict(size=[18 if t['outside'] else 14 for t in tr],
                    symbol=['diamond' if t['outside'] else 'circle' for t in tr],
                    color=[_LA_RED if t['outside'] else '#474b5e' for t in tr],
                    line=dict(color='white', width=2)),
        hovertemplate=[f"<b>{t['latest']['name']}</b> (trained ~{t['latest']['date']:%b %Y}): "
                       f"ECI {t['latest']['eci']:.1f}, {t['gap']:+.1f} points off the trend = "
                       f"{_la_mo(t['months'])}<br>A model on trend lands within "
                       f"{t['months_hi']:.1f} months either side 90% of the time"
                       "<extra></extra>" for t in tr]), 1, 2)
    fig.add_vline(x=0, line=dict(color='#bbb', width=1), row=1, col=2)
    span = max(max(abs(t['months_lo']), abs(t['months']) + 2.5) for t in tr)
    fig.update_xaxes(range=[0, max(max(t['rate_hi'], t['new_rate']) for t in tr) * 1.08],
                     gridcolor='rgba(0,0,0,0.08)', row=1, col=1)
    fig.update_xaxes(range=[-span, span + 1.5], zeroline=False, ticksuffix=' mo',
                     gridcolor='rgba(0,0,0,0.08)', row=1, col=2)
    fig.update_yaxes(automargin=True, tickfont=dict(size=13))
    fig.update_layout(height=110 + 78 * len(tr), margin=dict(l=10, r=10, t=40, b=10),
                      barmode='overlay', plot_bgcolor='white', paper_bgcolor='white',
                      font=dict(color='#1a1a2e'), hovermode='closest',
                      legend=dict(orientation='h', y=-0.08, yanchor='top', x=0),
                      hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e'))
    return fig


def _la_pace_fig(rows, internal, us_base):
    """Each lab's smoothed ECI climb over time, the US frontier's 2024-25
    average as the reference line."""
    fig = go.Figure()
    fig.add_hline(y=us_base, line=dict(color='#bbb', width=1, dash='dash'),
                  annotation_text=f"US frontier's 2024–25 average, {us_base:.1f}",
                  annotation_position='bottom right')
    lines = [(r['lab'], r['series'], _LA_COLOR.get(r['lab'], _ECI_COMPANIES[r['lab']]['color']), 'solid')
             for r in rows]
    lines.append(("Anthropic, internal models included", internal, _LA_INTERNAL_COLOR, 'dot'))
    for name, series, color, dash in lines:
        start = series[0]['date'] + timedelta(days=120)
        if series[-1]['date'] <= start:
            continue
        grid = [start + timedelta(days=k) for k in range(0, (series[-1]['date'] - start).days + 1, 14)]
        est = _metr_local_slope([m['date'] for m in series], [m['eci'] for m in series], grid)
        fig.add_trace(go.Scatter(
            x=grid, y=[m for m, _ in est], mode='lines', name=name,
            line=dict(color=color, width=2.5 if 'internal' in name else 2, dash=dash),
            hovertemplate=f"{name}<br>%{{x|%b %Y}}: %{{y:.1f}} ECI points a year<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=50, r=20, t=10, b=10),
                      yaxis=dict(title='ECI points a year', rangemode='tozero',
                                 gridcolor='rgba(0,0,0,0.08)'),
                      xaxis=dict(title='Training finish (est.)', gridcolor='rgba(0,0,0,0.08)'),
                      plot_bgcolor='white', paper_bgcolor='white', font=dict(color='#1a1a2e'),
                      legend=dict(orientation='h', y=-0.18, yanchor='top', x=0),
                      hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e'))
    return fig


def render_lab_accel():
    rows = _la_rows()
    # Only Anthropic's models (METR's estimates) and OpenAI's (its internal
    # deployment dates) carry their own training-finish dates; every other model's is its release
    # less one assumed lag, so those labs' gaps are the same at release. The release reading rides along as a check.
    at_release = {r['lab']: r['trend'] for r in _la_rows(trained=False)}
    internal = _la_anthropic_internal()
    us_base = _la_us_base()
    lead, out = rows[0], [r for r in rows if r['trend']['outside']]
    named = ", ".join(f"{r['lab']} ({_la_mo(r['trend']['months'])})" for r in out)
    ip, it = _la_pace(internal), _la_vs_trend(internal)
    _tab_intro(
        "Lab Acceleration",
        "**Is any lab pulling ahead of its own trend?** Each lab's latest frontier model "
        "against a line through its earlier ones on Epoch's ECI: "
        + (f"**{len(out)} of {len(rows)}** sit outside the range a model on trend lands in, "
           f"{named}."
           if out else f"none of {len(rows)} sit outside the range a model on trend lands in.")
        + " Which lab leads the other, in months to match: Takeoff's [Anthropic vs OpenAI on "
          f"ECI](?tab=takeoff&to={_heading_anchor(_RACE_HEAD)}).",
        through=[("Epoch's ECI", _newest([r['series'][-1]['released'] for r in rows]))])
    c1, c2, c3 = st.columns(3)
    c1.metric("Furthest ahead of trend", f"{lead['lab']} {_la_mo(lead['trend']['months'])}",
              help=f"{lead['trend']['latest']['name']}: {lead['trend']['gap']:+.1f} ECI points "
                   f"above the line through {lead['lab']}'s {lead['trend']['n']} earlier "
                   f"frontier models, read in months at that line's "
                   f"{lead['trend']['rate']:.1f} points a year. Dated at release instead, "
                   f"{_la_mo(at_release[lead['lab']]['months'])} (±"
                   f"{at_release[lead['lab']]['months_hi']:.1f}): only Anthropic's and "
                   "OpenAI's models have their own dates, so only those two labs' readings move.")
    c2.metric("Outside the 90% range", f"{len(out)} of {len(rows)} labs",
              help="A lab whose latest model is further off its line than a model on trend "
                   "lands 90% of the time: evidence the trend has changed, not proof.")
    c3.metric("Anthropic with internal models", f"{_la_mo(it['months'])} · {ip['ratio']:.2f}×",
              help=f"Its newest internal model ({internal[-1]['name']}) against the line through "
                   f"Anthropic's earlier models, internal ones included; and its climb now, "
                   f"{ip['now']:.1f} points a year, over its own 2024–25 average "
                   f"({ip['base']:.1f}). Internal models' ECI is projected from Anthropic's "
                   "AECI, not measured.")

    st.subheader("Latest frontier model vs. prior trend")
    st.plotly_chart(_la_trend_fig(rows), width='stretch', theme=None)
    _fn_caption(
        f"A straight line through each lab's frontier models since {_LA_FROM:%Y}, the latest "
        "left out, models dated at estimated training finish. OpenAI's Pro models are left out.",
        ("the latest left out",
         f"The tick is the rate if the latest model starts a new trend: the line that bends off "
         f"the old one {_LA_BEND_YEARS * 12:.0f} months before it and passes through it (prior "
         "rate + gap ÷ 1 year). Red: outside the 90% prediction interval, so the gap is "
         "unlikely on the old trend; grey: inside it. The bar's whisker is the trend's 80% "
         "interval. " + _LA_START_NOTE),
        ("estimated training finish",
         "Anthropic's from METR (Fable 5.2 finished "
         f"~{_eci_training_finish()['Claude Fable 5.2']:%b %d} and shipped Nov 9); OpenAI's "
         f"from its internal deployment dates, both ~{_AECI_FINISH_LEAD.days} days before first "
         "internal use; every other model's is release less "
         "one assumed lag, so a lab that also held a model back would not show it. At release "
         "dates OpenAI reads "
         f"{_la_mo(at_release['OpenAI']['months'])} (±{at_release['OpenAI']['months_hi']:.1f}), "
         "Anthropic "
         f"{_la_mo(at_release['Anthropic']['months'])} (±{at_release['Anthropic']['months_hi']:.1f}) "
         "and no other lab moves."),
        ("OpenAI's Pro models are left out", _LA_PRO_NOTE))
    st.table([{"Lab": r['lab'], "Latest model": r['trend']['latest']['name'],
               "Trained (est.)": f"{r['trend']['latest']['date']:%b %d, %Y}",
               "Earlier models": r['trend']['n'],
               "Trend, points a year": f"{r['trend']['rate']:.1f}",
               "Gap, points": f"{r['trend']['gap']:+.1f}",
               "Gap, months": _la_mo(r['trend']['months']),
               "90% range, months": f"±{r['trend']['months_hi']:.1f}",
               "New-trend rate": f"{r['trend']['new_rate']:.1f}"} for r in rows])

    st.subheader("How fast each lab climbs")
    st.plotly_chart(_la_pace_fig(rows, internal, us_base), width='stretch', theme=None)
    _fn_caption(
        "Each lab's ECI climb, smoothed over ~6 months, against the US frontier's 2024–25 "
        "average that Takeoff's research pace is a multiple of.",
        ("smoothed over ~6 months",
         "Gaussian-kernel local-linear slope, as Takeoff's *Research pace so far*. A lab "
         "with few models swings more: the line between two releases is one slope."))
    table = [{"Lab": r['lab'], "2024–25 average": f"{r['pace']['base']:.1f}",
              "Now": f"{r['pace']['now']:.1f}",
              "Now ÷ own average": f"{r['pace']['ratio']:.2f}×",
              "Now ÷ US average": f"{r['pace']['now'] / us_base:.2f}×"}
             for r in rows if r['pace']]
    table.append({"Lab": "Anthropic, internal models included",
                  "2024–25 average": f"{ip['base']:.1f}", "Now": f"{ip['now']:.1f}",
                  "Now ÷ own average": f"{ip['ratio']:.2f}×",
                  "Now ÷ US average": f"{ip['now'] / us_base:.2f}×"})
    _fn_caption("ECI points a year: each lab's 2024–25 average and its climb at its latest "
                "model.",
                ("2024–25 average",
                 "A straight line through the lab's frontier models trained before 2026. A "
                 "lab that was catching up then (SpaceXSI, from Grok-2) has a fast average and "
                 "reads slow now; the US-average column sets every lab against one line. "
                 "Labs with under three models before 2026 have no average."))
    st.table(table)
