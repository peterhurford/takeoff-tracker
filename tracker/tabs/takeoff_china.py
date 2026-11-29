"""China's takeoff figures."""

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go

from tracker.today_forward import _gap_hover
from tracker.ship_lag import _ship_lag
from tracker.models.takeoff import _TK_ECI_VIEW_PAST_ULTRA, _TK_ULTRA_COLOR
from tracker.models.takeoff_china import _CN_TK_CN, _CN_TK_US


def _cn_tk_band(fig, x, q, side, name, rank, dash=None):
    """A median line over its middle-80% band, legend-ranked from `rank`."""
    fig.add_trace(go.Scatter(x=x, y=q[0], mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False, legendgroup=name))
    fig.add_trace(go.Scatter(x=x, y=q[2], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=side["band"], name=f"{name}: middle 80%",
                             hoverinfo="skip", legendrank=rank + 1))
    return go.Scatter(x=x, y=q[1], mode="lines", line=dict(color=side["line"], width=2.5,
                                                           dash=dash),
                      name=f"{name}: projected (median)", legendrank=rank)


def _cn_tk_fig(cn, today, view_end, ultra, eci=None):
    """China's projected ECI against the US's (median, middle 80% each, both
    trained), with each side's measured frontier since 2024 joined to where
    its projection starts today: the US's trained (`eci['trained']`, internal
    models in) and released, China's releases at their estimated training
    finish (`_ship_lag('cn')` earlier)."""
    years = cn["years"]
    keep = years <= (view_end - today).days / 365.25 + 1 / 12
    x = [today + timedelta(days=float(y) * 365.25) for y in years[keep]]
    since = datetime(2024, 1, 1)
    fig = go.Figure()
    for name, paths, side, rank in (("US", cn["us_paths"], _CN_TK_US, 10),
                                    ("China", cn["paths"], _CN_TK_CN, 20)):
        q = np.quantile(paths[:, keep], [.1, .5, .9], axis=0)
        tr = _cn_tk_band(fig, x, q, side, name, rank)
        tr.hoverinfo = "skip"
        fig.add_trace(tr)
    if eci is not None:
        tr = [m for m in eci.get("trained", []) if m['date'] >= since]
        if tr:
            fig.add_trace(go.Scatter(
                x=[m['date'] for m in tr], y=[m['eci_score'] for m in tr],
                mode="lines+markers", name="US trained (internal models in)",
                line=dict(color=_CN_TK_US["dark"], width=1.5, shape="hv"),
                marker=dict(color=_CN_TK_US["dark"], size=6, line=dict(color="white", width=1)),
                text=[m['name'] for m in tr], legendrank=12,
                hovertemplate="<b>%{text}</b> \u00b7 ECI %{y:.0f}<br>trained %{x|%b %Y}<extra></extra>"))
            # Carried on pace from the last trained model to the projection's start.
            fig.add_trace(go.Scatter(
                x=[tr[-1]['date'], today], y=[tr[-1]['eci_score'], eci["now"]],
                mode="lines", line=dict(color=_CN_TK_US["line"], width=1.5, dash="dot"),
                showlegend=False, hoverinfo="skip"))
        rel = [m for m in eci["frontier"] if m['date'] >= since]
        fig.add_trace(go.Scatter(
            x=[m['date'] for m in rel], y=[m['eci_score'] for m in rel],
            mode="lines+markers", name="US releases",
            line=dict(color=_CN_TK_US["light"], width=1.2, shape="hv"),
            marker=dict(color=_CN_TK_US["light"], size=5), text=[m['name'] for m in rel],
            legendrank=13,
            hovertemplate="<b>%{text}</b> \u00b7 ECI %{y:.0f}<br>released %{x|%b %Y}<extra></extra>"))
    # China's releases at their estimated training finish, release less its
    # trained-to-release lag, so both sides' lines are trained models.
    off_cn = timedelta(days=_ship_lag('cn'))
    past = [(d - off_cn, s, n, d) for d, s, n, *_ in cn["cal"]["cn_fr"] if d - off_cn >= since]
    fig.add_trace(go.Scatter(
        x=[r[0] for r in past], y=[r[1] for r in past], mode="lines+markers",
        name="China trained (releases less lag)",
        line=dict(color=_CN_TK_CN["line"], width=1.5, shape="hv"),
        marker=dict(color=_CN_TK_CN["line"], size=6, line=dict(color="white", width=1)),
        text=[f"<b>{r[2]}</b> \u00b7 ECI {r[1]:.0f}<br>released {r[3]:%b %Y}" for r in past],
        legendrank=22, hovertemplate="%{text}<extra></extra>"))
    lvl = np.quantile(cn["level"], [.1, .5, .9])
    if past:
        fig.add_trace(go.Scatter(
            x=[past[-1][0], today], y=[past[-1][1], lvl[1]], mode="lines",
            line=dict(color=_CN_TK_CN["line"], width=1.5, dash="dot"),
            showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[today], y=[lvl[1]], mode="markers",
        name="China today (trained, the model's start)", legendrank=23,
        marker=dict(color=_CN_TK_CN["line"], symbol="diamond", size=10,
                    line=dict(color="white", width=1)),
        error_y=dict(type="data", symmetric=False, array=[lvl[2] - lvl[1]],
                     arrayminus=[lvl[1] - lvl[0]], color=_CN_TK_CN["line"]),
        hovertemplate=f"China's trained frontier today: {lvl[1]:.1f} "
                      f"(80% {lvl[0]:.1f}–{lvl[2]:.1f})<extra></extra>"))
    fig.add_vline(x=today, line_color="#999", line_width=1)
    fig.add_hline(y=ultra, line_dash="dash", line_color=_TK_ULTRA_COLOR, line_width=1,
                  annotation_text=f"Ultraintelligence: ECI {ultra:g}",
                  annotation_position="top left", annotation_font_color=_TK_ULTRA_COLOR)
    fig.update_layout(
        height=440, margin=dict(l=55, r=20, t=30, b=40),
        xaxis=dict(range=[past[0][0] if past else x[0], x[-1]]),
        yaxis=dict(title="ECI (Epoch Capabilities Index)",
                   range=[min(r[1] for r in past) - 10 if past else 120,
                          ultra + _TK_ECI_VIEW_PAST_ULTRA]),
        legend=dict(orientation="h", y=-0.12, traceorder="normal"),
        hovermode="closest")
    return _gap_hover(fig, ["US trained (internal models in)", "US: projected (median)"],
                      ["China trained (releases less lag)", "China: projected (median)"],
                      ("US ahead by {gap} ECI", "China ahead by {gap} ECI"),
                      ("{gap} behind", "{gap} ahead"), names=("US", "China"))


def _cn_tk_pace_fig(pace, today):
    """The quarterly pace chart: measured lines to today, each side's
    projected median and middle 80% after, joined at the last quarter end."""
    qs = pace["quarters"]
    last = max(i for i, t in enumerate(qs) if t <= today)
    lbl = [f"Q{(t.month - 1) // 3 + 1} {t.year}" for t in qs]
    fig = go.Figure()
    for name, meas, q, side, rank in (("US", pace["us"], pace["us_q"], _CN_TK_US, 10),
                                      ("China", pace["cn"], pace["cn_q"], _CN_TK_CN, 20)):
        # The projection starts at the last measured quarter so the lines join.
        qq = q.copy()
        qq[:, last] = meas[last]
        sel = [i for i in range(len(qs)) if i >= last and np.isfinite(qq[1, i])]
        tr = _cn_tk_band(fig, [qs[i] for i in sel], qq[:, sel], side, name, rank, dash="dash")
        tr.text = [lbl[i] for i in sel]
        tr.hovertemplate = "%{text}: %{y:.1f} ECI/yr<extra>" + name + ", median</extra>"
        fig.add_trace(tr)
        m = [i for i in range(len(qs)) if np.isfinite(meas[i])]
        fig.add_trace(go.Scatter(
            x=[qs[i] for i in m], y=[meas[i] for i in m], mode="lines+markers",
            name=f"{name} {'trained' if name == 'US' else 'releases'} (measured)",
            line=dict(color=side.get("dark", side["line"]), width=1.8),
            marker=dict(color=side.get("dark", side["line"]), size=6,
                        line=dict(color="white", width=1)),
            text=[lbl[i] for i in m], legendrank=rank + 2,
            hovertemplate="%{text}: %{y:.1f} ECI/yr<extra>" + name + "</extra>"))
        if name == "US":
            r = [i for i in range(len(qs)) if np.isfinite(pace["us_rel"][i])]
            fig.add_trace(go.Scatter(
                x=[qs[i] for i in r], y=[pace["us_rel"][i] for i in r], mode="lines",
                name="US releases (measured)", legendrank=rank + 3,
                line=dict(color=_CN_TK_US["light"], width=1.2),
                text=[lbl[i] for i in r],
                hovertemplate="%{text}: %{y:.1f} ECI/yr<extra>US releases</extra>"))
    fig.add_vline(x=today, line_color="#999", line_width=1)
    fig.update_layout(
        height=380, margin=dict(l=55, r=20, t=20, b=40),
        yaxis=dict(title="ECI gained in the prior year (log scale)", type="log",
                   tickvals=[5, 10, 20, 50, 100, 200, 500],
                   range=[np.log10(5), np.log10(max(
                       300, np.nanmax(np.r_[pace["us_q"][2], pace["cn_q"][2]]) * 1.1))]),
        xaxis=dict(range=[qs[0] - timedelta(days=20), qs[-1] + timedelta(days=20)]),
        legend=dict(orientation="h", y=-0.14, traceorder="normal"),
        hovermode="closest")
    return fig
