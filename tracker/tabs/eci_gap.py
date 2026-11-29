"""ECI tab: how far behind the reference entity each company is, now and over time."""

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker.fmt import _pc_span
from tracker.stats import fit_line
from tracker.captions import _fn_caption
from tracker.today_forward import _add_today_vline
from tracker.models.eci import (
    _ECI_COMPANIES, _ECI_COUNTRY_ENTITIES, _eci_entity_data, _eci_entity_models,
    _eci_entity_short, _ECI_FRONTIER_LABEL, _ECI_NONE_LABEL, _eci_yearly_gain_range,
)


_ECG_COLORS = {n: c["color"] for n, c in _ECI_COMPANIES.items()}
_ECG_COUNTRY = {n: c["country"] for n, c in _ECI_COMPANIES.items()}

_ECG_FLAG = {"US": "\U0001f1fa\U0001f1f8", "CN": "\U0001f1e8\U0001f1f3", "FR": "\U0001f1eb\U0001f1f7"}

_ECI_MONTH_S = 30.44 * 86400


def _ecg_frontier_date_at_score(frontier_pts, target_score):
    """Interpolate: when did the overall frontier first reach target_score?
    frontier_pts: list of (datetime, score) sorted by date, scores monotonically increasing.
    Returns datetime or None if target exceeds current frontier.
    """
    if not frontier_pts:
        return None
    if target_score <= frontier_pts[0][1]:
        return frontier_pts[0][0]
    if target_score > frontier_pts[-1][1]:
        return None
    for i in range(1, len(frontier_pts)):
        d0, s0 = frontier_pts[i - 1]
        d1, s1 = frontier_pts[i]
        if s0 <= target_score <= s1:
            if s1 == s0:
                return d0
            frac = (target_score - s0) / (s1 - s0)
            delta = (d1 - d0).total_seconds() * frac
            return d0 + timedelta(seconds=delta)
    return None


def _ecg_frontier_score_at_date(frontier_pts, target_date):
    """Step function: what was the frontier score at target_date?
    frontier_pts: list of (datetime, score) sorted by date, scores monotonically increasing.
    Returns the score of the most recent frontier-setter on or before target_date.
    """
    if not frontier_pts:
        return None
    score = None
    for d, s in frontier_pts:
        if d <= target_date:
            score = s
        else:
            break
    if score is None:
        return frontier_pts[0][1]
    return score


def _eci_months_since_passed(ref_fr, score, at):
    """Months behind at `at`: since the reference first released a model scoring
    above `score`, 0 if it had not by then. One definition for every gap view:
    an actual release, never a level interpolated between two, and a lab at
    the reference's best reads 0 however old its model."""
    first = next((r for r in ref_fr if r['eci_score'] > score), None)
    if first is None or first['date'] > at:
        return 0.0
    return (at - first['date']).total_seconds() / _ECI_MONTH_S


def _eci_gap_history(ref_fr, subj_fr):
    """Each of the subject's frontier models, with its months behind the
    reference at release (`_eci_months_since_passed`)."""
    ref_pts = [(m['date'], m['eci_score']) for m in ref_fr]
    out = []
    for m in subj_fr:
        ref_score = _ecg_frontier_score_at_date(ref_pts, m['date'])
        gap = _eci_months_since_passed(ref_fr, m['eci_score'], m['date'])
        out.append({
            'date': m['date'], 'score': m['eci_score'], 'name': m['display_name'],
            'gap_months': max(0.0, gap), 'ref_score': ref_score,
        })
    return out


def _eci_trend_rate(trend_fr):
    """The OLS slope through `trend_fr` (the projection's overlay), ECI a month."""
    base = trend_fr[0]['date']
    _, slope = fit_line(np.array([(m['date'] - base).days for m in trend_fr], dtype=float),
                        np.array([m['eci_score'] for m in trend_fr]))
    return slope * _ECI_MONTH_S / 86400


def _eci_ref_rate(label, since=None):
    """The reference's ECI a month as its own default projection's median: the
    fit, held inside its rate CI. The subject's band is centred the same way, so
    A against B and B against A drift in opposite directions. With `since` (a
    piecewise fit's last breakpoint), the fit through its frontier from then on."""
    fr = _eci_entity_data(label)[1]
    seg = [m for m in fr if since is not None and m['date'] >= since]
    if len(seg) >= 2:
        return _eci_trend_rate(seg)
    rate = _eci_trend_rate(fr)
    gains = _eci_yearly_gain_range(fr)
    if gains is None:
        return rate
    per_month = _ECI_MONTH_S / (365.25 * 86400)
    return float(min(max(rate, gains[0] * per_month), gains[1] * per_month))


def _eci_gap_now(ref_fr, hist, today):
    """The subject's latest frontier model against the reference's best today:
    level (at or above it), the ECI points between them, and its months behind
    today (`_eci_months_since_passed`), the chart's measured line at today."""
    latest, ref_best = hist[-1], ref_fr[-1]['eci_score']
    eci_gap = max(0.0, ref_best - latest['score'])
    return {**latest, 'level': eci_gap == 0, 'eci_gap': eci_gap,
            'gap_now': _eci_months_since_passed(ref_fr, latest['score'], today),
            'age': max(0.0, (today - latest['date']).total_seconds() / _ECI_MONTH_S)}


def _eci_projected_gap(gap0, rate, dates, paths):
    """Months each sampled path trails the reference at each date (negative =
    ahead), from `gap0` at `dates[0]`: a month passes, and the path's ECI gain
    since then counts back at the reference's trend `rate` (ECI a month). NaN
    where the trend is flat."""
    paths = np.asarray(paths, dtype=float)
    if rate <= 0:
        return np.full_like(paths, np.nan)
    at = np.array([(d - dates[0]).total_seconds() for d in dates]) / _ECI_MONTH_S
    return gap0 + at[None, :] - (paths - paths[:, :1]) / rate


def _eci_gap_frontier(label):
    """An entity's full-window frontier, one model per release date."""
    return [m for m in _eci_entity_models(label, full_window=True) if m['is_frontier']]


def _eci_ref_name(entity_a):
    """The reference as the gap views name it: 'US best', never bare 'US', which
    would read as excluding the US labs measured against it."""
    return "the frontier" if entity_a == _ECI_FRONTIER_LABEL else entity_a


def _eci_level_word(entity_a, org):
    """A lab at the reference's best: inside the reference it is the reference."""
    if entity_a == _ECI_FRONTIER_LABEL:
        return "At frontier"
    if _ECG_COUNTRY.get(org) == _eci_country_code(entity_a) or org == entity_a:
        return f"At {entity_a}"
    return "Level or ahead"


def _eci_country_code(label):
    """'US best' → 'US', in `_ECG_COUNTRY`'s codes; None for anything else."""
    return {"United States of America": "US", "China": "CN"}.get(
        (_ECI_COUNTRY_ENTITIES.get(label) or {}).get('country'))


def _fmt_gap_mo(months):
    return "<1 mo" if months < 0.5 else _pc_span(months, 0)


def _eci_rate_phrase(ref, since):
    """How a caption names the months-behind rate: the projection's median, or
    on a piecewise fit its trend since the last breakpoint."""
    return (f"{ref}'s trend since {since:%b %Y}, the piecewise fit's last segment"
            if since is not None else f"the median rate of {ref}'s own projection")


def _render_eci_leaderboard(entity_a, entity_b):
    """Every lab's best model, and how far it trails the reference entity."""
    ref_fr = _eci_gap_frontier(entity_a)
    if not ref_fr:
        return
    ref = _eci_ref_name(entity_a)
    today = datetime.now()
    best = ref_fr[-1]
    st.subheader("Where each lab stands")
    st.markdown(f"Measured against **{entity_a}**: ECI **{best['eci_score']:.1f}** "
                f"({best['display_name']}, {best['date']:%b %d, %Y}).")
    rows = []
    for org in _ECI_COMPANIES:
        subj_fr = _eci_gap_frontier(org)
        if subj_fr:
            hist = _eci_gap_history(ref_fr, subj_fr)
            rows.append((org, hist[-1], _eci_gap_now(ref_fr, hist, today)))
    rows.sort(key=lambda r: r[2]['score'], reverse=True)
    # A country under Compare to bolds its labs.
    b_cc = _eci_country_code(entity_b)
    md = [f"| Company | Best model | ECI | Released | Age | Behind {ref} at release "
          f"| Gap to {ref} now |", "|---|---|---|---|---|---|---|"]
    for org, at_release, now in rows:
        b = "**" if org == entity_b or _ECG_COUNTRY.get(org) == b_cc else ""
        level = _eci_level_word(entity_a, org)
        cells = [
            f"{_ECG_FLAG.get(_ECG_COUNTRY.get(org, ''), '')} {org}", now['name'],
            f"{now['score']:.1f}", f"{now['date']:%b %Y}", _pc_span(now['age']),
            level if at_release['gap_months'] < 0.1 else _fmt_gap_mo(at_release['gap_months']),
            level if now['level'] else f"{_fmt_gap_mo(now['gap_now'])} ({now['eci_gap']:.1f} ECI)",
        ]
        md.append("| " + " | ".join(f"{b}{c}{b}" for c in cells) + " |")
    st.markdown("\n".join(md))
    _fn_caption(
        f"Each lab's best model against {ref}: how far behind at release, and "
        "the gap now. ECI data from Epoch AI.",
        ("behind at release", f"How long before the release {ref} first released a "
                              "model scoring above it."),
        ("the gap now", f"How long ago {ref} first released a model scoring above "
                        "the lab's best, the measure the release column takes at "
                        "release, so it grows a month a month until the lab ships "
                        f"or {ref} stops climbing; in brackets the ECI points "
                        f"between the lab's best and {ref}'s best."),
        ("best model", "Frontier models are one per release date, the best scoring, "
                       "from Epoch's full catalogue. Pick a lab under Compare to "
                       "for its history below."))


def _render_eci_gap_history(entity_a, entity_b, proj=None, since=None):
    """The subject's months behind the reference at each of its frontier
    releases, then projected off the subject's sampled paths `proj` (dates,
    paths), which start at its latest release (`_eci_projected_gap`)."""
    if entity_b in (_ECI_NONE_LABEL, entity_a):
        st.info("Pick an entity under *Compare to* to chart how far it has trailed "
                f"{entity_a} over time.")
        return
    ref_fr, subj_fr = _eci_gap_frontier(entity_a), _eci_gap_frontier(entity_b)
    if not ref_fr or not subj_fr:
        return
    a, b = _eci_ref_name(entity_a), _eci_entity_short(entity_b)
    today = datetime.now()
    rate = _eci_ref_rate(entity_a, since)
    pts = _eci_gap_history(ref_fr, subj_fr)
    now = _eci_gap_now(ref_fr, pts, today)
    ref_pts = [(m['date'], m['eci_score']) for m in ref_fr]
    color = _ECG_COLORS.get(entity_b, '#c0392b')

    st.subheader(f"{entity_b}: months behind {entity_a}")
    if now['level']:
        desc = f"Currently **level with or ahead of {a}**."
    else:
        at_rel = ("Level with" if pts[-1]['gap_months'] < 0.5
                  else f"**{pts[-1]['gap_months']:.1f}mo behind**")
        desc = (f"{at_rel} {a} at release; now **{now['gap_now']:.1f}mo behind**, "
                f"**{now['eci_gap']:.1f} ECI** under its best model "
                f"({ref_pts[-1][1]:.1f}).")
    st.markdown(f"Best model: **{now['name']}** (ECI {now['score']:.1f}, "
                f"{now['date']:%b %Y}). {desc}")

    def _hover(name, d, score, ref_score, gap):
        s = f"{name}<br>{d:%b %Y}<br>{b} ECI: {score:.1f}"
        if ref_score is not None:
            s += f"<br>{a[:1].upper() + a[1:]} ECI: {ref_score:.1f}<br>ECI gap: {ref_score - score:+.1f}"
        return s + f"<br>Time behind: {gap:.1f}mo"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[p['date'] for p in pts], y=[p['gap_months'] for p in pts],
        mode='lines+markers+text',
        marker=dict(color=color, size=10, line=dict(color='white', width=1.5)),
        line=dict(color=color, width=3),
        text=[p['name'] for p in pts], textposition='top center',
        textfont=dict(size=9, color=color),
        hovertext=[_hover(p['name'], p['date'], p['score'], p['ref_score'],
                          p['gap_months']) for p in pts],
        hoverinfo='text', showlegend=False,
    ))
    y_lo, y_hi = [], []
    # Measured from the latest release to today: no newer release, so the gap
    # grows a month a month once the reference has passed it; it ends on the
    # headline's figure, where the projection takes over.
    start = pts[-1]['date']
    if today > start:
        mdates = [start + timedelta(days=d) for d in range(0, (today - start).days, 7)]
        mdates.append(today)
        fig.add_trace(go.Scatter(
            x=mdates, y=[_eci_months_since_passed(ref_fr, pts[-1]['score'], d)
                         for d in mdates],
            mode='lines', line=dict(color=color, width=2), name="Since its latest release",
            hoverinfo='skip', showlegend=False,
        ))
    if proj is not None:
        dates, paths = proj
        k0 = next((i for i, d in enumerate(dates) if d >= today), len(dates))
        keep = list(range(k0, len(dates), 7))
        if keep:
            fdates = [dates[i] for i in keep]
            gap = _eci_projected_gap(now['gap_now'], rate, fdates,
                                     np.asarray(paths)[:, keep])
            q10, q25, q50, q75, q90 = np.nanpercentile(gap, [10, 25, 50, 75, 90], axis=0)
            rgb = tuple(int(color.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4))
            for lo, hi, alpha, name in ((q10, q90, 0.12, "80% CI"),
                                        (q25, q75, 0.25, "50% CI")):
                fig.add_trace(go.Scatter(
                    x=fdates + fdates[::-1], y=list(hi) + list(lo[::-1]),
                    fill='toself', fillcolor=f"rgba{rgb + (alpha,)}", line=dict(width=0),
                    name=name, hoverinfo='skip', showlegend=True,
                ))

            def _mo(g):
                return f"{g:.1f}mo behind" if g >= 0 else f"{-g:.1f}mo ahead"
            fig.add_trace(go.Scatter(
                x=fdates, y=q50, mode='lines', name="Projected median",
                line=dict(color=color, width=2, dash='dot'),
                hovertext=[f"{d:%b %Y}<br>Median: {_mo(m)}<br>80% CI: {_mo(l)} to {_mo(h)}"
                           for d, m, l, h in zip(fdates, q50, q10, q90)],
                hoverinfo='text',
            ))
            y_lo, y_hi = [float(np.nanmin(q10))], [float(np.nanmax(q90))]
    fig.add_hline(y=0, line=dict(color='black', width=1.5, dash='dot'))
    _add_today_vline(fig)
    y_max = max([p['gap_months'] for p in pts] + [1.0] + y_hi)
    y_min = min([-0.5] + [v * 1.15 for v in y_lo])
    fig.update_layout(
        height=400, plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=50, r=50, t=10, b=40), font=dict(color='#222222'),
        xaxis=dict(gridcolor='rgba(0,0,0,0.15)', tickfont=dict(color='#222222')),
        yaxis=dict(title_text=f"Months behind {a}", gridcolor='rgba(0,0,0,0.15)',
                   range=[y_min, y_max * 1.15], tickfont=dict(color='#222222'),
                   title_font=dict(color='#222222')),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
    )
    st.plotly_chart(fig, width="stretch")
    _fn_caption(
        f"Each point is one of {b}'s frontier releases, the line from the latest "
        f"runs to today, and the band is {b}'s projection above, from today.",
        ("frontier releases", f"How long before the release {a} first released a "
                              "model scoring above it, zero if it had not. "
                              "An actual release: interpolating between two sparse "
                              "ones credits a level never shipped. The headline and "
                              "the table below use the same measure."),
        ("the band", f"Each sampled {b} path, weekly from today's gap: "
                     f"every month adds a month, and the path's ECI gain since "
                     f"today takes one off per {rate:.2f} points, "
                     f"{_eci_rate_phrase(a, since)}, which carries no uncertainty here, so the band "
                     f"is {b}'s spread in pace alone. Below zero is ahead."))
