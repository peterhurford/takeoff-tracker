"""The Release Lag tab (`render_release_lag`)."""

from datetime import datetime, timedelta

import plotly.graph_objects as go
import streamlit as st

from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.today_forward import _gap_hover
from tracker.ship_lag import _ship_lag
from tracker.models.eci import (
    _eci_entity_models, _eci_snapshot_lag_days, _rl_lead_rows, _rl_leads, _rl_median,
    _rl_release_rows,
)
from tracker.tabs.eci import _ECI_INTERNAL_RGB

_RL_LABS = ("Anthropic", "OpenAI")
_RL_VIEWS = {"Any US lab": "US best", "Anthropic": "Anthropic", "OpenAI": "OpenAI"}
_RL_INDEX = {"Anthropic": "AECI", "OpenAI": "OECI"}
_RL_TRAINED = "Trained (known internal models included), at training finish"
_RL_RELEASED = "Released, at release"
_RL_SINCE = datetime(2025, 1, 1)


def _day(d):
    return f"{d:%b %d, %Y}"


def _rl_name(r):
    return r['epoch_model'] + (f" (internally {r['internal_name']})" if r['internal_name'] else "")


def _rl_frontier_fig(entity, today):
    """`entity`'s trained frontier over its released one, since `_RL_SINCE`."""
    fig = go.Figure()
    for trained, name, color in ((True, _RL_TRAINED, '#1F77B4'), (False, _RL_RELEASED, '#D62728')):
        ms = [m for m in _eci_entity_models(entity, full_window=True, internal=trained,
                                            trained=trained)
              if m['is_frontier'] and m['date'] >= _RL_SINCE]
        text = [f"<b>{m['display_name']}</b> · ECI {m['eci_score']:.0f}"
                + (f"<br>trained {m['date']:%b %Y}"
                   + ("" if m.get('internal') else f" · released {m['released']:%b %Y}")
                   if trained else f"<br>released {m['date']:%b %Y}") for m in ms]
        fig.add_trace(go.Scatter(
            x=[m['date'] for m in ms] + [today],
            y=[m['eci_score'] for m in ms] + [ms[-1]['eci_score']],
            mode='lines+markers', line=dict(shape='hv', color=color, width=2),
            marker=dict(size=[12 if m.get('internal') else 8 for m in ms] + [0], color=color,
                        line=dict(color='white', width=1.5),
                        symbol=['diamond' if m.get('internal') else 'circle' for m in ms]
                        + ['circle']),
            name=name, hoverinfo='text', text=text + [""]))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title="ECI", hovermode='closest',
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0))
    return _gap_hover(fig, [_RL_TRAINED], [_RL_RELEASED],
                      ("Trained leads released by {gap} ECI",
                       "Released leads trained by {gap} ECI"),
                      names=("trained", "released"))


def _rl_wait_fig(rows):
    """Days from first internal use to release, by release date and lab; the
    longest waits named."""
    named = {r['epoch_model'] for r in sorted(rows, key=lambda r: -r['days_use'])[:5]}
    fig = go.Figure()
    for lab in _RL_LABS:
        rs = [r for r in rows if r['lab'] == lab]
        fig.add_trace(go.Scatter(
            x=[r['released'] for r in rs], y=[r['days_use'] for r in rs],
            mode='markers+text', name=lab, cliponaxis=False, textposition='top center', textfont=dict(size=11),
            marker=dict(size=10, color=_ECI_INTERNAL_RGB[lab][0],
                        line=dict(color='white', width=1.5)),
            text=[r['epoch_model'].removeprefix("Claude ") if r['epoch_model'] in named else ""
                  for r in rs],
            hoverinfo='text',
            hovertext=[f"<b>{_rl_name(r)}</b><br>{r['days_use']} days: internal use "
                       f"{_day(r['available'])}, released {_day(r['released'])}" for r in rs]))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), hovermode='closest',
                      yaxis=dict(title="Days, first internal use to release", rangemode='tozero'),
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0))
    return fig


def _rl_match_text(v):
    if v['state'] == 'open':
        return "no release yet"
    if v['state'] == 'behind':
        return f"{v['model']} ({v['eci']:.1f}) was already out"
    return f"{v['model']} ({v['eci']:.1f})" + (", the same model" if v['same'] else "")


def _rl_map_fig(rows, key, today):
    """One line per internal model: training finish (dotted, estimated), first
    internal use (diamond), and the release it maps to under `key` (circle)."""
    fig = go.Figure()
    names = [f"{r['model']} ({r['eci']:.1f})" for r in rows]
    for lab in _RL_LABS:
        color = _ECI_INTERNAL_RGB[lab][0]
        rs = [(n, r, r[key]) for n, r in zip(names, rows) if r['lab'] == lab]
        if not rs:
            continue
        for start, stop, dash in (('trained', 'available', 'dot'), ('available', None, 'solid')):
            x, y = [], []
            for n, r, v in rs:
                if v['state'] != 'behind':
                    x += [r[start], r[stop] if stop else v['released'] or today, None]
                    y += [n, n, None]
            fig.add_trace(go.Scatter(x=x, y=y, mode='lines', hoverinfo='skip', showlegend=False,
                                     line=dict(color=color, width=2.5, dash=dash)))
        fig.add_trace(go.Scatter(
            x=[r['available'] for _, r, _ in rs], y=[n for n, _, _ in rs], name=lab,
            mode='markers', hoverinfo='text',
            marker=dict(size=12, symbol='diamond', color=color, line=dict(color='white', width=1.5)),
            hovertext=[f"<b>{r['model']}</b> · ECI {r['eci']:.1f}<br>first internal use "
                       f"{_day(r['available'])}<br>training finished ~{_day(r['trained'])}"
                       for _, r, _ in rs]))
        # A model already beaten has its text beside its diamond, and no line.
        fig.add_trace(go.Scatter(
            x=[r['available'] if v['state'] == 'behind' else v['released'] or today
               for _, r, v in rs],
            y=[n for n, _, _ in rs], mode='markers+text', showlegend=False, cliponaxis=False,
            textposition='middle right', textfont=dict(size=12), hoverinfo='text',
            marker=dict(size=[10 if v['state'] == 'matched' else 0.1 for *_, v in rs],
                        color='white', line=dict(color=color, width=2.5)),
            text=["\u2003" * (2 if v['state'] == 'behind' else 1) + _rl_match_text(v)
                  for *_, v in rs],
            hovertext=[f"<b>{_rl_match_text(v)}</b>"
                       + (f"<br>released {_day(v['released'])}" if v['released'] else "")
                       + (f"<br>{v['days']} days after training finish"
                          if v['state'] == 'matched' else "") for *_, v in rs]))
    lo = min(r['trained'] for r in rows)
    fig.update_layout(height=90 + 32 * len(rows), margin=dict(l=10, r=10, t=10, b=10),
                      hovermode='closest',
                      xaxis=dict(range=[lo - timedelta(days=7), today + timedelta(days=95)]),
                      yaxis=dict(categoryorder='array', categoryarray=names[::-1]),
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0))
    return fig


def _rl_map_table(rows, key):
    def lead(v):
        return {'open': f"{v['days']} days so far", 'behind': "none"}.get(
            v['state'], f"{v['days']} days")
    return [{"Internal model": r['model'],
             "Lab's own index": f"{_RL_INDEX[r['lab']]} {r['index']:.1f}"
                                + (" (Dec refit)" if r['refit'] else ""),
             "Its gap to ECI": f"{r['gap']:.1f}",
             "Gap measured on": r['gap_from'] or "Claude models' trend",
             "ECI (est.)": f"{r['eci']:.1f}",
             "Maps to (ECI)": _rl_match_text(r[key]),
             "Matched on": {'matched': "Lab's statement" if r[key]['same'] else "Score"}.get(
                 r[key]['state'], "n/a"),
             "Released": _day(r[key]['released']) if r[key]['released'] else "n/a",
             "Lead": lead(r[key])} for r in reversed(rows)]


def render_release_lag():
    today = datetime.now()
    waits, leads = _rl_release_rows(), _rl_lead_rows(today)
    year = max(r['released'].year for r in waits)
    recent = {lab: [r['days_use'] for r in waits
                    if r['lab'] == lab and r['released'].year == year] for lab in _RL_LABS}
    wait = _rl_median(sum(recent.values(), []))
    lead_us = _rl_leads('us', rows=leads)
    own = {lab: _rl_leads('own', lab, leads) for lab in _RL_LABS}
    _tab_intro("Release Lag",
               "**How far ahead of the public are the labs' internal models?** A known internal "
               f"model leads the first US release to match it by a median **{_rl_median(lead_us):.0f} "
               f"days**. The models that do ship wait less: a median **{wait:.0f} days** from "
               f"first internal use to release in {year}.",
               through=[("Internal models", _newest(r['available'] for r in leads)),
                        ("Releases", _newest(r['released'] for r in waits))])
    cols = st.columns(4)
    cols[0].metric("Lead over any US release", f"{_rl_median(lead_us):.0f} days",
                   help=f"Median over the {len(lead_us)} known internal models a US release has "
                        "since matched: estimated training finish to the first release at or above "
                        "its ECI, or its own release if sooner. Left out: models not yet matched, and any already beaten by a "
                        "release when first used.")
    for col, lab in zip(cols[1:], _RL_LABS):
        col.metric(f"{lab}'s lead over its own", f"{_rl_median(own[lab]):.0f} days",
                   help=f"As the first card, but to {lab}'s own first release at that ECI "
                        f"({len(own[lab])} models).")
    cols[3].metric(f"Internal use to release, {year}", f"{wait:.0f} days",
                   help="Median over releases with a published first internal use. "
                        + "; ".join(f"{lab} {_rl_median(d):.0f} ({len(d)} models)"
                                    for lab, d in recent.items()) + ".")

    st.subheader("Which release each internal model maps to")
    view = st.radio("Match against releases from", list(_RL_VIEWS), horizontal=True, key="rl_view")
    key = 'us' if view == "Any US lab" else 'own'
    shown = [r for r in leads if key == 'us' or r['lab'] == view]
    eg = next(r for r in reversed(shown) if r[key]['state'] == 'matched' and not r[key]['same'])
    st.markdown(
        "Labs rarely say which release an internal model became, so most are matched on score:\n"
        "1. **Put it on Epoch's scale.** Take its score on its lab's own index, less the gap "
        "between that index and ECI on a public model both have scored. "
        f"{eg['model']}: {_RL_INDEX[eg['lab']]} {eg['index']:.1f} "
        f"{'less' if eg['gap'] >= 0 else 'plus'} {abs(eg['gap']):.1f} "
        f"(the gap on {eg['gap_from'] or 'recent Claude models'}) = **ECI {eg['eci']:.1f}**.\n"
        "2. **Find the first release at or above that ECI.** "
        f"{eg['model']}: **{eg[key]['model']}**, ECI {eg[key]['eci']:.1f}, released "
        f"{_day(eg[key]['released'])}.\n"
        "3. **Count the days** from its estimated training finish to that release: "
        f"**{eg[key]['days']} days**.")
    st.plotly_chart(_rl_map_fig(shown, key, today), width="stretch")
    _fn_caption(
        "Dotted: training finish to first internal use. Diamond: first internal use. Circle: the "
        "release it maps to. ECI in brackets. A score match means equally capable, "
        "not the same model; only those marked the same model are.",
        ("the same model", "Anthropic has said that Model 3 Early and Model 3 are snapshots of "
         "Fable 5.2 / Mythos 5.2, so they map to it even though Model 3's estimated ECI is "
         "slightly higher. Model 6 shipped as Opus 5.6 and appears below under that name. "
         "OpenAI has not said what any of its seven became. Mythos Preview went only to "
         "selected users, so it has no public release."),
        ("score match", "ECI estimates carry a point or so of error, and several releases sit "
         "within a point of each other, so a match can be off by one release."))
    with st.expander("The mapping, step by step", expanded=True):
        st.table(_rl_map_table(shown, key))
        _fn_caption(
            "Each index is compared only with its own gap.",
            ("its own gap", "Anthropic refitted AECI in December 2026, and recent models read 2-3 "
             "points higher on it. Models 5 and 7 are on the refit, the earlier ones on METR's "
             "copy of the old one, so their AECI scores do not compare directly; their "
             "ECI estimates do."))

    st.subheader("Trained frontier against released")
    st.plotly_chart(_rl_frontier_fig(_RL_VIEWS[view], today), width="stretch")
    _fn_caption(
        "The horizontal gap between the lines is the lead. Diamonds are internal models. "
        f"Takeoff and Pacing set the US lag at {_ship_lag('us'):.0f} days.",
        ("Diamonds are internal models", "Only Anthropic and OpenAI have published any, so "
         "other labs' would not show."),
        ("US lag", "`US trained-to-release lag` in the Takeoff and Pacing sidebars: how long the "
         "US's best trained model leads its best release, which the first card measures."))

    st.subheader("How long each release waited")
    st.plotly_chart(_rl_wait_fig(waits), width="stretch")
    _fn_caption(
        "Days from first internal use to release, on published dates alone.",
        ("first internal use", "OpenAI's is its internal deployment date; Anthropic's is when most "
         "staff could use the model. Opus 5.6 is dated at an early version, so its released "
         "version waited less."))
    with st.expander(f"All {len(waits)} releases"):
        st.table([{"Release": _rl_name(r), "Lab": r['lab'],
                   "Training finished (est.)": _day(r['finished']),
                   "First internal use": _day(r['available']), "Released": _day(r['released']),
                   "Days, use to release": r['days_use'],
                   "Days, training to release (est.)": r['days']} for r in reversed(waits)])

    st.subheader("How training-finish dates are estimated")
    _fn_caption(
        "These dates place models on the ECI tab when *Date at training finish* is on.",
        ("dates", "Labs rarely publish them. Two checks on the assumed 14 days: Anthropic's Model "
         "8 finished Dec 3, 2026 and staff were using it within its 14-day waiting period; GPT-5.5 "
         "reportedly finished pretraining ~Mar 24, 2026, 16 days before internal deployment, with "
         "post-training still to come. So 14 may be long. Both labs also use unfinished versions "
         "internally."))
    lag = _eci_snapshot_lag_days()
    st.table([
        {"Models": "Anthropic's, in METR's assessment",
         "Training finish": "METR's date for use by most staff, less ~14 days",
         "Rests on": "METR's finish months where it gives them; 14 days assumed"},
        {"Models": "OpenAI's, and Anthropic's newer ones",
         "Training finish": "First internal use, less 14 days",
         "Rests on": "The labs' dates; 14 days assumed. Five of OpenAI's seven internal models "
                     "have only a first recorded evaluation"},
        {"Models": "OpenAI's Pro models", "Training finish": "Its base model's",
         "Rests on": "Pro is the same model run with more compute"},
        {"Models": "Every other US release", "Training finish": f"Release, less {lag:.0f} days",
         "Rests on": f"Median of the {len(waits)} OpenAI and Anthropic releases above"},
        {"Models": "Chinese releases", "Training finish": f"Release, less {_ship_lag('cn'):.0f} days",
         "Rests on": "The China lag setting; no Chinese lab has published dates"}])
