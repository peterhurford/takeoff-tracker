"""The Release Lag tab (`render_release_lag`)."""

from datetime import datetime, timedelta

import pandas
import plotly.graph_objects as go
import streamlit as st

from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.ship_lag import _ship_lag
from tracker.models.eci import (
    _AECI_FINISH_LEAD, _AECI_FINISH_MAX, _eci_snapshot_lag_days, _rl_lead_rows, _rl_leads, _rl_median,
    _rl_release_rows,
)
from tracker.tabs.eci import _ECI_INTERNAL_RGB

_RL_LABS = ("Anthropic", "OpenAI")
_RL_SOURCE = {"OpenAI": "OpenAI's report", "METR": "METR's chart", "Anthropic": "Anthropic's chart"}
_RL_INDEX = {"Anthropic": "AECI", "OpenAI": "OECI"}


def _day(d):
    return f"{d:%b %d, %Y}"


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
            hovertext=[f"<b>{r['epoch_model']}</b>"
                       + (f" (internally {', '.join(r['internal_names'])})"
                          if r['internal_names'] else "") + f"<br>{r['days_use']} days: internal use "
                       f"{_day(r['available'])}, released {_day(r['released'])}" for r in rs]))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), hovermode='closest',
                      yaxis=dict(title="Days, first internal use to release", rangemode='tozero'),
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0))
    return fig


def _rl_equal_fig(lab, rows, today):
    """One line per internal model of `lab`: first internal use (diamond) to the
    lab's own first release at least as capable (circle)."""
    color, rs = _ECI_INTERNAL_RGB[lab][0], [(r, r['own']) for r in rows if r['lab'] == lab]
    x, y = [], []
    for r, v in rs:
        if v['state'] != 'behind':
            x += [r['available'], v['released'] or today, None]
            y += [r['model'], r['model'], None]
    fig = go.Figure(go.Scatter(x=x, y=y, mode='lines', hoverinfo='skip',
                               line=dict(color=color, width=2.5)))
    fig.add_trace(go.Scatter(
        x=[r['available'] for r, _ in rs], y=[r['model'] for r, _ in rs],
        mode='markers', hoverinfo='text',
        marker=dict(size=12, symbol='diamond', color=color, line=dict(color='white', width=1.5)),
        hovertext=[f"<b>{r['model']}</b> · ECI ~{r['eci']:.0f}<br>first used inside {lab} "
                   f"{_day(r['available'])}" for r, _ in rs]))
    fig.add_trace(go.Scatter(
        x=[r['available'] if v['state'] == 'behind' else v['released'] or today for r, v in rs],
        y=[r['model'] for r, _ in rs], mode='markers+text',
        cliponaxis=False, textposition='middle right', textfont=dict(size=12), hoverinfo='text',
        marker=dict(size=[10 if v['state'] == 'matched' else 0.1 for _, v in rs],
                    color='white', line=dict(color=color, width=2.5)),
        text=["\u2003" * (2 if v['state'] == 'behind' else 1)
              + {'open': f"nothing as good yet, {v['days_use']} days so far",
                 'behind': f"{v['model']} was already as good"}.get(
                     v['state'], f"{v['days_use']} days, {v['model']}") for _, v in rs],
        hovertext=[f"<b>{v['model']}</b> · ECI {v['eci']:.0f}<br>released {_day(v['released'])}"
                   if v['released'] else "" for _, v in rs]))
    # Both labs' charts share one time axis, so their lines compare by eye.
    fig.update_layout(height=60 + 32 * len(rs), margin=dict(l=130, r=10, t=10, b=10),
                      hovermode='closest', showlegend=False,
                      xaxis=dict(range=[rows[0]['available'] - timedelta(days=7),
                                        today + timedelta(days=95)]),
                      yaxis=dict(automargin=False, categoryorder='array',
                                 categoryarray=[r['model'] for r, _ in reversed(rs)]))
    return fig


def render_release_lag():
    today = datetime.now()
    waits, leads = _rl_release_rows(), _rl_lead_rows(today)
    year = max(r['released'].year for r in waits)
    recent = [r for r in waits if r['released'].year == year]
    same = _rl_median([r['days_use'] for r in recent])
    own = {lab: _rl_median(_rl_leads('own', lab, leads, 'days_use')) for lab in _RL_LABS}
    _tab_intro("Release Lag",
               "**Labs use new models internally before anyone else can. How long before?** "
               "It depends on the question. A model that ships reaches the public a median "
               f"**{same:.0f} days** after its lab starts using it. But for the internal models "
               "that no lab has tied to a release, it takes longer until the same lab releases "
               f"something as good: a median **{own['Anthropic']:.0f} days** at Anthropic and "
               f"**{own['OpenAI']:.0f}** at OpenAI.",
               through=[("Internal models", _newest(r['available'] for r in leads)),
                        ("Releases", _newest(r['released'] for r in waits))])
    cols = st.columns(3)
    cols[0].metric("Until the same model is released", f"{same:.0f} days",
                   help=f"Median over {year}'s {len(recent)} dated releases, first internal use to "
                        "release. " + "; ".join(
                            f"{lab} {_rl_median([r['days_use'] for r in recent if r['lab'] == lab]):.0f}"
                            for lab in _RL_LABS) + ".")
    for col, lab in zip(cols[1:], _RL_LABS):
        n = len(_rl_leads('own', lab, leads))
        col.metric(f"Until {lab} releases one as good", f"{own[lab]:.0f} days",
                   help=f"Median over {n} {lab} internal models, first internal use to {lab}'s "
                        "first release with at least their ECI. Models nothing has matched yet, "
                        "or that a release already matched when first used, are left out.")

    st.subheader("1. The same model: from internal use to release")
    st.markdown(
        "Each dot is one released model. Its height is the days between the lab's staff first "
        "using it and its release.")
    st.plotly_chart(_rl_wait_fig(waits), width="stretch")
    st.dataframe(pandas.DataFrame([{
        "Released as": r['epoch_model'], "Internal name": ", ".join(r['internal_names']) or "not given",
        "Lab": r['lab'], "First used internally": _day(r['available']),
        "Released": _day(r['released']), "Days": r['days_use'],
        "First-use date from": _RL_SOURCE[r['source']]} for r in reversed(waits)]),
        hide_index=True, width="stretch", height=390)
    st.caption(
        "**Where the dates come from.** OpenAI: the data behind the capability chart in its "
        "[December 2026 report](https://openai.com/index/research-acceleration-jagged-frontier/). "
        "Anthropic: the chart in [METR's November 2026 assessment]"
        "(https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment), read off to "
        "within a day or so, when a model became available to most staff; Opus 5.6 is from "
        "Anthropic's own chart. Release dates are Epoch's. "
        "**Internal names:** Anthropic has said what Models 3 and 6 became. OpenAI lists its "
        "releases under their public names, and has not said whether any of its seven star-named "
        "models, Altair to Gacrux, was released. With two names, the days count from the first.")

    st.subheader("2. Internal models with no known release: until the lab ships one as good")
    st.markdown(
        "We cannot say when these models themselves shipped, or if they did. So we ask when the "
        "**same lab** released **one at least as capable**, by score on Epoch's index (ECI). Each "
        "line runs from first internal use (diamond) to that release (circle).")
    for lab in _RL_LABS:
        st.markdown(f"**{lab}**: median {own[lab]:.0f} days")
        st.plotly_chart(_rl_equal_fig(lab, leads, today), width="stretch")
    _fn_caption(
        "The release named is as good, not the same model. Some OpenAI dates are first tests.",
        ("first tests", "For five of OpenAI's seven (all but Deneb and Electra) it gives only the "
         "first recorded evaluation, so internal use may have begun later."),
        ("as good", "Internal models' ECI is estimated to within a point or so, and releases often "
         "sit that close together, so the release named can be off by one."),
        ("release", "GPT-Ada counts as a release though only selected partners have it. Mythos "
         "Preview also went only to selected users, but Epoch does not score it as a release."))

    lag, lead = _ship_lag('us'), _AECI_FINISH_LEAD.days
    any_use = _rl_median(_rl_leads('us', rows=leads, days='days_use'))
    st.subheader(f"3. How this relates to the {lag:.0f}-day lag in Takeoff and Pacing")
    st.markdown(
        f"That setting asks a third question: how far the best model **any US lab has finished "
        f"training** is ahead of the best one **any US lab has released**. So it counts from the "
        f"end of training, and it lets any US lab's release close the gap. **The {lead} days from "
        "end of training to first internal use are our assumption, not a published figure.** We "
        f"think 0 to {_AECI_FINISH_MAX.days} is plausible, which would put the last row at roughly "
        f"{any_use:.0f} to {any_use + _AECI_FINISH_MAX.days:.0f} days.")
    st.table([{"Median days until": what, "From first internal use": f"{use:.0f}",
               "From end of training (est.)": f"{fin:.0f}"} for what, use, fin in (
        [(f"The same model is released ({year})", same, _rl_median([r['days'] for r in recent]))]
        + [(f"{lab} releases one as good", own[lab], _rl_median(_rl_leads('own', lab, leads)))
           for lab in _RL_LABS]
        + [(f"Any US lab releases one as good (what the {lag:.0f}-day setting stands for)",
            any_use,
            _rl_median(_rl_leads('us', rows=leads)))])])

    st.subheader("How the estimates are made")
    with st.expander("How we score an internal model on ECI"):
        eg = next(r for r in reversed(leads) if r['own']['state'] == 'matched')
        st.markdown(
            "Epoch has not tested these models, but each lab scores them on its own version of the "
            "index (Anthropic's AECI, OpenAI's OECI). Those run a little above or below ECI. So we "
            "take a public model that both have scored, see how far apart the two scores are, and "
            f"shift the internal model by that much.\n\n**Example:** {eg['model']} scores "
            f"{eg['index']:.1f} on {_RL_INDEX[eg['lab']]}. {eg['gap_from'] or 'Recent Claude models'} "
            f"reads {abs(eg['gap']):.1f} {'higher' if eg['gap'] >= 0 else 'lower'} there than on "
            f"ECI, so {eg['model']} is about **{eg['eci']:.1f}** on ECI.")
        st.table([{"Internal model": r['model'],
                   "Lab's score": f"{r['index']:.1f}" + ("*" if r['refit'] else ""),
                   "Shift": f"{-r['gap']:+.1f}".replace("-0.0", "0.0"),
                   "Shift taken from": r['gap_from'] or "Trend of Claude models",
                   "ECI (est.)": f"{r['eci']:.1f}"} for r in reversed(leads)])
        st.caption("\\* On Anthropic's December 2026 version of AECI, which reads recent models 2-3 "
                   "points higher than the earlier one, so its shift is larger too.")
    with st.expander("How we date the end of training"):
        st.markdown(
            f"Labs rarely publish it, so we assume training ends about {lead} days before first "
            "internal use. The ECI tab's *Date at training finish* uses these "
            "rules:")
        other = _eci_snapshot_lag_days()
        st.table([
            {"Models": "Anthropic's, in METR's assessment",
             "Training finish": f"METR's date for use by most staff, less {lead} days",
             "Rests on": f"METR's finish months where it gives them; {lead} days assumed"},
            {"Models": "OpenAI's, and Anthropic's newer ones",
             "Training finish": f"First internal use, less {lead} days",
             "Rests on": f"The labs' dates; {lead} days assumed. Five of OpenAI's seven internal models "
                         "have only a first recorded evaluation"},
            {"Models": "OpenAI's Pro models", "Training finish": "Its base model's",
             "Rests on": "Pro is the same model run with more compute"},
            {"Models": "Every other US release", "Training finish": f"Release, less {other:.0f} days",
             "Rests on": f"Median of the {len(waits)} dated OpenAI and Anthropic releases"},
            {"Models": "Chinese releases", "Training finish": f"Release, less {_ship_lag('cn'):.0f} days",
             "Rests on": "The China lag setting; no Chinese lab has published dates"}])
        _fn_caption(
            f"The {lead} days are assumed, on thin evidence.",
            ("thin evidence", "METR says Model 2 finished in July 2026 and most staff had it on Aug "
             "6: 6 to 36 days, though an early version was in use on Jul 9. Model 4 finished in September or October and was in use on Sep 25: "
             "24 days at most. Anthropic says Model 8 finished on Dec 3, 2026, and its waiting-period "
             "policy covers staff use from Dec 4: about a day. GPT-5.5 reportedly finished pretraining ~Mar 24, "
             "2026, 16 days before internal deployment, with post-training still to come. Both "
             "labs also use unfinished versions internally."))
