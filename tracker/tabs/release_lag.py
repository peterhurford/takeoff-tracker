"""The Release Lag tab (`render_release_lag`)."""

from datetime import datetime, timedelta

import pandas
import plotly.graph_objects as go
import streamlit as st

from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.ship_lag import _ship_lag
from tracker.models.eci import (
    _AECI_FINISH_LEAD, _eci_snapshot_lag_days, _rl_lead_rows, _rl_leads, _rl_level_leads,
    _rl_median, _rl_release_leads, _rl_release_rows,
)
from tracker.tabs.eci import _ECI_INTERNAL_RGB

_RL_LABS = ("Anthropic", "OpenAI")
_RL_SOURCE = {"OpenAI": "OpenAI's report", "METR": "METR's chart", "Anthropic": "Anthropic's chart"}
_RL_INDEX = {"Anthropic": "AECI", "OpenAI": "OECI"}
_RL_LEAD_FROM = datetime(2026, 8, 1)   # the US lag setting is measured from here


def _day(d):
    return f"{d:%b %d, %Y}"


def _rl_label(r):
    if r['state'] == 'open':
        return f"{r['days_use']} days so far" + ("" if r['eci'] else ", no score published")
    if r['state'] == 'behind':
        return f"{r['release']} was already as good"
    return f"{r['days_use']} days, " + ("released as " if r['same'] else "matched by ") + r['release']


def _rl_hover(r):
    score = f"ECI ~{r['eci']:.1f}" if r['eci'] else "no score published"
    return (f"<b>{r['model']}</b> · {score}<br>first used {_day(r['available'])}"
            + (f"<br><b>{r['release']}</b> · ECI {r['release_eci']:.1f}"
               f"<br>released {_day(r['released'])}" if r['release'] else "<br>nothing as good released yet"
               if r['eci'] else ""))


def _rl_fig(lab, rows, today):
    """One bar per internal model of `lab`: first internal use to its release, or
    the lab's first as good. Both labs' charts share one time axis."""
    color, rs = _ECI_INTERNAL_RGB[lab][0], [r for r in rows if r['lab'] == lab]
    end = [r['available'] if r['state'] == 'behind' else r['released'] or today for r in rs]
    names, hover = [r['model'] for r in rs], [_rl_hover(r) for r in rs]
    fig = go.Figure(go.Bar(
        orientation='h', y=names, base=[r['available'] for r in rs], width=0.32,
        x=[(e - r['available']).total_seconds() * 1000 for e, r in zip(end, rs)],
        marker_color=color, hoverinfo='text', hovertext=hover))
    fig.add_trace(go.Scatter(
        x=end, y=names, mode='text', cliponaxis=False, text=["\u2002" + _rl_label(r) for r in rs],
        textposition='middle right', textfont=dict(size=13), hoverinfo='text', hovertext=hover))
    fig.update_layout(height=50 + 30 * len(rs), margin=dict(l=130, r=10, t=5, b=10),
                      hovermode='closest', showlegend=False,
                      xaxis=dict(type='date', range=[rows[0]['available'] - timedelta(days=7),
                                                     today + timedelta(days=110)]),
                      yaxis=dict(automargin=False, showgrid=False, categoryorder='array',
                                 categoryarray=names[::-1]))
    return fig


def render_release_lag():
    today = datetime.now()
    rows, waits = _rl_lead_rows(today), _rl_release_rows()
    typical = {lab: _rl_median(_rl_leads(lab, rows, 'days_use')) for lab in _RL_LABS}
    _tab_intro("Release Lag",
               "**How long do labs use a model internally before the public gets it, or one as "
               f"good?** Typically **{typical['Anthropic']:.0f} days** at Anthropic and "
               f"**{typical['OpenAI']:.0f}** at OpenAI.",
               through=[("Internal models", _newest(r['available'] for r in rows)),
                        ("Releases", _newest(r['released'] for r in waits))])
    for lab in _RL_LABS:
        st.subheader(f"{lab}'s internal models")
        st.plotly_chart(_rl_fig(lab, rows, today), width="stretch")
    _fn_caption(
        "Each bar starts when staff first used the model. It ends when the lab released it "
        "(\"released as\") or, if the lab hasn't said, when it first released one scoring as high "
        "(\"matched by\").",
        ("first used", "For five of OpenAI's seven (all but Deneb and Electra) this is the first "
         "recorded test. OpenAI has not said whether any of the seven was released."),
        ("scoring as high", "On Epoch's index (ECI), estimated to within a point or so, so the "
         "match can be off by one release."))

    st.subheader("Details")
    recent = [r['days_use'] for r in waits if r['released'].year == waits[-1]['released'].year]
    with st.expander("First use and release dates for every released model"):
        st.markdown(f"Most releases are quick: a median {_rl_median(recent):.0f} days in "
                    f"{waits[-1]['released'].year}. The models above are the few their labs "
                    "singled out as internal.")
        st.dataframe(pandas.DataFrame([{
            "Released as": r['epoch_model'], "Internal name": ", ".join(r['internal_names']),
            "Lab": r['lab'], "First used": _day(r['available']), "Released": _day(r['released']),
            "Days": r['days_use'], "First-use date from": _RL_SOURCE[r['source']]}
            for r in reversed(waits)]), hide_index=True, width="stretch")
        st.caption(
            "Sources: [OpenAI's December 2026 report]"
            "(https://openai.com/index/research-acceleration-jagged-frontier/), "
            "[METR's November 2026 assessment of Anthropic]"
            "(https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment) (read off "
            "its chart, to a day or so), and Anthropic's own chart for Opus 5.6. Release dates are "
            "Epoch's.")
    with st.expander("How internal models are scored"):
        scored = [r for r in rows if r['eci'] and not r['same']]
        eg = next(r for r in reversed(scored) if r['state'] == 'matched')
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
                   "ECI (est.)": f"{r['eci']:.1f}"} for r in reversed(scored)])
        st.caption("\\* On Anthropic's December 2026 version of AECI, which reads recent models 2-3 "
                   "points higher than the earlier one, so its shift is larger too.")
    with st.expander("Training dates, and the lag used in Takeoff and Pacing"):
        lead, lag = _AECI_FINISH_LEAD.days, _ship_lag('us')
        ahead, levels = _rl_release_leads(_RL_LEAD_FROM), _rl_level_leads(_RL_LEAD_FROM)
        mean = lambda v: sum(v) / len(v)
        st.markdown(
            f"**The {lag:.0f}-day lag** is how far the best model any US lab has trained runs ahead "
            "of the best any has released. It is a round number, set by hand near two measurements "
            f"since {_RL_LEAD_FROM:%B %Y}:\n"
            "- When a new best model came out, a US lab had finished training one as good "
            f"**{mean([n for _, n in ahead]):.0f} days** earlier on average ("
            + ", ".join(f"{name} {n}" for name, n in ahead) + ").\n"
            "- Each level of capability (ECI) reached in that time was released "
            f"**{mean(levels):.0f} days** after it was first trained, on average.\n\n"
            "Before July 2026 the first figure was only 15 to 21 days, and both rest on the assumed "
            "training dates below.\n\n"
            f"**Training dates** are mostly assumed: {lead} days before first internal use, since "
            "labs rarely publish them. The ECI tab uses these rules:")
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
            f"The {lead} days rest on thin evidence.",
            ("thin evidence", "METR says Model 2 finished in July 2026 and most staff had it on Aug "
             "6: 6 to 36 days, though an early version was in use on Jul 9. Model 4 finished in September or October and was in use on Sep 25: "
             "24 days at most. Anthropic says Model 8 finished on Dec 3, 2026, and its waiting-period "
             "policy covers staff use from Dec 4: about a day. GPT-5.5 reportedly finished pretraining ~Mar 24, "
             "2026, 16 days before internal deployment, with post-training still to come. Both "
             "labs also use unfinished versions internally."))
