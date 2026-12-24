"""The Release Lag tab (`render_release_lag`)."""

from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from tracker.captions import _fn_caption, _newest, _tab_intro
from tracker.today_forward import _gap_hover
from tracker.ship_lag import _ship_lag
from tracker.models.eci import (
    _eci_entity_models, _rl_held_rows, _rl_lead_rows, _rl_leads_us, _rl_median,
    _rl_snapshot_rows, _rl_use_rows,
    _RL_TOP_TIER,
)


def render_release_lag():
    today = datetime.now()
    snaps = _rl_snapshot_rows()
    pub = [r['days'] for r in snaps if not r['internal_first']]
    leads = _rl_lead_rows(today)
    lead_a = [r['Anthropic'][2] for r in leads if r['Anthropic'][0]]
    lead_us = _rl_leads_us()
    _tab_intro("Release Lag",
               "**How long does the best trained model wait before release?** "
               f"A released Claude model ships a median **{_rl_median(pub):.0f} days** "
               f"after its training finishes, but Anthropic's best trained model leads its "
               f"best release by a median **{_rl_median(lead_a):.0f} days**: the frontier "
               "is held back, not the snapshots.",
               through=[("Anthropic's model dates", _newest(
                   [r['released'] for r in snaps] + [r['available'] for r in leads]))])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Snapshot lag (median)", f"{_rl_median(pub):.0f} days",
              help=f"Training finish to release for the {len(pub)} public Claude "
                   f"models in METR's assessment (range {min(pub)}-{max(pub)} days). "
                   "Training finish is the date METR gives for availability to most "
                   "Anthropic staff, less ~14 days "
                   "(`metr_aeci.csv` header), so this is partly assumed.")
    c2.metric("Frontier lead, Anthropic (median)", f"{_rl_median(lead_a):.0f} days",
              help=f"Over the {len(lead_a)} internal models a Claude release has since "
                   "matched: training finish to the first Claude release at or above "
                   "its ECI. Models not yet matched lead by at least the days so far.")
    c3.metric("Frontier lead, any US lab (median)", f"{_rl_median(lead_us):.0f} days",
              help="As the Anthropic lead, but the first release from any US lab "
                   "at or above the internal model's ECI.")
    c4.metric("US lag setting", f"{_ship_lag('us'):.0f} days",
              help="`US trained-to-release lag` (Takeoff and Pacing sidebars): how "
                   "long the US's best trained model leads its best release. The "
                   "frontier lead measures that; the snapshot lag does not.")

    st.subheader("Anthropic's trained and released frontiers")
    tr = [m for m in _eci_entity_models("Anthropic", full_window=True, internal=True,
                                        trained=True) if m['is_frontier']]
    rl = [m for m in _eci_entity_models("Anthropic", full_window=True, internal=False,
                                        trained=False) if m['is_frontier']]
    since = datetime(2025, 1, 1)
    fig = go.Figure()
    for ms, name, color, when in (
            (tr, "Trained (internal models included), at training finish", '#1F77B4', "trained"),
            (rl, "Released, at release", '#D62728', "released")):
        ms = [m for m in ms if m['date'] >= since]
        fig.add_trace(go.Scatter(
            x=[m['date'] for m in ms] + [today], y=[m['eci_score'] for m in ms] + [ms[-1]['eci_score']],
            mode='lines+markers', line=dict(shape='hv', color=color, width=2),
            marker=dict(size=[8] * len(ms) + [0], color=color,
                        line=dict(color='white', width=2)),
            name=name, hoverinfo='text',
            text=[f"<b>{m['display_name']}</b> \u00b7 ECI {m['eci_score']:.0f}"
                  f"<br>{when} {m['date']:%b %Y}"
                  + (f" \u00b7 released {m['released']:%b %Y}"
                     if when == "trained" and not m.get('internal') else "")
                  for m in ms] + [""]))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10),
                      yaxis_title="ECI", hovermode='closest',
                      legend=dict(orientation='h', y=1.02, yanchor='bottom', x=0))
    _gap_hover(fig, ["Trained (internal models included), at training finish"],
               ["Released, at release"],
               ("Trained leads released by {gap} ECI", "Released leads trained by {gap} ECI"),
               names=("trained", "released"))
    _fn_caption("The horizontal gap between the lines is the frontier lead.",
                ("frontier lead", "How long after a level was trained a Claude "
                 "release first reached it. Internal models' ECI is projected from "
                 "METR's AECI chart, not measured."))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Frontier lead: each internal model")
    def _cell(v):
        name, d, days = v
        return (f"{name} ({d:%b %d}): {days} days" if name
                else f"not yet: at least {days} days")
    st.table([{"Internal model": r['model'], "ECI": f"{r['eci']:.1f}",
               "Training finished (est.)": f"{r['trained']:%b %d, %Y}",
               "First Claude release at that ECI": _cell(r['Anthropic']),
               "First US release at that ECI": _cell(r['US best'])}
              for r in leads])

    st.subheader("First internal use to release: OpenAI and Anthropic")
    use = {lab: _rl_use_rows(lab) for lab in ("OpenAI", "Anthropic")}
    year = max(r['released'].year for rows in use.values() for r in rows)
    now = {lab: [r['days'] for r in rows if r['released'].year == year]
           for lab, rows in use.items()}
    _fn_caption(
        f"For {year} releases the median wait is {_rl_median(now['OpenAI']):.0f} days at OpenAI "
        f"({len(now['OpenAI'])} models) and {_rl_median(now['Anthropic']):.0f} at Anthropic "
        f"({len(now['Anthropic'])}). Neither lab routinely publishes when training finished.",
        ("median wait", "From dates the labs or METR published, with no assumed step. "
         "OpenAI's is its internal deployment date; Anthropic's is when most staff could "
         "use the model."),
        ("when training finished", "Two dates are public. Anthropic's Model 8 finished Dec 3, "
         "2026 and staff were using it within its 14-day waiting period. GPT-5.5 reportedly "
         "finished pretraining ~Mar 24, 2026, 16 days before internal deployment, with "
         "post-training still to come. So the 14 days this app assumes between training "
         "finish and internal use may be long. Both labs also use unfinished versions "
         "internally."))
    st.table([{"Release": r['epoch_model'], "Lab": lab,
               "First internal use": f"{r['available']:%b %d, %Y}",
               "Released": f"{r['released']:%b %d, %Y}", "Days": r['days']}
              for lab, r in sorted(((lab, r) for lab, rows in use.items() for r in rows),
                                   key=lambda x: x[1]['released'], reverse=True)])

    st.subheader("Claude releases held back")
    _fn_caption("Claude models used internally well before they shipped.",
                ("used internally", "The first internal use is on record; "
                 "training finish is assumed 14 days before it. Opus 5.6 is dated at an "
                 "early version, so its released version finished later and "
                 "waited less."))
    st.table([{"Release": r['epoch_model'], "First internal use": f"{r['known']:%b %d, %Y}",
               "Evidence": r['evidence'], "Released": f"{r['released']:%b %d, %Y}",
               "Days, internal use to release": r['days_known'],
               "Days, training to release (est.)": r['days']} for r in _rl_held_rows()])

    st.subheader("Fable-tier releases")
    fable = [r for r in sorted(snaps, key=lambda r: r['produced'])
             if r['epoch_model'].startswith(_RL_TOP_TIER)]
    _fn_caption("Training done to release for Anthropic's top-tier line, with the "
                "internal name where one is published.",
                ("internal name", "Model 3 Early is Fable 5.2 (its system card, "
                 "2026-11-09). The other internal models have no published release."))
    st.table([{"Release": r['epoch_model'],
               "Internal name": r['model'] if r['internal_first'] else "—",
               "Training finished (est.)": f"{r['produced']:%b %d, %Y}",
               "Available to Anthropic staff": f"{r['available']:%b %d, %Y}",
               "Released": f"{r['released']:%b %d, %Y}",
               "Days, training to release": r['days']} for r in fable])

    st.subheader("Snapshot lag: each released Claude model")
    st.table([{"Model": r['epoch_model'], "Training finished (est.)": f"{r['produced']:%b %d, %Y}",
               "Available to Anthropic staff": f"{r['available']:%b %d, %Y}",
               "Released": f"{r['released']:%b %d, %Y}",
               "Days": r['days'] if not r['internal_first']
               else f"{r['days']} (first used internally as {r['model']})"}
              for r in sorted(snaps, key=lambda r: r['produced'])])
