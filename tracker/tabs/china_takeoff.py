"""The China tab's view of China under the takeoff, and what drives it."""

from datetime import datetime, timedelta

import numpy as np
import pandas
import plotly.graph_objects as go
import streamlit as st

from tracker.captions import _fn_caption
from tracker.today_forward import _tf
from tracker.models.china_sources import _cn_src_compute_ratio
from tracker.models.china import (
    _CC_CALIB_SINCE, _CC_CHIP_CUTS, _cc_cn_drivers, _cc_cn_setback_rate, _CC_DRIVER_GREY,
    _CC_DRIVERS,
)
from tracker.models.takeoff_runs import _cn_tk_run
from tracker.tabs.takeoff_china import _cn_tk_fig


def _cc_cn_drivers_fig(rows):
    """The breakdown as 100% bars, one per period, each segment's ECI and share
    on hover and the period's total gain at its end."""
    fig = go.Figure()
    labels = [r[0] for r in rows][::-1]
    for key, name, col in _CC_DRIVERS:
        vals = [r[1].get(key, 0.0) for r in rows][::-1]
        if not any(abs(v) > 0.05 for v in vals):
            continue
        tots = [r[2] for r in rows][::-1]
        fig.add_trace(go.Bar(
            y=labels, x=[100 * v / t if t else 0.0 for v, t in zip(vals, tots)],
            orientation="h", name=name, marker_color=col,
            customdata=np.column_stack([vals, tots]),
            hovertemplate=name + ": %{customdata[0]:+.1f} ECI of %{customdata[1]:+.1f} "
                          "(%{x:.0f}%)<extra></extra>"))
    for lab, _d, tot in rows:
        fig.add_annotation(x=100, y=lab, xanchor="left", showarrow=False,
                           text=f" {tot:+.0f} ECI", font=dict(size=12, color="#222"))
    fig.update_layout(
        barmode="relative", height=110 + 55 * len(rows), plot_bgcolor="white",
        paper_bgcolor="white", font=dict(color="#222222"),
        margin=dict(l=10, r=70, t=10, b=30),
        legend=dict(orientation="h", y=-0.25, x=0.5, xanchor="center",
                    font=dict(size=11, color="#222"), traceorder="normal"),
        xaxis=dict(title_text="Share of China's ECI gain (%)", range=[0, 100],
                   gridcolor="rgba(0,0,0,0.12)", tickfont=dict(color="#222"),
                   title_font=dict(color="#222")),
        yaxis=dict(automargin=True, tickfont=dict(color="#222")))
    return fig


def _cc_cn_chip_counterfactual(today, run, mix):
    """China's takeoff (`_cn_tk_run`) with `mix`'s chip levers set today, on
    the same draws as the free run. Training compute's level takes the log of
    China's total compute (in China and rented abroad) with the levers over
    without (`_cn_src_compute_ratio`), held from falling, so a lost stock
    stalls growth until the trend makes it up, as Pacing's remote-access
    setback does; experiment compute takes the same ratio. The cut starts at
    midnight, not the clock time, or each rerun's inputs differ and
    `_cn_tk_simulate` never hits its cache
    (`test_a_chip_cut_today_is_the_same_all_day`)."""
    day = today.replace(hour=0, minute=0, second=0, microsecond=0)
    years = run["result"]["workflow_progress"]["years"]
    ratio = _cn_src_compute_ratio(day, day, mix, 1.0)
    log_r = np.log(np.maximum([ratio(t) for t in years], 1e-12))
    return _cn_tk_run(today, run, pacing={"compute_rate": _cc_cn_setback_rate(years, log_r),
                                          "experiment_offset": log_r})


def _cc_cn_chip_cut_rows(cn, run, today, ends, drivers):
    """Per chip channel stopped today: China's ECI lost against the free run
    at each of `ends` (median of the paired draws, and the 80% range), beside
    what the breakdown's split attributes to that channel."""
    day = today.replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    for key, label, mix in _CC_CHIP_CUTS:
        cf = _cc_cn_chip_counterfactual(
            today, run, {"remote_cut": day} if mix == "remote_cut" else mix)
        if cf is None:
            continue
        row = {"If China loses": label}
        for end in ends:
            u = (end - day).days / 365.25
            k = max(int(np.searchsorted(cn["years"], u, side="right")) - 1, 0)
            k = min(k, len(cf["years"]) - 1, len(cn["years"]) - 1)
            lost = cn["paths"][:, k] - cf["paths"][:, k]
            lo, mid, hi = np.quantile(lost, [.1, .5, .9])
            split = next((d.get(key, 0.0) for lab, d, _t in drivers
                          if lab.endswith(f"end-{end.year} (takeoff)")), None)
            row[f"ECI lost by end-{end.year}"] = f"{mid:.1f} ({lo:.1f} to {hi:.1f})"
            if split is not None:
                row[f"Split credits it, end-{end.year}"] = f"{split:.1f}"
        out.append(row)
    return out


def _cc_render_takeoff(cn, run, today, horizon):
    """The US and China frontiers under the Takeoff tab's model (`_cn_tk_fig`,
    China as a follower of each US scenario), then what drives China's gain
    (`_cc_cn_drivers`): chips by channel, its own research, and copying."""
    st.markdown("**The frontiers under the takeoff**")
    if cn is None:
        st.info("The Takeoff tab's model cannot run with these settings, so there is "
                "no projection here.")
        return
    end = min(horizon, today + timedelta(days=float(cn["years"][-1]) * 365.25))
    st.plotly_chart(_tf(_cn_tk_fig(cn, today, end, run["eci"]["ultra_level"], run["eci"])),
                    width="stretch")
    _fn_caption(
        "Both sides run the [Takeoff tab](?tab=takeoff)'s model, scenario by scenario, "
        "so the projections bend upward when AI automates research; its settings "
        "move them.",
        ("Takeoff tab", "China runs as a follower of each US scenario (Takeoff's section "
                        "5): its own compute and research, plus distillation of released "
                        "US models and US methods diffusing to it. Median and middle 80% "
                        "of the scenarios; both lines are trained frontiers, the US's with "
                        "Anthropic's internal models in."))
    ends = sorted({datetime(2027, 12, 31), horizon})
    rows = _cc_cn_drivers(cn, today, ends)
    st.markdown("**What drives China's frontier**")
    st.plotly_chart(_cc_cn_drivers_fig(rows), width="stretch")

    def share(r, keys):
        return 100 * sum(r[1].get(k, 0.0) for k in keys) / r[2] if r[2] else 0.0
    hist, last = rows[0], rows[-1]
    theft = share(last, ("stolen", "weights"))
    _fn_caption(
        f"Measured since {_CC_CALIB_SINCE.year}, distilling US models carries "
        f"<b>{share(hist, ('distillation',)):.0f}%</b> of China's gain and US methods "
        f"diffusing through papers and open code {share(hist, ('diffusion',)):.0f}%; "
        f"to end-{ends[-1].year}, {share(last, ('distillation',)):.0f}% and "
        f"{share(last, ('diffusion',)):.0f}%"
        + (f", theft {theft:.0f}%" if theft >= 0.5 else ", with theft off") + ". "
        f"Smuggled and rented-abroad chips carry {share(hist, _CC_DRIVER_GREY):.0f}% "
        f"and {share(last, _CC_DRIVER_GREY):.0f}%.",
        ("since", f"Measured: China's frontier slope since {_CC_CALIB_SINCE:%b %Y}, "
                  f"{cn['cal']['ch']['obs']:.1f} ECI/yr, split as the Pacing tab and "
                  "Takeoff split it: compute at the payoff per 10× times China's compute "
                  "growth, distillation from same-budget models' faster climb below the "
                  "frontier, diffusion from the near-frontier fits, own research the "
                  "residual."),
        (f"end-{ends[-1].year}", "Projected: each source's ECI averaged over the "
                                 "scenarios whose total gain sits in the middle 20% of "
                                 "the run, so the parts add to a typical total."),
        ("papers and open code", "Open research, not theft, and it flows both ways "
                                 "(MLA and GRPO went from China to the US); only the "
                                 "US-to-China flow is counted here. Theft is set on the "
                                 "Takeoff tab and is off by default."),
        ("chips", "Compute's ECI is split across the channels by each one's share of "
                  "the chips added to China's compute over the period (the mix "
                  "charted above, remote access included). That is an attribution, "
                  "not a counterfactual: the model grows China's training runs at one "
                  "rate, not channel by channel. Compute's projected share is small "
                  "partly because faster progress shortens each training run "
                  "(Takeoff's serial speed-up), so each model uses less compute."))
    st.markdown("**If the chips from abroad stopped today**")
    st.table(pandas.DataFrame(_cc_cn_chip_cut_rows(cn, run, today, ends, rows))
             .style.hide(axis="index"))
    _fn_caption(
        "China's takeoff rerun with one channel stopped today, scenario by scenario "
        "against the run above.",
        ("rerun", "China's training compute falls by the share of its total compute "
                  "(in China and rented abroad) the cut removes, and a lost stock stalls "
                  "its growth until the trend makes it up; experiment compute, which "
                  "feeds China's own research, shrinks with the total. Median ECI lost and its 80% range. The "
                  "Pacing tab's levers do the same with policy dates and partial cuts."),
        ("against the run above", "The split column is what the bar above credits to "
                                  "that channel; the rerun differs because it also "
                                  "slows experiments and compounds through research."))
