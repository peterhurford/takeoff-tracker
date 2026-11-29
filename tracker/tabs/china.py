"""The China tab (`render_compute_capabilities`)."""

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.config import N_SAMPLES
from tracker.fmt import _frac_words, _logop_lbl, _logop_num, _pc_span, fmt_hrs, pretty
from tracker.stats import _pctiles
from tracker.captions import _fn_caption, _fn_line, _newest, _tab_intro
from tracker.data.eci import _eci_mtime, load_eci_compute, load_eci_frontier
from tracker.data.datacenters import _DAYS_2MO, _DAYS_6MO
from tracker.models.eci_metr import _eci_to_metr_p50_min, _eci_to_metr_p80_min
from tracker.models.datacenters import (
    _CC_CN_COMPUTE_HI, _CC_CN_COMPUTE_LO, _dc_add_projection_band, _DC_CTY_CN_ACCESS,
    _DC_CTY_CN_DOMESTIC, _DC_CTY_US, _dc_layout, _dc_milestone_dates, _DC_REGION_COLORS,
    _dc_through, _PC_HORIZON,
)
from tracker.models.china_sources import (
    _CHIP_LIFE_YEARS, _CN_SOURCES, _CN_SRC_BASIS, _CN_SRC_IN_CHINA, _cn_src_mtime,
    _cn_src_proj_note, _cn_src_projection, _CN_SRC_SOURCE_IFP, _CN_SRC_SOURCE_OWNERS,
    _CN_SRC_SOURCE_SMUGGLING, _cn_src_total_label, _DUV_ALLOCS, _DUV_BAN_ALLOC,
    _DUV_CN_2026_H100E, _DUV_CN_OUTPUT_GROWTH, _DUV_CN_OUTPUT_SPREAD, _duv_mtime,
    _duv_policy_cut, _duv_realized_grid, _DUV_SERVICE_DECAY_PCT, _DUV_SOURCE_URL,
    load_china_compute_sources, load_duv_production,
)
from tracker.models.world_compute import _wc_range
from tracker.models.china import (
    _CC_CN_CAPACITY_HEADROOM_OOM, _CC_CO_AS_OF, _CC_CO_COLORS, _CC_CO_HEAD, _CC_CO_VIEWS,
    _cc_companies, _cc_companies_lead, _cc_compute_vs_us, _cc_country_compute_frontier,
    _cc_country_frontier, _cc_country_pace_check, _CC_DEFAULTS, _CC_END_YEARS,
    _cc_frontier_anchor, _cc_frontier_grade_algo, _cc_headline, _cc_largest_sites, _CC_LEAD,
    _cc_logop_yaxis, _cc_pooled_decomp, _CC_PROJECTED, _cc_quarter_ends, _cc_rate_calibration,
    _CC_RESET_KEYS, _CC_RUN_COMPLETION_LAG, _cc_site_companies, _cc_site_gap, _CC_SITE_HEAD,
    _CC_SITE_PARTY, _CC_SOURCES_HEAD, _CC_US_BAR, _cc_us_compute_band, _CC_VS_US_HEAD,
    _cn_smuggled_share, _co_mtime, _eci_months_behind, load_company_compute,
)
from tracker.models.pacing import _PC_RUN_OPTIONS
from tracker.models.takeoff_runs import _cn_tk_run, _tk_run_seeded
from tracker.tabs.china_takeoff import _cc_render_takeoff


def _cc_eci_forecast(cc_rows, frontier, today, obs_slope, g_recent, g_planned,
                     share_lo, share_mid, share_hi,
                     horizon=datetime(2029, 12, 31)):
    """Quarterly frontier-ECI projection to the sidebar's *Project through*
    year-end (default end-2029).

    Decomposes the frontier's ECI growth into a *physical-compute* component that
    rides the projected compute-frontier path (so it decelerates as the buildout
    matures) and a constant *algorithmic-efficiency* component, then Monte-Carlos
    over the contested physical/algo mix, compute-delivery, and pace to produce a
    fan chart and a quarter-by-quarter table.

    Model (per trajectory, anchored at today's running-max ECI):
        ECI(t) = ECI_now
                 + (share·obs_slope·pace / g_recent) · cmult · Δlog₁₀FLOP_proj(t)
                 + (1 − share)·obs_slope·pace · Δt
    where Δlog₁₀FLOP_proj(t) is read off the projected compute frontier (extended
    past its end at the planned-buildout rate). The compute coefficient is
    calibrated so that, at today's compute slope, the physical term reproduces the
    `share` fraction of the observed frontier ECI rate.
    """
    if obs_slope is None or obs_slope <= 0:
        st.info("Not enough frontier history to project ECI.")
        return
    g_recent = g_recent if (g_recent and g_recent > 0) else (g_planned or obs_slope)

    # Current frontier anchor: the true running-max ECI across *all* models, not
    # just the compute-having subset (the newest frontier models rarely disclose
    # training FLOP, so cc_rows would anchor on a stale model like GPT-5).
    eci_all = load_eci_frontier(mtime=_eci_mtime())
    anchor = max(eci_all, key=lambda m: m['eci_score']) if eci_all \
        else max(cc_rows, key=lambda m: m['eci'])
    eci_now = anchor.get('eci_score', anchor.get('eci'))
    # Project from the anchor model's own release, so the months since it
    # accrue at the trend rather than sitting flat until today.
    anchor_d = min(anchor.get('date') or today, today)

    # Projected compute path: interpolate the running-max FLOP frontier in log
    # space; past its right edge, extend at the planned-buildout OOM/yr.
    ford = np.array([d.toordinal() for d, _ in frontier], dtype=float)
    flog = np.array([np.log10(v) for _, v in frontier], dtype=float)

    def _logflop_at(dt_):
        o = float(dt_.toordinal())
        if o <= ford[0]:
            return float(flog[0])
        if o >= ford[-1]:
            return float(flog[-1] + g_planned * (o - ford[-1]) / 365.25)
        return float(np.interp(o, ford, flog))

    logflop_now = _logflop_at(anchor_d)

    qdates = _cc_quarter_ends(anchor_d, horizon)
    x_dates = [anchor_d] + qdates
    dt_yrs = np.array([(d - anchor_d).days / 365.25 for d in x_dates])
    dlog = np.array([_logflop_at(d) - logflop_now for d in x_dates])

    # Monte-Carlo over the three uncertainties the section already quantifies.
    s_lo, s_mid, s_hi = sorted([share_lo, share_mid, share_hi])
    if s_hi - s_lo < 1e-6:
        s_lo, s_hi = s_lo - 0.05, s_hi + 0.05
    s_mid = min(max(s_mid, s_lo), s_hi)

    N = N_SAMPLES
    share = np.random.triangular(s_lo, s_mid, s_hi, N)          # physical/algo mix
    pace = np.clip(np.random.normal(1.0, 0.12, N), 0.65, 1.35)  # overall pace
    cmult = np.random.triangular(0.5, 1.0, 1.15, N)             # compute delivery

    coef_phys = (share * obs_slope * pace / g_recent * cmult)[:, None]
    coef_algo = ((1.0 - share) * obs_slope * pace)[:, None]
    traj = eci_now + coef_phys * dlog[None, :] + coef_algo * dt_yrs[None, :]

    pct = _pctiles(traj, (5, 10, 25, 50, 75, 90, 95))

    base = '#6A3D9A'
    r, g, b = int(base[1:3], 16), int(base[3:5], 16), int(base[5:7], 16)
    fig = go.Figure()
    _dc_add_projection_band(fig, today, horizon, label=_CC_PROJECTED)

    # Decompose the median line into its two engines. The physical-compute
    # contribution is the median compute coefficient × the projected Δlog FLOP
    # (so it curves with the buildout); the rest, back down to today's anchor, is
    # the algorithmic-efficiency contribution. Split so the two stacked regions
    # sum exactly to the median line.
    coef_phys_med = float(np.median(coef_phys))
    phys_contrib = coef_phys_med * dlog
    algo_top = list(pct[50] - phys_contrib)           # anchor + algorithmic only
    base_y = [eci_now] * len(x_dates)
    fig.add_trace(go.Scatter(
        x=x_dates + x_dates[::-1], y=algo_top + base_y[::-1],
        fill='toself', fillcolor='rgba(31,119,180,0.22)', line=dict(width=0),
        name='Algorithmic component', hoverinfo='skip', showlegend=True))
    fig.add_trace(go.Scatter(
        x=x_dates + x_dates[::-1], y=list(pct[50]) + algo_top[::-1],
        fill='toself', fillcolor='rgba(214,39,40,0.22)', line=dict(width=0),
        name='Compute component', hoverinfo='skip', showlegend=True))

    bands = [
        (pct[5], pct[95], f'rgba({r},{g},{b},0.08)', '90% CI'),
        (pct[10], pct[90], f'rgba({r},{g},{b},0.16)', '80% CI'),
        (pct[25], pct[75], f'rgba({r},{g},{b},0.26)', '50% CI'),
    ]
    for lo, hi, color, label in bands:
        fig.add_trace(go.Scatter(
            x=x_dates + x_dates[::-1], y=list(hi) + list(lo[::-1]),
            fill='toself', fillcolor=color, line=dict(width=0),
            name=label, hoverinfo='skip', showlegend=True))
    metr_cd = [[fmt_hrs(_eci_to_metr_p50_min(s)[0] / 60),
                fmt_hrs(_eci_to_metr_p80_min(s)[0] / 60)] for s in pct[50]]
    fig.add_trace(go.Scatter(
        x=x_dates, y=list(pct[50]), mode='lines',
        line=dict(color=base, width=2.5, dash='dash'),
        name='Median projection', customdata=metr_cd,
        hovertemplate='%{x|%b %Y}<br>ECI %{y:.0f}'
                      '<br>METR p50 ≈ %{customdata[0]}'
                      '<br>METR p80 ≈ %{customdata[1]}<extra></extra>'))
    # Historical frontier ECI points for context (true running-max frontier).
    fr = [m for m in eci_all if m.get('is_frontier')] or \
        [m for m in cc_rows if m.get('is_eci_frontier')]
    fr_get = (lambda m: (m.get('eci_score', m.get('eci')),
                         m.get('display_name') or m.get('name', '')))
    # Drop Claude 3 Sonnet (an early, low frontier point that stretches the axis).
    fr = [m for m in fr if 'claude 3 sonnet' not in fr_get(m)[1].lower()]
    fig.add_trace(go.Scatter(
        x=[m['date'] for m in fr], y=[fr_get(m)[0] for m in fr], mode='lines+markers',
        line=dict(color='#888', width=1.5),
        marker=dict(size=6, color=base, line=dict(color='white', width=0.5)),
        text=[f"{pretty(fr_get(m)[1])}<br>ECI {fr_get(m)[0]:.0f}" for m in fr],
        hoverinfo='text', name='ECI frontier (actual)'))
    fig.update_layout(
        height=460, plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=55, r=20, t=20, b=40), font=dict(color='#222222'),
        legend=dict(font=dict(size=11, color='#222'), x=0.01, y=0.99,
                    bgcolor='rgba(255,255,255,0.75)', bordercolor='#DDD',
                    borderwidth=1),
        xaxis=dict(gridcolor='rgba(0,0,0,0.12)', range=[datetime(2024, 1, 1),
                   horizon], tickfont=dict(color='#222'),
                   title_font=dict(color='#222')),
        yaxis=dict(title_text="Frontier ECI score", gridcolor='rgba(0,0,0,0.12)',
                   tickfont=dict(color='#222'), title_font=dict(color='#222')))
    st.plotly_chart(fig, width="stretch")
    phys_end = float(phys_contrib[-1])
    algo_end = float(pct[50][-1] - eci_now - phys_end)
    _fn_caption(
        f"The median rise splits into algorithms (~{algo_end:.0f} ECI by "
        f"end-{horizon.year}, the blue band) and physical compute "
        f"(~{phys_end:.0f}, the red band on top). Compute is the thinner, "
        "decelerating slice.",
        ("the blue band", "The algorithmic-efficiency contribution: a straight "
                          "climb at a constant per-year rate."),
        ("the red band", "The physical-compute contribution, which curves as it "
                         "rides the projected compute frontier and flattens as "
                         "the buildout matures."))

    # Year-end milestone cards, each with its estimated METR p50 horizon.
    _ms_years = list(range(today.year, horizon.year + 1))
    cols = st.columns(len(_ms_years))
    for col, yr in zip(cols, _ms_years):
        target = datetime(yr, 12, 31)
        j = min(range(len(x_dates)), key=lambda i: abs((x_dates[i] - target).days))
        col.metric(f"End {yr}", f"ECI {pct[50][j]:.0f}",
                   f"{pct[10][j]:.0f}–{pct[90][j]:.0f} (80%)")
        p50_c = _eci_to_metr_p50_min(pct[50][j])[0]
        p50_lo = _eci_to_metr_p50_min(pct[10][j])[0]
        p50_hi = _eci_to_metr_p50_min(pct[90][j])[0]
        p80_c = _eci_to_metr_p80_min(pct[50][j])[0]
        p80_lo = _eci_to_metr_p80_min(pct[10][j])[0]
        p80_hi = _eci_to_metr_p80_min(pct[90][j])[0]
        col.markdown(
            f"<div style='font-size:0.72em; color:#888; margin-top:-0.4em;'>"
            f"METR p50 ≈ {fmt_hrs(p50_c / 60)}<br>"
            f"({fmt_hrs(p50_lo / 60)}–{fmt_hrs(p50_hi / 60)}, 80%)<br>"
            f"METR p80 ≈ {fmt_hrs(p80_c / 60)}<br>"
            f"({fmt_hrs(p80_lo / 60)}–{fmt_hrs(p80_hi / 60)}, 80%)</div>",
            unsafe_allow_html=True)

    # Quarter-by-quarter table.
    with st.expander("Quarterly ECI projection table"):
        tmd = ["| Quarter | ECI | METR p50 | METR p80 |",
               "|---|---|---|---|"]
        for i, d in enumerate(x_dates):
            if i == 0:
                continue
            q = (d.month - 1) // 3 + 1
            p50_c = fmt_hrs(_eci_to_metr_p50_min(pct[50][i])[0] / 60)
            p50_lo = fmt_hrs(_eci_to_metr_p50_min(pct[10][i])[0] / 60)
            p50_hi = fmt_hrs(_eci_to_metr_p50_min(pct[90][i])[0] / 60)
            p80_c = fmt_hrs(_eci_to_metr_p80_min(pct[50][i])[0] / 60)
            p80_lo = fmt_hrs(_eci_to_metr_p80_min(pct[10][i])[0] / 60)
            p80_hi = fmt_hrs(_eci_to_metr_p80_min(pct[90][i])[0] / 60)
            tmd.append(
                f"| {d.year} Q{q} | "
                f"**{pct[50][i]:.0f}** ({pct[10][i]:.0f}–{pct[90][i]:.0f}) | "
                f"{p50_c} ({p50_lo}–{p50_hi}) | "
                f"{p80_c} ({p80_lo}–{p80_hi}) |")
        st.markdown("\n".join(tmd))
        st.caption("Each cell shows the median with its 80% band in parentheses.")

    _fn_caption(
        "Frontier ECI = an anchor plus compute growth plus a constant "
        "algorithmic term, sampled over its inputs, with METR horizons read off "
        "the ECI bridge. Order-of-magnitude, not a promise.",
        ("an anchor plus compute growth", "Today's anchor + physical-compute "
                                          f"growth (its share of ~{obs_slope:.0f} "
                                          "ECI/yr, scaled to the projected "
                                          "compute path so it decelerates with "
                                          "the buildout)."),
        ("sampled over its inputs", f"The physical/algo mix ({s_lo*100:.0f}"
                                    f"\u2013{s_hi*100:.0f}%), compute delivery "
                                    "(\u00d70.5\u20131.15 of plan) and pace "
                                    "(\u00b112%)."),
        ("the ECI bridge", "Org-neutral fits p50_min = 2^(0.24\u00b7ECI "
                           "\u2212 28.68) and p80_min = 2^(0.23\u00b7ECI "
                           "\u2212 29.95); their ranges track the ECI 80% band, "
                           "not the fits' own."),
        ("not a promise", "This extrapolates the historical linear ECI trend: no "
                          "paradigm shift, no compute wall, and ECI still "
                          "meaning something at these levels."))


def _cc_us_vs_china(cc_rows, today, horizon=datetime(2029, 12, 31),
                    run_key='train_flop', run_days=_DAYS_2MO, how_to_read=None):
    """Section 4: the US-China frontier read through the compute lens.

    The honest headline is a *mismatch of scale*: the US holds a training-compute
    lead of orders of magnitude, but only a single-digit ECI lead. China closed
    most of the gap in one 2023 burst; since 2024 the US has edged back ahead
    slowly. Returns to compute are modest and algorithmic progress diffuses
    across the field, so a huge compute gap buys only a small, slowly-widening
    capability gap. We commit to the since-2024 regime and show the full-record /
    2025-only windows as the band, because the trend's sign depends on which you
    pick.
    """
    st.subheader("US vs. China")

    eci_all = load_eci_frontier(mtime=_eci_mtime())
    us_fr = _cc_country_frontier(eci_all, 'United States of America')
    cn_fr = _cc_country_frontier(eci_all, 'China')
    us_cf, g_us = _cc_country_compute_frontier(cc_rows, 'United States of America')
    cn_cf, g_cn = _cc_country_compute_frontier(cc_rows, 'China')
    if len(us_fr) < 2 or len(cn_fr) < 2 or g_us is None or g_cn is None:
        st.info("Not enough country-tagged ECI/compute history to compare.")
        return

    us_best = max(us_fr, key=lambda x: x[1])
    cn_best = max(cn_fr, key=lambda x: x[1])
    gap_now = us_best[1] - cn_best[1]
    mo_now = _eci_months_behind(us_fr, cn_best[1], cn_best[0])
    # The cards above quote the records; projections start from the blend.
    us_anc, cn_anc = _cc_frontier_anchor(us_fr), _cc_frontier_anchor(cn_fr)

    # ── Compute: largest *actual* runs (grounded, Epoch per-model) vs cluster
    # *capacity* (US measured from buildout; China estimated from its chips). ──
    # Actual-run frontiers are us_cf / cn_cf (Epoch's per-model estimates). The
    # headline gap is run-to-run.
    us_run_lf, cn_run_lf = us_cf[-1][1], cn_cf[-1][1]
    run_gap_oom = us_run_lf - cn_run_lf

    # US capacity = Epoch's data-center buildout (the largest cluster's training
    # capacity over the sidebar's run window); its recent-built vs planned
    # segments give the forward range.
    dc_fr, g_us_lo, g_us_hi = _cc_us_compute_band(today, horizon, run_key,
                                                  run_days)
    # Keep every buildout point within the chart window — including the announced
    # megaclusters years out (Colossus 2, Hyperion, Stargate…) — so the labeled
    # line rides the real announced buildout to ~2029, not a flat extrapolation.
    us_cap_hist = [(d, np.log10(v), n, sd) for d, v, n, sd in dc_fr if d <= horizon]
    us_cap_lf = next(lf for d, lf, n, sd in reversed(us_cap_hist) if d <= today)
    us_cap_end_d, us_cap_end_lf = us_cap_hist[-1][0], us_cap_hist[-1][1]
    # China capacity = its largest *demonstrated* run + modest single-cluster
    # headroom, anchored at the last run so the fan connects to the data.
    # run_extra scales the band by the run-window ratio so both countries'
    # ceilings share the assumption (zero at the 2-month default).
    g_cn_lo, g_cn_hi = _CC_CN_COMPUTE_LO, _CC_CN_COMPUTE_HI
    run_extra = float(np.log10(run_days / _DAYS_2MO))
    cn_cap_d = cn_cf[-1][0] - _CC_RUN_COMPLETION_LAG
    cn_cap_apex_lo = cn_run_lf + run_extra
    cn_cap_apex_hi = cn_run_lf + _CC_CN_CAPACITY_HEADROOM_OOM + run_extra
    d_yrs = (today - cn_cap_d).days / 365.25
    cn_cap_lo_lf = cn_cap_apex_lo + g_cn_lo * d_yrs     # capacity range at today
    cn_cap_hi_lf = cn_cap_apex_hi + g_cn_hi * d_yrs

    # ECI projection: derived from compute (Chart A growth) + shared algorithmic
    # progress. a_partial = ECI per ×10 compute; b_algo = shared ECI/yr at fixed
    # compute (methods diffuse). Each country's ECI slope = a_partial·g + b_algo.
    # Frontier projections use the frontier-grade coefficient pair — the
    # all-model fit's b_time is inflated by distillation among followers,
    # which the frontier cannot use, so the refit (near-frontier ECI at
    # frontier-scale compute, full-window frontier) runs ~2–3 ECI/yr slower
    # at fixed compute. The pooled fit is the fallback when the refit is too
    # thin.
    a_partial, b_algo = _cc_pooled_decomp(cc_rows)
    fgm = _cc_frontier_grade_algo(
        cc_rows, load_eci_frontier(mtime=_eci_mtime(), full_window=True))
    if fgm:
        a_partial, b_algo = fgm['a_partial'], fgm['b_time']
    # Build-up rates, then each scaled to its own country's observed slope.
    k_us = _cc_rate_calibration(
        us_fr, b_algo + a_partial * 0.5 * (g_us_lo + g_us_hi))
    k_cn = _cc_rate_calibration(
        cn_fr, b_algo + a_partial * 0.5 * (g_cn_lo + g_cn_hi))
    us_eci_slo = k_us * (b_algo + a_partial * g_us_lo)
    us_eci_shi = k_us * (b_algo + a_partial * g_us_hi)
    cn_eci_slo = k_cn * (b_algo + a_partial * g_cn_lo)
    cn_eci_shi = k_cn * (b_algo + a_partial * g_cn_hi)
    us_eci_smid = 0.5 * (us_eci_slo + us_eci_shi)
    cn_eci_smid = 0.5 * (cn_eci_slo + cn_eci_shi)

    # Each side climbs from its own last frontier model, not from today.
    gap_end = ((us_anc[1] + us_eci_smid * (horizon - us_anc[0]).days / 365.25)
               - (cn_anc[1] + cn_eci_smid * (horizon - cn_anc[0]).days / 365.25))
    def _gap_months(pts):
        return (pts / us_eci_smid * 12.0) if us_eci_smid > 0 else float('nan')
    mo_now, mo_end = _gap_months(gap_now), _gap_months(gap_end)
    _mo_help = (f"Months = the gap in points \u00f7 the US frontier's projected "
                f"climb, {us_eci_smid:.1f} ECI a year, the same conversion on "
                "both cards.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Compute gap (largest actual run)",
              f"~{10 ** run_gap_oom:.0f}×",
              f"{run_gap_oom:.1f} OOM, US ahead", delta_color="off",
              help="The largest runs Epoch estimates each country has "
                   "actually trained. The Pacing tab compares capacity "
                   "instead (the largest run each side's clusters could "
                   "train, sites abroad included), a much smaller gap.")
    c2.metric("ECI gap today", f"{gap_now:.0f} pts",
              f"~{_pc_span(mo_now, 0)} behind", delta_color="off", help=_mo_help)
    # The end-year gap is the takeoff's, the model the frontier chart below runs.
    day = today.replace(hour=0, minute=0, second=0, microsecond=0)
    run = _tk_run_seeded(day)
    cn = (_cn_tk_run(today, run)
          if isinstance(run, dict) and "error" not in run else None)
    if cn is not None:
        yrs = cn["years"]
        # The last month on or before the horizon, so the label keeps its year.
        k = max(int(np.searchsorted(yrs, (horizon - day).days / 365.25, side="right")) - 1, 0)
        g = cn["us_paths"][:, k] - cn["paths"][:, k]
        g_lo, g_mid, g_hi = np.quantile(g, [.1, .5, .9])
        at = day + timedelta(days=float(yrs[k]) * 365.25)
        c3.metric(f"ECI gap end-{at.year} (takeoff)", f"~{g_mid:.0f} pts",
                  f"{g_lo:.0f} to {g_hi:.0f} pts (80%)", delta_color="off",
                  help="Each US scenario's trained frontier less its Chinese twin's at "
                       "the year's end, under the Takeoff tab's model (the chart "
                       "below): median and middle 80%. In points, not months: once "
                       "AI automates research the US's pace is no longer today's, "
                       "so today's months-per-point no longer converts them.")
    else:
        c3.metric(f"ECI gap end-{horizon.year} (trend)", f"~{gap_end:.0f} pts",
                  f"~{_pc_span(mo_end, 0)} behind", delta_color="off", help=_mo_help)

    # ── Chart A: actual training runs (grounded) vs cluster capacity (est.) ────
    figc = go.Figure()
    _dc_add_projection_band(figc, today, horizon)

    # Project a capacity band forward: the [lo,hi] level uncertainty at the anchor
    # grows with the [g_lo,g_hi] rate uncertainty (so a wide band stays wide).
    def _cap_cone(anchor_d, lo_lf, hi_lf, g_lo, g_hi, rgb):
        yrs = (horizon - anchor_d).days / 365.25
        r, gg, bb = rgb
        figc.add_trace(go.Scatter(
            x=[anchor_d, horizon, horizon, anchor_d], mode='lines',
            y=[10.0 ** lo_lf, 10.0 ** (lo_lf + g_lo * yrs),
               10.0 ** (hi_lf + g_hi * yrs), 10.0 ** hi_lf],
            fill='toself', fillcolor=f'rgba({r},{gg},{bb},0.10)', line=dict(width=0),
            hoverinfo='skip', showlegend=False))

    # GROUNDED — largest actual estimated training runs (Epoch per-model), dated
    # at estimated training completion (release − ~1mo) so they line up with the
    # run-completion-dated capacity frontier.
    for cf, col, label in ((us_cf, '#1F77B4', 'US runs (Epoch est.)'),
                           (cn_cf, '#D62728', 'China runs (Epoch est.)')):
        figc.add_trace(go.Scatter(
            x=[d - _CC_RUN_COMPLETION_LAG for d, lf, s, n in cf],
            y=[10.0 ** lf for d, lf, s, n in cf],
            mode='lines+markers', line=dict(color=col, width=2.5),
            marker=dict(size=6, color=col, line=dict(color='white', width=0.5)),
            text=[f"<b>{n}</b><br>{_logop_lbl(lf)} &nbsp; ECI {s:.0f}<br>"
                  f"Released {d:%b %Y}<br><i>plotted at est. training completion "
                  f"(−{_CC_RUN_COMPLETION_LAG.days / 30.44:.1f}mo)</i>"
                  for d, lf, s, n in cf],
            hoverinfo='text', name=label))

    # ESTIMATED — cluster capacity ceilings (what the biggest cluster could
    # train), drawn faded/dashed so they read as estimates, not runs.
    # Hover dates come from `sd` — the date the leading site SET the record (a
    # fixed expansion) — not the running x-date, so they don't drift month to month.
    figc.add_trace(go.Scatter(
        x=[d for d, lf, n, sd in us_cap_hist],
        y=[10.0 ** lf for d, lf, n, sd in us_cap_hist],
        mode='lines', line=dict(color='#1F77B4', width=1.5, dash='dash'),
        opacity=0.7, name='US capacity (buildout)',
        text=[f"<b>{n}</b><br>{_logop_lbl(lf)} ({run_days // 30}-mo run)<br>"
              f"{_dc_milestone_dates(sd, run_days, run_days)}"
              for d, lf, n, sd in us_cap_hist],
        hoverinfo='text'))
    # US capacity fan emanates from the last US *run* (not the DC line): lower edge
    # at the run, upper edge +the run→announced-capacity gap, growing at the
    # buildout rate. The announced DC line falls inside it.
    us_run_d = us_cf[-1][0] - _CC_RUN_COMPLETION_LAG
    us_headroom = us_cap_lf - us_run_lf
    _cap_cone(us_run_d, us_run_lf, us_run_lf + us_headroom, g_us_lo, g_us_hi,
              (31, 119, 180))
    # China capacity fan: lower edge anchored at its largest demonstrated run (so
    # it connects to the last red dot), upper edge +headroom; fans by growth range.
    figc.add_trace(go.Scatter(
        x=[today, today], y=[10.0 ** cn_cap_lo_lf, 10.0 ** cn_cap_hi_lf],
        mode='lines', line=dict(color='#D62728', width=7), opacity=0.3,
        hoverinfo='skip', name='China capacity (est.)'))
    _cap_cone(cn_cap_d, cn_cap_apex_lo, cn_cap_apex_hi, g_cn_lo, g_cn_hi, (214, 39, 40))

    _widen_x = 10 ** (0.5 * (g_us_lo + g_us_hi) - 0.5 * (g_cn_lo + g_cn_hi))
    _widen_phrase = (
        f"the gap keeps widening, about {_widen_x:.1f}\u00d7 a year at the mid rates"
        if _widen_x >= 1.05 else
        f"the gap narrows, about {1 / _widen_x:.1f}\u00d7 a year at the mid rates"
        if _widen_x <= 1 / 1.05 else "the gap holds roughly steady at the mid rates")
    figc.update_layout(
        height=420, plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=70, r=20, t=20, b=40), font=dict(color='#222222'),
        legend=dict(font=dict(size=11, color='#222'), x=0.01, y=0.99,
                    bgcolor='rgba(255,255,255,0.75)', bordercolor='#DDD',
                    borderwidth=1),
        xaxis=dict(gridcolor='rgba(0,0,0,0.12)',
                   range=[datetime(2023, 1, 1), horizon],
                   tickfont=dict(color='#222'), title_font=dict(color='#222')),
        yaxis=dict(gridcolor='rgba(0,0,0,0.12)'))
    _cc_logop_yaxis(figc, "Training compute (log₁₀ OP)")
    st.plotly_chart(figc, width="stretch")
    if how_to_read is not None:   # the tab's method notes, under its main chart
        with st.expander("How to read this"):
            how_to_read()
    _fn_caption(
        f"<b>Solid</b> = largest actual runs Epoch estimates: "
        f"~{_logop_lbl(us_run_lf)} (US) vs ~{_logop_num(cn_run_lf)} (China), a "
        f"<b>~{10 ** run_gap_oom:.0f}\u00d7 ({run_gap_oom:.1f} OOM)</b> gap. "
        f"<b>Dashed/shaded</b> = capacity, the largest single cluster's "
        f"{run_days // 30}-month run \u2014 and {_widen_phrase}.",
        (f"~{_logop_lbl(us_run_lf)} (US)",
         f"Capacity ~{_logop_lbl(us_cap_lf)} today, riding announced "
         f"megaclusters (Stargate, Hyperion\u2026) to "
         f"~{_logop_num(us_cap_end_lf)} by {us_cap_end_d.year}. Recent US frontier "
         "models use less than the record run (GPT-5 ~25.8) \u2014 efficiency, "
         "not bigger runs."),
        (f"~{_logop_num(cn_run_lf)} (China)",
         f"Capacity ~{_logop_num(cn_cap_lo_lf)}\u2013"
         f"{_logop_num(cn_cap_hi_lf)} (estimated): plenty of chips (smuggled "
         "NVIDIA + domestic Ascend), but too dispersed and its networking too "
         "export-controlled to fuse into one run."),
        (_widen_phrase,
         f"Capacity grows {10 ** g_us_lo:.1f}\u2013{10 ** g_us_hi:.1f}"
         f"\u00d7/yr (US, measured) vs ~{10 ** g_cn_lo:.1f}\u2013"
         f"{10 ** g_cn_hi:.1f}\u00d7/yr (China). Run points are dated at "
         "estimated training completion (release \u2212 ~1mo) to align with the "
         f"+{run_days // 30}mo capacity line."))

    # Cross-check the growth assumptions against the Data Centers tab's
    # by-country engine, so the two tabs' China stories stay reconciled.
    chk = _cc_country_pace_check(today)
    chk_us, chk_ca, chk_cd = (chk.get(k) for k in
                              (_DC_CTY_US, _DC_CTY_CN_ACCESS, _DC_CTY_CN_DOMESTIC))
    if chk_us or chk_ca or chk_cd:
        bits = []
        if chk_us:
            bits.append(f"US ×{10 ** chk_us['g']:.1f}/yr")
        if chk_cd:
            bits.append(f"China domestic ×{10 ** chk_cd['g']:.1f}/yr")
        if chk_ca:
            bits.append(f"China-accessible ×{10 ** chk_ca['g']:.1f}/yr "
                        "(a from-zero ramp, runs hot)")
        _fn_caption(
            "Cross-checked against the [Data Centers "
            "tab](?tab=datacenters)'s by-country engine.",
            ("Cross-checked", f"That engine fits the catalogued *buildings* at "
                      f"{'; '.join(bits)}. The China band above is a hand-set claim "
                      "about the largest *coherent* run \u2014 fusing dispersed "
                      "chips is the export-controlled step \u2014 kept at or below "
                      "those paces; a refresh that undercuts it forces a retarget."))

    _cc_render_takeoff(cn, run, today, horizon)


def _cc_companies_fig(rows):
    """Horizontal stacked bars, largest on top: at home, then rented abroad;
    a range as an error bar on the total."""
    rr = rows[::-1]
    names = [r['name'] for r in rr]
    fig = go.Figure()
    for key, label in (("lab", "US AI lab"),
                       ("firm", "Chinese company, in China"),
                       ("rest", "China, company unknown")):
        xs = [r['home'] / 1e6 if r['kind'] == key else 0.0 for r in rr]
        if not any(xs):
            continue
        fig.add_trace(go.Bar(
            y=names, x=xs, orientation='h', name=label,
            marker=dict(color=_CC_CO_COLORS[key]),
            customdata=[r['note'] for r in rr],
            hovertemplate="%{y}: %{x:,.2f}M H100e<br>%{customdata}<extra>"
                          + label + "</extra>"))
    if any(r['abroad'] for r in rr):
        fig.add_trace(go.Bar(
            y=names, x=[r['abroad'] / 1e6 for r in rr], orientation='h',
            name="Rented outside China",
            marker=dict(color=_CC_CO_COLORS["abroad"]),
            hovertemplate="%{y}: %{x:,.2f}M H100e rented outside China"
                          "<extra></extra>"))
    rng = [r for r in rr if r['rng']]
    if rng:
        fig.add_trace(go.Scatter(
            y=[r['name'] for r in rng], x=[r['total'] / 1e6 for r in rng],
            mode='markers', marker=dict(size=1, color='rgba(0,0,0,0)'),
            name="90% range", showlegend=False, hoverinfo='skip',
            error_x=dict(type='data', symmetric=False, color='#555555',
                         thickness=1.2, width=4,
                         array=[(r['rng'][1] - r['total']) / 1e6 for r in rng],
                         arrayminus=[(r['total'] - r['rng'][0]) / 1e6
                                     for r in rng])))
    for r in rr:
        end = max(r['rng'][1], r['total']) if r['rng'] else r['total']
        fig.add_annotation(x=end / 1e6, y=r['name'], xanchor='left',
                           showarrow=False, xshift=4,
                           text=_cn_src_total_label(r['total']),
                           font=dict(size=10, color='#444444'))
    fig.update_layout(
        barmode='stack', height=max(260, 30 * len(rows) + 110),
        plot_bgcolor='white', paper_bgcolor='white', font=dict(color='#222222'),
        margin=dict(l=10, r=40, t=10, b=40),
        legend=dict(orientation='h', y=-0.15, font=dict(size=11, color='#222222')),
        xaxis=dict(title_text="AI compute at end-2025 (M H100e)",
                   gridcolor='rgba(0,0,0,0.12)', tickfont=dict(color='#222222'),
                   title_font=dict(color='#222222')),
        yaxis=dict(tickfont=dict(color='#222222'), automargin=True))
    return fig


def _cc_largest_sites_fig(today):
    """Each company's largest site at end-2025 and today; a company with none
    catalogued says so."""
    cos = _cc_site_companies(today)[::-1]
    names = [n for n, _us in cos]
    colors = [_CC_CO_COLORS["lab" if u else "firm"] for _n, u in cos]
    fig = go.Figure()
    for as_of, label, op in ((_CC_CO_AS_OF, "End of 2025", 1.0),
                             (today, "Today", 0.45)):
        big = _cc_largest_sites(datasets.dc_all(), as_of)
        got = [big.get(_CC_SITE_PARTY.get(n, n)) for n in names]
        fig.add_trace(go.Bar(
            y=names, x=[g[0] / 1e6 if g else 0.0 for g in got], orientation='h',
            name=label, marker=dict(color=colors, opacity=op),
            customdata=[f"{g[1]} ({g[2]})" if g else "none in Epoch's catalogue"
                        for g in got],
            hovertemplate="%{y}: %{x:,.2f}M H100e<br>%{customdata}<extra>"
                          + label + "</extra>"))
    now = _cc_largest_sites(datasets.dc_all(), today)
    shared = {dc['name'] for dc in datasets.dc_all() if len(dc.get('users') or []) > 1}
    for n in names:
        g = now.get(_CC_SITE_PARTY.get(n, n))
        fig.add_annotation(x=(g[0] / 1e6) if g else 0, y=n, xanchor='left',
                           showarrow=False, xshift=4,
                           text=((g[1] + (" (shared)" if g[1] in shared else ""))
                                 if g else "none catalogued"),
                           font=dict(size=10, color='#444444'))
    fig.update_layout(
        barmode='group', height=max(260, 34 * len(names) + 110),
        plot_bgcolor='white', paper_bgcolor='white', font=dict(color='#222222'),
        margin=dict(l=10, r=40, t=10, b=40), bargap=0.25,
        showlegend=False,
        xaxis=dict(title_text="Largest single site (M H100e)",
                   gridcolor='rgba(0,0,0,0.12)', tickfont=dict(color='#222222'),
                   title_font=dict(color='#222222')),
        yaxis=dict(tickfont=dict(color='#222222'), automargin=True))
    return fig


def _render_cc_largest_sites(today):
    """Under *Compute by company*: the largest single site each company can
    use, end of 2025 and today, from Epoch's data-center catalogue."""
    st.markdown(f"**{_CC_SITE_HEAD}**")
    us, cn, johor = _cc_site_gap(today)
    text = (f"Today the biggest site a US lab has to itself is {us[1]} "
            f"({us[0] / 1e6:.1f}M H100e, {us[3]}); the biggest any Chinese "
            f"company can use is {cn[1]} ({cn[0] / 1e3:,.0f}k, {cn[3]}, in "
            f"{cn[2]}), {us[0] / cn[0]:.1f}\u00d7 smaller.")
    if johor and johor[0] > cn[0]:
        text += (f" If {cn[3]} had all of {johor[1]} in {johor[2]} "
                 f"({johor[0] / 1e3:,.0f}k), where no tenant is recorded, the "
                 f"gap would be {us[0] / johor[0]:.1f}\u00d7.")
    text += (" One training run can only use what is networked together, so "
             "this matters as much as the totals. Faded bars are today, solid "
             "ones the end of 2025.")
    _fn_caption(
        text,
        ("can use", "Epoch's data-center catalogue: a site counts for every "
                    "company Epoch lists as using it, or its owner when none "
                    "is listed; a site with no recorded user counts for no "
                    "one. The chart counts a shared site in full for each "
                    "user and marks it (shared): Anthropic and SpaceXAI both "
                    "get Colossus 2, though one run probably could not use "
                    "all of it."),
        ("where no tenant is recorded", "Reports name ByteDance as the "
                    "campus's largest customer. The app's other China charts "
                    "assume Chinese firms can use 30% of it for one run "
                    "(CHINA_COMPUTE_JUDGMENTS.md \u00a77), less than "
                    "ByteDance's own Malaysian site."))
    st.plotly_chart(_cc_largest_sites_fig(today), width="stretch")


def _render_cc_companies(today):
    """*Compute by company*: US labs and Chinese companies side by side at
    end-2025 (`_cc_companies`), the view picked by `cc_co_view`."""
    st.subheader(_CC_CO_HEAD)
    if st.session_state.get("cc_co_view") not in _CC_CO_VIEWS:
        st.session_state.pop("cc_co_view", None)
    view = st.radio(
        "Show China as", _CC_CO_VIEWS, horizontal=True,
        index=_CC_CO_VIEWS.index(_CC_DEFAULTS["cc_co_view"]), key="cc_co_view",
        help="Published numbers only: a Chinese company gets a bar only where "
             "someone has published a figure for it; the rest is one grey bar. "
             "Best guess by company: we split all of China's compute "
             "between companies ourselves. China as one country: one bar for "
             "all of China, the way it is usually discussed.")
    rows = _cc_companies(view)
    notes = [("H100e", "End of 2025, the latest date with figures for both "
                       "countries. US labs: Epoch's estimate of the compute each "
                       "lab uses (for Google DeepMind, its share of Google's "
                       "chips), with a 90% range. China: the total from the "
                       "sources chart below, in China plus rented outside it. "
                       "The cards above are for today, so China's total there "
                       "is higher.")]
    if view == _CC_CO_VIEWS[1]:
        notes.append(("best guess", "Our own split of China's chips in China, "
                      "based on each company's 2025 spending on data centers, "
                      "what the state telecoms report, and Epoch's mapped "
                      "sites. Chips rented outside China are split by the "
                      "reported rental deals. The ranges show how uncertain "
                      "each company's share is."))
    _fn_line(_cc_companies_lead(view, rows), *notes)
    st.plotly_chart(_cc_companies_fig(rows), width="stretch")
    owners = [r for r in load_company_compute(_co_mtime())
              if r['basis'] == 'owners']
    _fn_caption(
        "Companies, not countries, own compute, and they rent it across "
        "borders. Anthropic and OpenAI own almost none of theirs; they rent it "
        "from cloud providers. Chinese companies rent chips abroad that export "
        "controls stop them buying at home. Chinese bars include chips a "
        "company rents out to others, so they are on the generous side.",
        ("cloud providers",
         "Epoch's AI chip owners at end-2025: " + ", ".join(
             f"{r['company']} {r['h100e'] / 1e6:.1f}M" for r in owners)
         + " H100e."),
        ("rent chips abroad", "The Substrate (May 2026): ByteDance ~611k H100e "
                        "(91k reported, 520k inferred from a reported "
                        "budget it disputes), Tencent ~51k."),
        ("on the generous side", "No one has split Alibaba's or Tencent's "
                          "chips between their own AI work and their cloud "
                          "customers. The best guess moves what Moonshot, "
                          "Zhipu and MiniMax rent into their own bars; other "
                          "customers stay with the cloud. Counted that way, "
                          "Google would be all its chips, not DeepMind's "
                          "slice."))
    _render_cc_largest_sites(today)


def _render_cc_compute_sources():
    """China's AI compute by source, added each year and installed, 2022-2030.

    Stacked bars from `load_china_compute_sources` plus `_cn_src_projection`;
    projected years are faded, our own numbers hatched, and every hover
    carries its range and basis.
    """
    st.subheader(_CC_SOURCES_HEAD)
    data = load_china_compute_sources(_cn_src_mtime())
    proj = _cn_src_projection(data)
    flow = {**data["flow"], **proj["flow"]}
    stock = {**data["stock"], **proj["stock"]}
    years = list(flow)
    last_actual = max(p for p in years
                      if flow[p]["domestic"][3] == "measured")
    end = years[-1]
    sh = {y: _cn_smuggled_share(flow[y]) for y in years}
    in_cn = sum(flow[last_actual][k][0] for k in _CN_SRC_IN_CHINA)
    _smg = flow[last_actual]['smuggled']
    # The share at each end of the smuggled interval, the rest held at its median.
    _sh_lo, _sh_hi = (s / (in_cn - _smg[0] + s) for s in (_smg[1], _smg[2]))
    _fn_line(
        f"In {last_actual}, smuggled chips were **~{sh[last_actual]:.0%}** "
        "of the compute China added at home "
        f"({flow[last_actual]['smuggled'][0] / 1e3:,.0f}k of "
        f"{in_cn / 1e6:.2f}M H100e). IFP has that falling to "
        f"~{sh['2026']:.0%} in 2026 as Huawei's output and legal sales "
        f"grow, and on our projection it is ~{sh[end]:.0%} by {end}.",
        ("smuggled chips", "Epoch's median, with a 90% interval of "
                           f"{flow[last_actual]['smuggled'][1] / 1e3:,.0f}k"
                           f"\u2013{flow[last_actual]['smuggled'][2] / 1e6:.1f}"
                           f"M H100e: the share could be anywhere from about "
                           f"{_frac_words(_sh_lo)} to {_frac_words(_sh_hi)}."),
        ("IFP", "Fist, Adamson & Pilz (Oct 2026), stocks by channel for "
                "end-2026 and end-2027. Legal sales there include ~100k "
                "H200s and ~344k H100e of RTX gaming and workstation cards "
                "in 2026."),
        ("our projection", _cn_src_proj_note()))
    xs = years
    split = years.index(last_actual) + 0.5

    def _fig(rows_by_year, title):
        fig = go.Figure()
        for key, label, color in _CN_SOURCES:
            vals, cd, pat, op = [], [], [], []
            for y, rows in rows_by_year.items():
                v, lo, hi, basis = rows[key]
                words, alpha, hatch = _CN_SRC_BASIS[basis]
                tot = sum(r[0] for r in rows.values())
                vals.append(v / 1e6)
                pat.append('/' if hatch else '')
                op.append(alpha)
                if basis == "none":
                    cd.append("No estimate before 2024")
                    continue
                rng = (f"<br>range {lo / 1e6:,.2f}\u2013{hi / 1e6:,.2f}M"
                       if hi > lo else "")
                cd.append(f"{v / 1e6:,.2f}M H100e ({v / tot:.0%} of the bar)"
                          f"{rng}<br>{words}")
            # The legend shows each channel plain, from a zero-height bar in
            # its group; the data bar's swatch would take its first year's
            # hatch or fade (`test_the_legend_keys_channels_and_bases_apart`).
            fig.add_trace(go.Bar(
                x=[xs[0]], y=[0.0], name=label, legendgroup=key,
                marker=dict(color=color, line=dict(color='white', width=1)),
                hoverinfo='skip'))
            fig.add_trace(go.Bar(
                x=xs, y=vals, name=label, legendgroup=key, showlegend=False,
                marker=dict(color=color, opacity=op,
                            line=dict(color='white', width=1),
                            pattern=dict(shape=pat, fillmode='overlay',
                                         fgcolor='white', size=6)),
                customdata=cd,
                hovertemplate="%{x}: %{customdata}<extra>" + label
                              + "</extra>"))
        # Two keys for the bases, in neutral grey.
        _ifp_alpha = _CN_SRC_BASIS["ifp"][1]
        for name, alpha, shape in (
                ("Projected (IFP)", _ifp_alpha, ''),
                ("Our estimate / projection (hatched)", 1.0, '/')):
            fig.add_trace(go.Bar(
                x=[xs[0]], y=[0.0], name=name, legendgroup=name,
                marker=dict(color='#8C8C8C', opacity=alpha,
                            line=dict(color='white', width=1),
                            pattern=dict(shape=shape, fillmode='overlay',
                                         fgcolor='white', size=6)),
                hoverinfo='skip'))
        # Shares, with each year's total printed over its bar: the totals
        # span three orders of magnitude, which a linear axis flattens.
        for i, rows in enumerate(rows_by_year.values()):
            tot = sum(r[0] for r in rows.values())
            fig.add_annotation(x=i, y=100, text=_cn_src_total_label(tot),
                               showarrow=False, yanchor='bottom',
                               font=dict(size=10, color='#555555'))
        fig.add_vline(x=split, line=dict(color='#999999', width=1.5,
                                         dash='dot'))
        fig.add_annotation(x=split, yref='paper', y=1.08,
                           text='Projected \u2192', showarrow=False,
                           xanchor='left', yanchor='bottom',
                           font=dict(size=10, color='#777777'))
        fig.update_layout(
            barmode='stack', barnorm='percent', height=380,
            plot_bgcolor='white',
            paper_bgcolor='white', font=dict(color='#222222'),
            margin=dict(l=50, r=20, t=56, b=40),
            title=dict(text=title, font=dict(size=14, color='#222222'),
                       x=0.01),
            legend=dict(orientation='h', y=-0.15,
                        font=dict(size=11, color='#222222'),
                        traceorder='normal'),
            yaxis=dict(title_text="Share of H100e", ticksuffix='%',
                       range=[0, 100], gridcolor='rgba(0,0,0,0.12)',
                       tickfont=dict(color='#222222'),
                       title_font=dict(color='#222222')),
            xaxis=dict(type='category', range=[-0.5, len(xs) - 0.5],
                       tickfont=dict(color='#222222')))
        return fig

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(_fig(flow, "Added each year (total over each bar)"),
                        width="stretch")
    with c2:
        st.plotly_chart(_fig(stock, f"Installed, each year's chips retired after {_CHIP_LIFE_YEARS} years"),
                        width="stretch")
    s = stock[end]
    tot = sum(r[0] for r in s.values())
    _fn_caption(
        f"By end-{end} China could use ~{tot / 1e6:.0f}M H100e on our "
        "projection: "
        + ", ".join(f"{lab[0].lower()}{lab[1:].split(' (')[0]} "
                    f"{s[k][0] / tot:.0%}" for k, lab, _c in _CN_SOURCES)
        + ". Faded bars are projections; hatched ones are ours. "
        f"Sources: Epoch [chip owners]({_CN_SRC_SOURCE_OWNERS}) data and "
        f"[smuggling estimate]({_CN_SRC_SOURCE_SMUGGLING}) to 2025, "
        f"[IFP]({_CN_SRC_SOURCE_IFP}) for 2026\u201327.",
        ("could use", f"Deliveries since 2022, each year's retired "
                      f"{_CHIP_LIFE_YEARS} years later. Remote access is capacity "
                      "Chinese firms rent abroad, not chips they own. No "
                      "new US policy is assumed."),
        ("hatched ones are ours",
         "Remote access through 2025: the catalogue's two Johor sites "
         "through 2024, then SemiAnalysis's leased power of Chinese "
         "hyperscalers outside China (0.85 GW at end-2025) at IFP's own "
         "end-2026 ratio, ~730 H100e per leased MW, which counts only the "
         "AI share of that power plus clusters SemiAnalysis misses. And "
         "every year after 2027."))


def _render_cc_compute_vs_us(today):
    """China's installed compute by source beside the US's, on one linear
    axis, the US's multiple over each pair (`_cc_compute_vs_us`)."""
    st.subheader(_CC_VS_US_HEAD)
    log = st.toggle("Log scale", value=_CC_DEFAULTS["cc_vsus_log"], key="cc_vsus_log",
                    help="Shows China's early years and the US's on one readable axis. "
                         "On a log axis a stacked segment's height no longer reads as "
                         "its share; the share charts above give the mix.")

    def at_y(m):
        """A label's y: Plotly places annotations on a log axis in log10 units
        (`test_the_labels_sit_on_their_bars_on_either_axis`)."""
        return float(np.log10(m)) if log else m
    rows = _cc_compute_vs_us(today)
    data = load_china_compute_sources(_cn_src_mtime())
    last_actual = max(p for p in data["flow"]
                      if data["flow"][p]["domestic"][3] == "measured")
    xs = [int(y) for y, _c, _u in rows]
    op = [1.0 if y <= int(last_actual) else 0.55 for y in xs]
    fig = go.Figure()
    w = 0.38
    for key, label, color in _CN_SOURCES:
        fig.add_trace(go.Bar(
            x=[x - 0.2 for x in xs], y=[c[key] / 1e6 for _y, c, _u in rows], width=w,
            name=f"China: {label}", marker=dict(color=color, opacity=op,
                                                line=dict(color='white', width=0.5)),
            customdata=xs,
            hovertemplate="%{customdata}: %{y:,.2f}M H100e<extra>" + label + "</extra>"))
    fig.add_trace(go.Bar(
        x=[x + 0.2 for x in xs], y=[u / 1e6 for _y, _c, u in rows], width=w,
        name="United States", marker=dict(color=_CC_US_BAR, opacity=op),
        customdata=xs,
        hovertemplate="%{customdata}: %{y:,.1f}M H100e<extra>United States</extra>"))
    for x, (_y, c, u) in zip(xs, rows):
        cn = sum(c.values())
        fig.add_annotation(x=x + 0.2, y=at_y(u / 1e6), yanchor='bottom', showarrow=False,
                           text=f"{u / cn:.0f}\u00d7" if cn else "",
                           font=dict(size=10, color='#555555'))
        fig.add_annotation(x=x - 0.2, y=at_y(cn / 1e6), yanchor='bottom', showarrow=False,
                           text=_cn_src_total_label(cn), textangle=-90,
                           font=dict(size=9, color='#B03030'))
    split = int(last_actual) + 0.5
    fig.add_vline(x=split, line=dict(color='#999999', width=1.5, dash='dot'))
    fig.add_annotation(x=split, yref='paper', y=1.0, text='Projected \u2192',
                       showarrow=False, xanchor='left', yanchor='bottom',
                       font=dict(size=10, color='#777777'))
    fig.update_layout(
        barmode='stack', height=420, plot_bgcolor='white', paper_bgcolor='white',
        font=dict(color='#222222'), margin=dict(l=60, r=20, t=30, b=40),
        legend=dict(orientation='h', y=-0.12, font=dict(size=11, color='#222222'),
                    traceorder='normal'),
        yaxis=dict(title_text="Installed AI compute (M H100e)",
                   gridcolor='rgba(0,0,0,0.12)', tickfont=dict(color='#222222'),
                   title_font=dict(color='#222222')),
        xaxis=dict(tickmode='array', tickvals=xs, ticktext=[str(x) for x in xs],
                   tickfont=dict(color='#222222')))
    if log:
        fig.update_yaxes(type="log", title_text="Installed AI compute (M H100e, log)")
    st.plotly_chart(fig, width="stretch")
    y_now = next((r for r in rows if int(r[0]) == today.year), rows[-1])
    y_end = rows[-1]
    _fn_caption(
        f"End-{y_now[0]}: China {sum(y_now[1].values()) / 1e6:.1f}M H100e, remote "
        f"access included, against the US's {y_now[2] / 1e6:.0f}M "
        f"({y_now[2] / sum(y_now[1].values()):.0f}\u00d7); end-{y_end[0]}: "
        f"{sum(y_end[1].values()) / 1e6:.0f}M against {y_end[2] / 1e6:.0f}M "
        f"({y_end[2] / sum(y_end[1].values()):.0f}\u00d7). The number over each pair "
        "is the US's multiple, China's total over its own bar.",
        ("the US's", "The Pacing tab's US: its central share of the world's installed "
                     "AI compute outside China, the world being Epoch's end-2025 "
                     "chip-sales total plus every chip made since (CTS's "
                     "US-and-allied output, China's domestic output), each year's "
                     f"chips retired after {_CHIP_LIFE_YEARS} years. China's bars are "
                     "the installed chart above. Faded bars are projections."))


def _render_cc_duv_ceiling(today):
    """US AI chip output against China's lithography ceiling, ban vs continue.

    The report's own numbers (`load_duv_production`), charted as published.
    China's rows are a ceiling on chips made per year with every non-lithography
    bottleneck assumed away, so this section says so up front and never feeds
    the levels anywhere. China's own output trend is drawn under them, since
    where it meets a ceiling is when that ceiling, and a ban on it, starts to
    bind (`_duv_policy_cut`).
    """
    st.subheader("Lithography ceiling on China's chip output")
    data = load_duv_production(_duv_mtime())
    us = data["us"]
    alloc = _DUV_BAN_ALLOC
    cont, ban = data[f"continue_{alloc}"], data[f"banned_{alloc}"]
    last = us[-1][0]
    _fn_line(
        f"By {last} the US and allies make **~{us[-1][2]:,.0f}M** H100e of AI "
        f"chips a year (P50). China's **ceiling** is ~{cont[-1][2]:,.0f}M if "
        f"DUVi imports continue and ~{ban[-1][2]:,.0f}M if they are "
        "banned from 2027, if it pushes its fleet toward AI.",
        ("DUVi", "Immersion deep-ultraviolet lithography, the most advanced "
                 "chipmaking tools China can still import."),
        ("ceiling", "What its lithography fleet could print if etch, "
                    "deposition, HBM and packaging were no constraint and "
                    "yields reached TSMC's by 2031. The authors call it "
                    "unrealistic in the near term; it is not a forecast of "
                    "China's output."))

    def _x(y):
        return datetime(y, 7, 1)

    def _rgba(c, a):
        return f"rgba({int(c[1:3], 16)},{int(c[3:5], 16)},{int(c[5:7], 16)},{a})"

    us_c, cn_c = (_DC_REGION_COLORS["US domestic"],
                  _DC_REGION_COLORS["China domestic"])
    series = (("US and allies", us, us_c, 'solid', None),
              ("China ceiling, imports continue", cont, cn_c, 'solid',
               "continue"),
              ("China ceiling, DUVi banned 2027", ban, cn_c, 'dash', "banned"))
    fig = go.Figure()
    for name, rows, color, dash, imp in series:
        xs = [_x(y) for y, *_ in rows]
        fig.add_trace(go.Scatter(
            x=xs + xs[::-1], y=[r[3] for r in rows] + [r[1] for r in rows][::-1],
            fill='toself', fillcolor=_rgba(color, 0.10 if dash == 'dash'
                                           else 0.14),
            line=dict(width=0), hoverinfo='skip', showlegend=False,
            legendgroup=name, mode='lines'))
        if imp is None:
            cd = [f"{lo:,.0f}–{hi:,.0f}M (low–high)"
                  for _y, lo, _m, hi in rows]
        else:
            # Hover lists every allocation, since only one is drawn.
            cd = ["<br>".join(
                f"{lab}: {data[f'{imp}_{a}'][i][2]:,.0f}M"
                for a, lab in _DUV_ALLOCS)
                + f"<br>(drawn: P10–P90 {lo:,.0f}–{hi:,.0f}M)"
                for i, (_y, lo, _m, hi) in enumerate(rows)]
        fig.add_trace(go.Scatter(
            x=xs, y=[r[2] for r in rows], name=name, mode='lines+markers',
            legendgroup=name, line=dict(color=color, width=2.5, dash=dash),
            marker=dict(size=5), customdata=cd,
            hovertemplate="%{x|%Y}: <b>%{y:,.0f}M</b> H100e/yr<br>"
                          "%{customdata}<extra>" + name + "</extra>"))
    # China's realized output and its own trend, absent any lithography cap:
    # the same grid `_duv_policy_cut` averages over.
    grid = _duv_realized_grid()
    yrs = [y for y, *_ in us]
    paths = np.array([[10 ** (lv0 + lg * (y + 0.5 - 2026.5)) for y in yrs]
                      for lv0, lg in grid])
    p10, p50, p90 = np.percentile(paths, (10, 50, 90), axis=0)
    xs = [_x(y) for y in yrs]
    trend_name = f"China's own trend (\u00d7{_DUV_CN_OUTPUT_GROWTH:g}/yr)"
    fig.add_trace(go.Scatter(
        x=xs, y=list(p50), name=trend_name, mode='lines',
        line=dict(color='#7F7F7F', width=2, dash='dot'),
        customdata=[f"{a:,.1f}\u2013{b:,.0f}M" for a, b in zip(p10, p90)],
        hovertemplate="%{x|%Y}: <b>%{y:,.1f}M</b> H100e/yr (P10\u2013P90 "
                      "%{customdata})<br>if output kept its own pace with "
                      "no lithography cap<extra>" + trend_name
                      + "</extra>"))
    lo, hi = _DUV_CN_2026_H100E
    mid = float(np.sqrt(lo * hi))
    fig.add_trace(go.Scatter(
        x=[_x(yrs[0])], y=[mid], name="China estimate, 2026 (IFP)",
        mode='markers', marker=dict(color='#222222', size=8, symbol='diamond'),
        error_y=dict(type='data', symmetric=False, array=[hi - mid],
                     arrayminus=[mid - lo], color='#222222', width=5),
        hovertemplate=f"2026: {lo:.2f}\u2013{hi:.2f}M H100e (10th\u201390th)"
                      "<extra>China estimate (IFP)</extra>"))
    layout = _dc_layout(True, "AI chips made per year (M H100e)",
                        datetime(us[0][0], 1, 1),
                        datetime(last, 12, 31), show_legend=True, height=400)
    layout['legend'] = dict(layout['legend'], orientation='h', y=-0.15)
    layout['margin'] = dict(layout['margin'], t=28)
    fig.update_layout(**layout)
    fig.add_vline(x=today, line=dict(color='#999999', width=1.5, dash='dot'))
    fig.add_annotation(x=today, yref='paper', y=1.0, text='Today',
                       showarrow=False, xanchor='right', yanchor='bottom',
                       font=dict(size=10, color='#777777'))
    st.plotly_chart(fig, width="stretch")
    end = datetime(_PC_HORIZON.year, 12, 31)
    c_imp = _duv_policy_cut(today, end)
    c_svc = _duv_policy_cut(today, end, ban_imports=True,
                            decay=_DUV_SERVICE_DECAY_PCT / 100.0)
    _fn_caption(
        "Bands are P10\u2013P90 for China and the low\u2013high range for the "
        "US. China is drawn at the AI-push allocation; hover for the "
        "others. Chips made per year, not the largest single training run "
        "the rest of this tab tracks. China's actual output is far under "
        "both ceilings, so an import ban binds only once its own trend "
        "reaches the banned line: the Pacing tab's lever puts that at "
        f"~{c_imp:.0%} less growth to {end.year}, or ~{c_svc:.0%} with "
        "servicing banned too. Source: Brown & Khan, Center for Technology "
        f"& Statecraft, [*DUV Immersion Lithography*]({_DUV_SOURCE_URL}) "
        "(Sep 2026), Table 45; China's 2026 output from "
        f"[IFP]({_CN_SRC_SOURCE_IFP}) (Oct 2026).",
        ("AI-push allocation", "China moves its DUVi fleet to AI chips in "
                               "the same share the US ecosystem does, "
                               "evading controls where it must. Today's "
                               "allocation is far lower; the physical ceiling "
                               "puts every machine on AI."),
        ("its own trend",
         "IFP's Oct 2026 estimate of China's domestic AI chip output "
         f"({_DUV_CN_2026_H100E[0]:.1f}\u2013{_DUV_CN_2026_H100E[1]:.1f}M "
         "H100e in 2026), growing "
         f"\u00d7{_DUV_CN_OUTPUT_GROWTH:g}/yr (10th\u201390th "
         f"\u00d7{_DUV_CN_OUTPUT_GROWTH / _DUV_CN_OUTPUT_SPREAD:.1f}\u2013"
         f"{_DUV_CN_OUTPUT_GROWTH * _DUV_CN_OUTPUT_SPREAD:.1f}): IFP has "
         "\u00d71.3 for 2027 as HBM binds, Epoch measured \u00d71.8 over "
         "2025\u201326. The lever caps this trend at each ceiling "
         "and compares growth with and without the policy. The import-ban "
         "cut is sensitive to this rate; Pacing exposes it."),
        ("with servicing banned too",
         f"At the default {_DUV_SERVICE_DECAY_PCT}%/yr loss of advanced-fab "
         "DUVi capacity from 2027. The report gives no rate; it is the "
         "Pacing tab's judgment, set under Advanced."))


def _render_cc_headline(today):
    """Four cards at the top of the China tab (`_cc_headline`)."""
    h = _cc_headline(today)

    def _fx(v):
        return f"{v:.1f}×" if v < 10 else f"{v:,.0f}×"

    def _m(v):
        return f"{v / 1e6:.1f}M"
    _ranges = ("80% range, drawn as Data Centers' share whiskers are: "
               "CTS's US-and-allied output, China's domestic and smuggled "
               "stocks.")
    cols = st.columns(4)
    cols[0].metric(
        "China's share of world AI compute", f"{h['share']:.0f}%",
        f"{_wc_range(h['share_draws'])} (80%)", delta_color="off",
        help="China's in-China stock over the world's installed AI compute "
             f"({_m(h['world'])} H100e), the Data Centers tab's headline "
             "figure. " + _ranges)
    cols[1].metric(
        "China's compute, in China", f"{_m(h['china'])} H100e",
        f"{_m(h['china_80'][0])} – {_m(h['china_80'][1])} (80%)",
        delta_color="off",
        help="Installed AI chips in mainland China: its retired domestic, "
             "legal and smuggled stocks from the compute mix below, "
             "log-linear between year-ends. " + _ranges)
    cols[2].metric(
        "With remote access abroad", f"{_m(h['total'])} H100e",
        f"{_m(h['total_80'][0])} – {_m(h['total_80'][1])} (80%)",
        delta_color="off",
        help="The in-China stock plus the compute Chinese labs rent abroad "
             f"({_m(h['total'] - h['china'])} H100e, at its central value), "
             "the total the Pacing tab compares with the US.")
    cols[3].metric(
        "US compute lead", _fx(h['ratio']),
        f"{_fx(h['ratio_80'][0])} – {_fx(h['ratio_80'][1])} (80%)",
        delta_color="off",
        help=f"US installed AI compute ({_m(h['us'])} H100e: its central "
             "share of the world outside China) over China's with remote "
             "access, the Pacing tab's today reading. The range adds the "
             "split outside China to the draws above; remote access and "
             "legal sales stay central.")


def render_compute_capabilities():
    _today = datetime.now()

    with st.sidebar:
        st.header("China")
        # Run-length options are the Pacing tab's, verbatim.
        if st.session_state.get("cc_run") not in _PC_RUN_OPTIONS:
            st.session_state.pop("cc_run", None)
        run_label = st.selectbox(
            "Run length", list(_PC_RUN_OPTIONS),
            index=list(_PC_RUN_OPTIONS).index(_CC_DEFAULTS["cc_run"]),
            key="cc_run")
        with st.expander("Projection range"):
            cc_end_year = st.radio(
                "Project through", _CC_END_YEARS, horizontal=True,
                index=_CC_END_YEARS.index(_CC_DEFAULTS["cc_end_year"]),
                key="cc_end_year")
        if st.button("Reset to defaults", key="cc_reset"):
            for k in _CC_RESET_KEYS:
                st.session_state.pop(k, None)
            st.session_state.update(_CC_DEFAULTS)
            st.rerun()

    _tab_intro("China", _CC_LEAD, through=[
        _dc_through(), ("Epoch ECI", _newest(m['date'] for m in datasets.eci_all()))])
    _render_cc_headline(_today)

    def _units():
        _fn_caption(
            "Compute is in log OP and H100e, capability in ECI, gaps in OOM.",
            ("log OP", "log10 of the operations one training run delivers; +1 is "
                       "ten times more compute."),
            ("H100e", "H100-equivalents: chips converted to the number of Nvidia "
                      "H100s with the same compute."),
            ("ECI", "Epoch's Capabilities Index, a single score combining many "
                    "benchmarks."),
            ("OOM", "Order of magnitude, a factor of 10."))
    horizon = datetime(cc_end_year, 12, 31)
    run_key = _PC_RUN_OPTIONS[run_label]
    run_days = _DAYS_6MO if run_key == 'train_flop_6mo' else _DAYS_2MO
    cc_rows = load_eci_compute(mtime=_eci_mtime())

    # Three parts: who holds the compute (companies, remote access); where
    # China's comes from and what bounds it; how it compares with the US. The
    # glossary sits under the first chart (`TestTabTopOrder`), the order is
    # `TestCcComputeSourcesTab`'s.
    _render_cc_companies(_today)
    with st.expander("How to read this"):
        _units()
    _render_cc_compute_sources()
    _render_cc_duv_ceiling(_today)
    _render_cc_compute_vs_us(_today)
    _cc_us_vs_china(cc_rows, _today, horizon=horizon,
                    run_key=run_key, run_days=run_days)
