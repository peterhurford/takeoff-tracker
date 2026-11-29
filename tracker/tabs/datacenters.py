"""The Data Centers tab (`render_data_centers`)."""

from datetime import datetime, timedelta
import textwrap

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets
from tracker.config import N_SAMPLES
from tracker.fmt import _and_list, _frac_words, _logop_num, _pc_span
from tracker.captions import _fn_caption, _fn_line, _tab_intro
from tracker.data.eci import _eci_mtime, load_eci_compute, load_eci_frontier
from tracker.data.datacenters import _DAYS_2MO, _DAYS_6MO, _DC_UTILIZATION
from tracker.models.datacenters import (
    _CC_CN_COMPUTE_HI, _CC_CN_COMPUTE_LO, _dc_add_projection_band, _dc_axis_ticks, _dc_co_label,
    _dc_color, _dc_company_networked_series, _dc_company_peak_h100, _dc_company_series,
    _dc_country_groups, _dc_country_steps, _dc_cty_band, _DC_CTY_CN, _DC_CTY_CN_ACCESS,
    _DC_CTY_CN_ACCESS_PACE, _DC_CTY_CN_DOMESTIC, _DC_CTY_COLORS, _dc_cty_fit,
    _dc_cty_lag_months, _dc_cty_month_grid, _DC_CTY_OTHER_COLORS, _dc_cty_pace,
    _DC_CTY_PACE_OPTIONS, _DC_CTY_PACE_SOURCE, _DC_CTY_PLAN_HORIZON_DAYS, _DC_CTY_SIGMA_G_FLOOR,
    _DC_CTY_SINCE_YEARS, _dc_cty_slip_sigma, _dc_cty_trajectories, _DC_CTY_US, _DC_DEFAULTS,
    _DC_END_YEARS, _dc_envelope, _DC_EXCLUDE_COMPANIES, _DC_EXCLUDE_MIN_H100, _dc_fmt_value,
    _dc_hidden_companies, _dc_layout, _DC_LEAD, _dc_meta_mtime, _DC_METRIC_HELP, _DC_METRICS,
    _dc_milestone_dates, _DC_NETWORK_CLUSTERS, _DC_NETWORK_OPTIONS, _dc_network_site_clusters,
    _DC_PARTY_OPTIONS, _dc_plan_quality, _DC_POOL_HELP, _DC_REGION_COLORS, _dc_release_lag,
    _DC_RESET_KEYS, _dc_series_for_metric, _dc_site_country, _dc_split_at, _DC_START_YEARS,
    _dc_through, _DC_TIMING_OPTIONS, _dc_timing_shift, _dc_unattributed_companies, _dc_val_at,
    _dc_visible_vals, _dc_with_party, _dc_yrange,
)
from tracker.models.china_sources import (
    _CHIP_LIFE_YEARS, _duv_mtime, _DUV_SOURCE_URL, _WC_SOURCE_SMUGGLING, load_duv_production,
)
from tracker.models.world_compute import (
    _WC_ARRIVAL_LAG_YEARS, _wc_band, _wc_catalogued_shares, _wc_central_shares,
    _WC_CHIP_IMPORTS_CHINA, _WC_CN, _WC_GROWTH, _WC_LABELS, _WC_NOTES, _wc_range,
    _wc_share_paths, _WC_SOURCE_CHIP_IMPORTS, _WC_SOURCE_CHIP_SALES, _WC_SOURCE_COVERAGE,
    _WC_SOURCE_STARGATE_UAE, _wc_stocks, _WC_US_HIGH_RATIO, _WC_US_LOW_RATIO, _WC_US_WIDE_FROM,
    _WC_WORLD_END2025,
)
from tracker.models.china import (
    _CC_BAND_HALFWIDTH, _CC_CBAND_HALFWIDTH, _cc_cn_level_offset, _cc_company_all_releases,
    _cc_company_frontier_models, _cc_decomp, _CC_EARLY_GRACE_DAYS, _cc_efficiency,
    _CC_FG_FLOP_MARGIN, _cc_forward_match, _cc_frontier_grade_algo, _cc_iso_compute,
    _cc_lab_attribution, _cc_lab_dc_milestones, _CC_LATE_DAYS, _cc_logop_yaxis,
    _CC_ON_TIME_DAYS, _CC_PANEL_LABS, _CC_PANEL_START, _CC_RELEASE_LAG_DAYS,
    _cc_responsible_cluster, _CC_RUN_COMPLETION_LAG, _cc_segment_fits, _CC_TRAIN_FLOOR_DAYS,
    _cc_trainflop_frontier, _CC_X_START,
)
from tracker.models.pacing import _PC_TIMING_RELEASE
from tracker.tabs.shared import _ship_lag_inputs
from tracker.tabs.china import _cc_eci_forecast


def _dc_fan_bands(fig, grid, traj, color, name, legendgroup):
    """50% and 80% bands of a trajectory matrix, NaN columns left blank."""
    cols = np.where(np.isnan(traj).all(axis=0), np.nan, 0)
    p10, p25, p75, p90 = (np.nanpercentile(traj, q, axis=0) for q in (10, 25, 75, 90))
    for lo, hi, alpha in ((p10, p90, 0.12), (p25, p75, 0.22)):
        rgba = f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},{alpha})"
        xs = [d for d, c in zip(grid, cols) if not np.isnan(c)]
        lo_v = [v for v, c in zip(lo, cols) if not np.isnan(c)]
        hi_v = [v for v, c in zip(hi, cols) if not np.isnan(c)]
        fig.add_trace(go.Scatter(
            x=xs + xs[::-1], y=hi_v + lo_v[::-1], fill='toself',
            fillcolor=rgba, line=dict(width=0), mode='lines',
            hoverinfo='skip', showlegend=False, legendgroup=legendgroup,
            name=name))


def _dc_render_country_panel(series, country_of, cluster_of, *, dcs, today, cap_date,
                             x_start, metric_label, kind, log_scale,
                             shift_days, include_future, pace_mode, since,
                             horizon, show_cones=True, run_days=None,
                             shift_for=None):
    """Buildout by country — US vs China, with each country's largest training
    run extrapolated past the end of its recorded data under a cone.

    `shift_for(country)` is the days that line's points were shifted (a
    release adds the country's own lag); `shift_days` for every line when None.

    `series` is the tab's metric series with **no** host hidden: a country's
    capacity is a fact about buildings, not about who Epoch lists in them.
    """
    if shift_for is None:
        def shift_for(_c):
            return shift_days
    st.subheader("Buildout by country: US vs China")
    st.caption(
        "Biggest training run one party per country could mount. Solid = actual, "
        "dashed = planned, dotted + cone = extrapolated (50% / 80%). "
        "*China-accessible* adds two Johor sites (FT: Alibaba, ByteDance train at DayOne; "
        "Epoch: ByteDance at Bridge MY06).")

    # Pooling follows the sidebar's networking selector, exactly as the
    # company chart above does: a lone site when nothing pools, else the
    # largest networkable group per company.
    mode = 'site' if cluster_of == {} else 'company'
    # China is drawn twice: the mainland alone, and with the Chinese labs'
    # sites abroad (_DC_CN_ACCESS_ABROAD). Both are projected and tabulated.
    cn_scope = 'abroad'
    cn_key = _DC_CTY_CN_ACCESS

    groups = _dc_country_groups(series, country_of, cn_scope)
    steps_by = {c: _dc_country_steps(series, names, mode, cluster_of)
                for c, names in groups.items()}
    dom = [n for n in series if country_of.get(n) == _DC_CTY_CN]
    steps_by[_DC_CTY_CN_DOMESTIC] = _dc_country_steps(series, dom, mode,
                                                      cluster_of)
    steps_by = {c: s for c, s in steps_by.items()
                if s and any(v and v > 0 for _, v, _ in s)}
    if _DC_CTY_US not in steps_by:
        st.warning("No US data for this metric.")
        return
    horizon_end = datetime(horizon, 12, 31)
    x_end = max(cap_date, horizon_end) + timedelta(days=30)
    # From the first recorded step, not the chart's start, so the lag's
    # running max sees the whole record whatever *Chart starts* shows.
    first_step = min(x[0] for s in steps_by.values() for x in s)
    grid = _dc_cty_month_grid(min(x_start, first_step), max(cap_date, horizon_end))

    plan_end = today + timedelta(days=_DC_CTY_PLAN_HORIZON_DAYS)
    fits = {c: _dc_cty_fit(s, since=since, t_end=plan_end)
            for c, s in steps_by.items()}
    us_fit = fits[_DC_CTY_US]
    borrowed = {}     # country → 'us' or 'band', when not on its own fit

    def _pace_for(c):
        """The pace to extrapolate on (see _dc_cty_pace)."""
        pace, src = _dc_cty_pace(c, fits[c], us_fit, pace_mode)
        if src != 'own':
            borrowed[c] = src
        return pace

    def _anchor(c):
        """The fit to anchor on — the country's own, or the US pace re-anchored
        at the country's last recorded step when its own history is too short."""
        if fits[c] is not None:
            return fits[c]
        s = steps_by[c]
        if us_fit is None or not s:
            return None
        t0 = min(s[-1][0], plan_end)
        v0 = _dc_val_at([(x[0], x[1]) for x in s], t0)
        if not v0 or v0 <= 0:
            return None
        return dict(us_fit, t0=t0, v0=v0)

    cone_for = [_DC_CTY_US] + [c for c in (cn_key, _DC_CTY_CN_DOMESTIC)
                               if c in steps_by]
    traj, quality = {}, {}
    site_names = dict(groups)
    site_names[_DC_CTY_CN_DOMESTIC] = dom
    for c in cone_for:
        fit = _anchor(c)
        quality[c] = _dc_plan_quality(dcs, site_names.get(c, ()), today)
        traj[c] = _dc_cty_trajectories(
            steps_by[c], fit, grid, N_SAMPLES, pace=_pace_for(c) if fit else None,
            today=today, slip_sigma=_dc_cty_slip_sigma(quality[c]))

    # ── Chart ──
    fig = go.Figure()
    if include_future:
        _dc_add_projection_band(fig, today, x_end)
    others = sorted((c for c in steps_by if c not in cone_for),
                    key=lambda c: -max(v for _, v, _ in steps_by[c] if v))
    for i, c in enumerate(others):
        color = _DC_CTY_OTHER_COLORS[i % len(_DC_CTY_OTHER_COLORS)]
        s = steps_by[c]
        (a_x, a_y), (p_x, p_y) = _dc_split_at(s, today, cap_date)
        fig.add_trace(go.Scatter(
            x=a_x, y=a_y, mode='lines', name=c, legendgroup=c,
            line=dict(color=color, width=1.2, shape='hv'), opacity=0.7,
            hoverinfo='skip'))
        if p_x is not None:
            fig.add_trace(go.Scatter(
                x=p_x, y=p_y, mode='lines', name=c, legendgroup=c,
                line=dict(color=color, width=1.2, shape='hv', dash='dash'),
                opacity=0.7, showlegend=False, hoverinfo='skip'))
        dots = [x for j, x in enumerate(s) if j == 0 or x[1] != s[j - 1][1]]
        fig.add_trace(go.Scatter(
            x=[x[0] for x in dots], y=[x[1] for x in dots], mode='markers',
            marker=dict(size=4, color=color), name=c, legendgroup=c,
            showlegend=False, hoverinfo='text',
            hovertext=[f"{c}{' (planned)' if x[0] > today else ''}<br>"
                       f"{_dc_fmt_value(x[1], kind)} — {x[2]}<br>"
                       f"{_dc_milestone_dates(x[0], shift_for(c), run_days, _dc_release_lag(country=c))}"
                       for x in dots]))
    for c in cone_for:
        color = _DC_CTY_COLORS.get(c, "#D62728")
        s = steps_by[c]
        fit = _anchor(c)
        t0 = fit['t0'] if fit else s[-1][0]
        if show_cones and (t0 > today or (fit is not None and t0 < horizon_end)):
            # The cone opens at today: time-shifted plans up to t0, trend beyond.
            _dc_fan_bands(fig, grid, traj[c], color, c, c)
        if fit is not None and t0 < horizon_end:
            # The dotted median runs from the anchor on; inside the plan
            # window the dashed plan is the reference and the cone hangs off it.
            med = np.nanmedian(traj[c], axis=0)
            start = max(j for j, d in enumerate(grid) if d <= t0)
            proj_cols = [j for j, d in enumerate(grid) if j >= start]
            fig.add_trace(go.Scatter(
                x=[grid[j] for j in proj_cols],
                y=[med[j] for j in proj_cols], mode='lines',
                line=dict(color=color, width=2, dash='dot'), name=c,
                legendgroup=c, showlegend=False, hoverinfo='text',
                hovertext=[f"{c} — {'trend (plan as floor)' if grid[j] <= s[-1][0] else 'extrapolated'}"
                           f"<br>median "
                           f"{_dc_fmt_value(med[j], kind)}<br>80%: "
                           f"{_dc_fmt_value(np.nanpercentile(traj[c][:, j], 10), kind)}"
                           f" – {_dc_fmt_value(np.nanpercentile(traj[c][:, j], 90), kind)}"
                           f"<br>{grid[j]:%b %Y}" for j in proj_cols]))
        # The dashed plan is drawn to its own last catalogued step — passing
        # t0 here made the polyline double back when the catalogue ran past
        # the trend anchor.
        (a_x, a_y), (p_x, p_y) = _dc_split_at(s, today, s[-1][0])
        fig.add_trace(go.Scatter(
            x=a_x, y=a_y, mode='lines', name=c, legendgroup=c,
            line=dict(color=color, width=3, shape='hv'), hoverinfo='skip'))
        if p_x is not None:
            fig.add_trace(go.Scatter(
                x=p_x, y=p_y, mode='lines', name=c, legendgroup=c,
                line=dict(color=color, width=3, shape='hv', dash='dash'),
                showlegend=False, hoverinfo='skip'))
        dots = [x for j, x in enumerate(s) if j == 0 or x[1] != s[j - 1][1]]
        fig.add_trace(go.Scatter(
            x=[x[0] for x in dots], y=[x[1] for x in dots], mode='markers',
            marker=dict(size=6, color=color), name=c, legendgroup=c,
            showlegend=False, hoverinfo='text',
            hovertext=[f"{c}{' (planned)' if x[0] > today else ''}<br>"
                       f"{_dc_fmt_value(x[1], kind)} — {x[2]}<br>"
                       f"{_dc_milestone_dates(x[0], shift_for(c), run_days, _dc_release_lag(country=c))}"
                       for x in dots]))
    vals = [v for s in steps_by.values() for v in _dc_visible_vals(s, x_start)]
    for c in cone_for:
        if not np.isnan(traj[c]).all():
            vals.append(float(np.nanmax(np.nanpercentile(traj[c], 90, axis=0))))
    fig.update_layout(**_dc_layout(log_scale, metric_label, x_start, x_end,
                                   y_range=_dc_yrange(vals, log_scale),
                                   height=500, show_legend=True, kind=kind))
    st.plotly_chart(fig, width="stretch")

    # ── Fit readout ──
    def _pace_text(c):
        fit = fits.get(c)
        p = _pace_for(c)
        if p is None:
            return f"{c}: no trend to extrapolate"
        name = _DC_CTY_PACE_SOURCE.get(borrowed.get(c))
        src = (f"{name}, cone widened to its own fit" if name and fit
               else name or "own fit")
        win = ", ".join(f"'{y % 100}: ×{10 ** g:.1f}" for y, g in
                        sorted(fit['windows'].items())) if fit else ""
        q = quality.get(c)
        plan = (f"; plans {q:.0%} sourced, timing "
                f"±{_dc_cty_slip_sigma(q):.0%} of lead (1σ)" if q is not None
                else "; no plans past today")
        return (f"**{c}** ×{10 ** p['g']:.1f}/yr ±{p['sigma_g']:.2f} OOM/yr, "
                f"{src}{'; ' + win if win else ''}{plan}")
    def _pace_short(c):
        p = _pace_for(c)
        if p is None:
            return f"**{c}** no trend"
        return (f"**{c}** ×{10 ** p['g']:.1f}/yr"
                + (f" ({_DC_CTY_PACE_SOURCE[borrowed[c]]})" if c in borrowed
                   else ""))
    _fn_caption(
        "Pace \u2014 " + "; ".join(_pace_short(c) for c in cone_for)
        + ". Bands center on the plan.",
        ("Bands center on the plan", "They widen the further out and the less "
                                     "sourced the plan is; past "
                                     f"{_DC_CTY_PLAN_HORIZON_DAYS // 30} months "
                                     "the trend takes over with plans as a "
                                     "floor."))
    with st.expander("Fit details"):
        _fn_caption(
            "; ".join(_pace_text(c) for c in cone_for)
            + ". Chinese fits rest on a handful of sites.",
            ("OOM/yr", "OOM is an order of magnitude, a factor of 10. The \u00b1 "
                       "is 1\u03c3 on the pace: for an own fit, max(fit s.e., "
                       "spread across windows / 2.56, "
                       f"{_DC_CTY_SIGMA_G_FLOOR:.2f}); for an evidence band, "
                       "(high \u2212 low) / 2.56 of its 80% interval, widened to "
                       "keep the country's own fit inside the cone. Timing "
                       "\u03c3 is a fraction of lead time, interpolated by the "
                       "share of future rows whose status cites a document."),
            ("Chinese fits rest on a handful of sites", "And the cones follow "
                                                        "Epoch's catalogue, not "
                                                        "policy."))

    # ── Readout: year-end values, ratio and lag ──
    if cn_key not in traj:
        st.info("No Chinese site has a value for this metric.")
        return
    us, cn = traj[_DC_CTY_US], traj[cn_key]
    dom = traj.get(_DC_CTY_CN_DOMESTIC)
    lag, unresolved = _dc_cty_lag_months(cn, us, grid)
    rows = []
    first_year = max(today.year, grid[0].year)
    for yr in range(first_year, horizon + 1):
        d = datetime(yr, 12, 1)
        if d not in grid:
            continue
        j = grid.index(d)
        if np.isnan(us[:, j]).all() or np.isnan(cn[:, j]).all():
            continue
        u, c = us[:, j], cn[:, j]
        ratio = u / c
        lg = lag[:, j]
        def _num_band(a, fmt):
            lo, med, hi = (float(np.nanpercentile(a, q)) for q in (10, 50, 90))
            return fmt(med) if round(lo) == round(hi) else (
                f"{fmt(med)} ({fmt(lo)}–{fmt(hi)})")
        rows.append({
            "Year end": str(yr),
            "US": _dc_cty_band(u, kind),
            cn_key: _dc_cty_band(c, kind),
            **({_DC_CTY_CN_DOMESTIC: "—" if np.isnan(dom[:, j]).all()
                else _dc_cty_band(dom[:, j], kind)} if dom is not None else {}),
            "US ÷ China": _num_band(ratio, lambda x: f"{x:.1f}×"),
            "China lag (months)": (
                "—" if np.isnan(lg).all() else
                f"ahead in {unresolved[:, j].mean():.0%} of samples"
                if unresolved[:, j].mean() > 0.5 else
                _num_band(lg, lambda x: f"{x:.0f}")),
        })
    if rows:
        last = rows[-1]
        j = grid.index(datetime(horizon, 12, 1)) if datetime(horizon, 12, 1) in grid else None
        if j is not None and not np.isnan(cn[:, j]).all():
            lag_med = float(np.nanmedian(lag[:, j]))
            ahead = float(unresolved[:, j].mean())
            lag_phrase = (
                f"China is ahead of the US in {ahead:.0%} of samples" if ahead > 0.5
                else f"China is about {lag_med:.0f} months behind the US"
                if lag_med >= 0 else
                f"China is about {-lag_med:.0f} months ahead of the US")
            _has_dom = dom is not None and not np.isnan(dom[:, j]).all()
            _fn_line(
                f"**Largest {cn_key} capacity at end-{horizon}: "
                f"{_dc_fmt_value(np.nanmedian(cn[:, j]), kind)}**, against "
                f"{_dc_fmt_value(np.nanmedian(us[:, j]), kind)} for the US "
                f"({np.nanmedian(us[:, j] / cn[:, j]):.1f}\u00d7 larger). "
                f"{lag_phrase}."
                + (f" Mainland China alone: "
                   f"{_dc_fmt_value(np.nanmedian(dom[:, j]), kind)}."
                   if _has_dom else ""),
                (f"{_dc_fmt_value(np.nanmedian(cn[:, j]), kind)}",
                 "80% range: "
                 f"{_dc_fmt_value(np.nanpercentile(cn[:, j], 10), kind)}\u2013"
                 f"{_dc_fmt_value(np.nanpercentile(cn[:, j], 90), kind)}."),
                *([("Mainland China alone",
                    f"{_dc_fmt_value(np.nanmedian(dom[:, j]), kind)} (80%: "
                    f"{_dc_fmt_value(np.nanpercentile(dom[:, j], 10), kind)}\u2013"
                    f"{_dc_fmt_value(np.nanpercentile(dom[:, j], 90), kind)}).")]
                  if _has_dom else []),
                (f"{lag_phrase}", "Months since the US first stood at China's "
                                  "level, the table's *China lag*."))
        st.table(rows)
        st.caption(
            "Median (10th–90th pct). *Lag* = months since the US first reached "
            "China's value; negative = China ahead.")


def render_data_centers():
    _today = datetime.now()

    # ── Sidebar ──
    with st.sidebar:
        st.header("Data Centers")
        metric_label = st.selectbox("Capacity metric", list(_DC_METRICS),
                                    key="dc_metric", help=_DC_METRIC_HELP)
        cfg = _DC_METRICS[metric_label]
        log_scale = st.checkbox("Log scale", value=cfg["log"], key="dc_log")
        include_future = st.checkbox("Include planned future buildout",
                                     value=True, key="dc_future")
        # Each site can be dated to any of three milestones; the choice shifts
        # every point forward by that lead time.
        # A bookmarked URL can carry a timing label from an older build; drop
        # it rather than letting the selectbox raise on an unknown value.
        if st.session_state.get("dc_timing") not in _DC_TIMING_OPTIONS:
            st.session_state.pop("dc_timing", None)
        timing_label = st.selectbox(
            "Date points at", list(_DC_TIMING_OPTIONS), key="dc_timing",
            help="Capacity online, + one run for training finished, + the "
                 "trained-to-release lag of whoever trains there for a "
                 "release (China's for Chinese sites, the US's otherwise).")
        if timing_label == _PC_TIMING_RELEASE:
            _ship_lag_inputs(st)
        # A bookmarked label from an older build must not raise.
        if st.session_state.get("dc_pool_n") not in _DC_NETWORK_OPTIONS:
            st.session_state.pop("dc_pool_n", None)
        net_label = st.selectbox("Data centers networked together",
                                 list(_DC_NETWORK_OPTIONS), key="dc_pool_n",
                                 help=_DC_POOL_HELP)
        if st.session_state.get("dc_party") not in _DC_PARTY_OPTIONS:
            st.session_state.pop("dc_party", None)
        party_label = st.radio(
            "Attribute each site to", list(_DC_PARTY_OPTIONS), key="dc_party",
            help="Tenant credits a site to every user Epoch lists (Colossus 2 "
                 "counts for Anthropic, Cursor and SpaceXAI alike), falling "
                 "back to the owner; operator credits the owner alone.")
        with st.expander("Country projection"):
            cty_cones = st.checkbox("Show projection cones", key="dc_cty_cones",
                                    value=_DC_DEFAULTS["dc_cty_cones"])
            if st.session_state.get("dc_cty_pace") not in _DC_CTY_PACE_OPTIONS:
                st.session_state.pop("dc_cty_pace", None)
            pace_label = st.radio(
                "Extrapolate along", list(_DC_CTY_PACE_OPTIONS),
                key="dc_cty_pace",
                help="Past the catalogued plans. The evidence band puts "
                     "mainland China on the China tab's "
                     "export-control pace, "
                     f"×{10 ** _CC_CN_COMPUTE_LO:.1f}–"
                     f"×{10 ** _CC_CN_COMPUTE_HI:.1f}/yr, and "
                     "China-accessible on the offshore buildout's, "
                     f"×{10 ** _DC_CTY_CN_ACCESS_PACE[0]:.1f}–"
                     f"×{10 ** _DC_CTY_CN_ACCESS_PACE[1]:.1f}/yr.")
            cty_since = st.radio(
                "Fit trend since", _DC_CTY_SINCE_YEARS, horizontal=True,
                index=_DC_CTY_SINCE_YEARS.index(_DC_DEFAULTS["dc_cty_since"]),
                key="dc_cty_since",
                help="Early windows run hot (ramp from zero); late ones run "
                     "cool (under-catalogued).")
        with st.expander("Projection range"):
            dc_start_year = st.radio(
                "Chart starts", _DC_START_YEARS, horizontal=True,
                index=_DC_START_YEARS.index(_DC_DEFAULTS["dc_start_year"]),
                key="dc_start_year")
            dc_end_year = st.radio(
                "Project through", _DC_END_YEARS, horizontal=True,
                index=_DC_END_YEARS.index(_DC_DEFAULTS["dc_end_year"]),
                key="dc_end_year", disabled=not include_future,
                help="Planned buildout dated past this year is dropped, and "
                     "the by-country extrapolation runs to its end.")
        if st.button("Reset to defaults", key="dc_reset"):
            for k in _DC_RESET_KEYS:
                st.session_state.pop(k, None)
            # Re-seed defaults so they win over URL re-hydration on the rerun.
            st.session_state.update(_DC_DEFAULTS)
            st.rerun()

    key = cfg["key"]
    kind = cfg["kind"]
    dc_view = _dc_with_party(datasets.dc_all(), _DC_PARTY_OPTIONS[party_label])
    # Cap projected buildout at the end of the chosen projection year.
    cap_date = datetime(dc_end_year, 12, 31) if include_future else _today
    series = _dc_series_for_metric(dc_view, key, cap_date=cap_date)
    # Drop the colocation / neutral-host providers too small to matter; the big
    # ones are charted and marked instead (see _dc_hidden_companies).
    hidden = _dc_hidden_companies(dc_view, now=_today)
    unattributed = _dc_unattributed_companies(dc_view)
    series = {n: v for n, v in series.items() if v['company'] not in hidden}

    # Shift every data point forward from the site's availability date to the
    # chosen milestone (DC construction / training done / model release). DC
    # construction means no shift.
    # A release comes each site's own trained-to-release lag after its run
    # (`_dc_release_lag`); `shift_days` is the US one, for the catalogue cap.
    _run = cfg.get("run_days", _DAYS_2MO)
    _site_country = {dc['name']: _dc_site_country(dc) for dc in dc_view}

    def site_lag(n):
        return _dc_release_lag(n, _site_country.get(n))

    def site_shift(n):
        return _dc_timing_shift(timing_label, _run, site_lag(n))
    shift_days = _dc_timing_shift(timing_label, _run)
    # Hover milestones name a training run only for the train-OP metrics, and
    # then the run length that metric assumes (2mo or 6mo).
    hover_run_days = cfg.get("run_days") if key in ('train_flop', 'train_flop_6mo') else None
    if shift_days:
        # Keep every field: `companies` is what counts a shared site under
        # each listed tenant.
        series = {n: {**v, 'pts': [(d + timedelta(days=site_shift(n)), val)
                                   for d, val in v['pts']]}
                  for n, v in series.items()}
        cap_date = cap_date + timedelta(days=shift_days)

    # ── Header ──
    _tab_intro("Data Centers", _DC_LEAD, through=[_dc_through()])

    if not series:
        st.warning("No data available for this metric.")
        return

    # Who is on the charts, and how sure we are whose hardware it is. Built from
    # the companies actually plotted, so it stays true as the data moves.
    _peak_h100 = _dc_company_peak_h100(dc_view)
    _shown_hosts = sorted(
        {v['company'] for v in series.values()} & _DC_EXCLUDE_COMPANIES,
        key=lambda c: -_peak_h100.get(c, 0.0))
    _shown_unattr = [c for c in _shown_hosts if c in unattributed]

    def _how_to_read():
        """The method note, in the expander under the first chart."""
        if key in ('train_flop', 'train_flop_6mo'):
            run_days = cfg.get("run_days", _DAYS_2MO)
            st.caption(
                f"Methodology: *{metric_label}* = log₁₀(peak 8-bit OP/s × "
                f"{run_days // 30}-month run × {_DC_UTILIZATION:.0%} utilization). "
                "Order-of-magnitude estimates.")
        elif key in ('gpt5s', 'mythos'):
            target, scale = (("2e25 FLOP", "GPT-5 scale") if key == 'gpt5s'
                             else ("1e27 FLOP", "Mythos scale"))
            st.caption(
                f"Methodology: time to train one {target} ({scale}) model = {target} "
                f"÷ (peak 8-bit OP/s × {_DC_UTILIZATION:.0%} utilization). Shorter = "
                "bigger site.")

    def _scope_note():
        """Which hosts the chart includes and its † legend: visible, not in
        the expander, since it qualifies the lines drawn."""
        if not _shown_hosts:
            return
        _fn_caption(
            "Scope: AI labs, plus cloud and colocation hosts with a "
            f"{_dc_fmt_value(_DC_EXCLUDE_MIN_H100, 'h100')}-H100e site within "
            "a year "
            f"({_and_list([_dc_co_label(c, unattributed) for c in _shown_hosts])})"
            + (" \u2014 \u2020 marks one with no recorded tenant"
               if _shown_unattr else "")
            + ". The Compute \u27f7 ECI section below excludes all hosts.",
            *([("no recorded tenant", "The landlord is named, not a lab.")]
              if _shown_unattr else []),
            ("excludes all hosts", "Its frontier has to be attributable to a "
                                   "lab that ships models."))

    # ══════════════════════════════════════════════════════════════════════
    # Section 1: Largest single data center over time
    # ══════════════════════════════════════════════════════════════════════
    env = _dc_envelope(series)
    st.subheader("Largest single data center")
    if kind == 'traintime':
        # The axis is plotted in runs-per-2mo (so "largest" stays a max) but
        # labelled in training time, which runs the other way.
        st.caption("Axis note: the y-axis is ordered biggest-site-first, so the "
                   "labelled training time gets **shorter** as the line rises.")

    if env:
        cd, cv, cn, cco = env[-1]

    env_dates = [e[0] for e in env]
    env_vals = [e[1] for e in env]
    end_x = cap_date if cap_date is not None else (
        env_dates[-1] if env_dates else _today)
    # Focus the view on the AI buildout era; earlier milestones (land clearing
    # back to 2018) are off-screen but still carried forward into the window.
    x_start = datetime(dc_start_year, 1, 1)
    x_end = end_x + timedelta(days=30)

    fig1 = go.Figure()
    if include_future:
        _dc_add_projection_band(fig1, _today, x_end)
    # The frontier envelope as a step line: solid for actual, dashed past today.
    (a_x, a_y), (p_x, p_y) = _dc_split_at(env, _today, end_x)
    fig1.add_trace(go.Scatter(
        x=a_x, y=a_y, mode='lines',
        line=dict(color='#1F77B4', width=3, shape='hv'),
        hoverinfo='skip', showlegend=False,
    ))
    if p_x is not None:
        fig1.add_trace(go.Scatter(
            x=p_x, y=p_y, mode='lines',
            line=dict(color='#1F77B4', width=3, shape='hv', dash='dash'),
            hoverinfo='skip', showlegend=False,
        ))
    # Mark frontier events: labelled dots where the leading site *changes* (filled
    # for actual, hollow for projected), plus smaller hollow dots where the same
    # leader *scales up* to a new capacity. Both carry hovers.
    new_dots, scale_dots = [], []
    prev_name, prev_val = None, None
    for d, v, name, co in env:
        if name != prev_name:
            new_dots.append((d, v, name, co))
        elif prev_val is not None and v != prev_val:
            scale_dots.append((d, v, name, co))
        prev_name, prev_val = name, v

    def _marker_trace(pts, projected):
        if not pts:
            return
        fig1.add_trace(go.Scatter(
            x=[p[0] for p in pts], y=[p[1] for p in pts],
            mode='markers+text',
            marker=dict(color='white' if projected else '#1F77B4', size=10,
                        line=dict(color='#1F77B4', width=1.5)),
            text=[p[2] for p in pts], textposition='top center',
            textfont=dict(size=9, color='#1F77B4'),
            hovertext=[f"{p[2]} ({_dc_co_label(p[3], unattributed)})"
                       f"{' — planned' if projected else ''}<br>"
                       f"{_dc_fmt_value(p[1], kind)}<br>{_dc_milestone_dates(p[0], site_shift(p[2]), hover_run_days, site_lag(p[2]))}"
                       for p in pts],
            hoverinfo='text', showlegend=False,
        ))

    def _scale_trace(pts):
        if not pts:
            return
        fig1.add_trace(go.Scatter(
            x=[p[0] for p in pts], y=[p[1] for p in pts],
            mode='markers',
            marker=dict(color='white', size=7,
                        line=dict(color='#1F77B4', width=1.5)),
            hovertext=[f"{p[2]} ({_dc_co_label(p[3], unattributed)})"
                       f" — scale-up"
                       f"{' — planned' if p[0] > _today else ''}<br>"
                       f"{_dc_fmt_value(p[1], kind)}<br>"
                       f"{_dc_milestone_dates(p[0], site_shift(p[2]), hover_run_days, site_lag(p[2]))}"
                       for p in pts],
            hoverinfo='text', showlegend=False,
        ))

    _marker_trace([p for p in new_dots if p[0] <= _today], projected=False)
    _marker_trace([p for p in new_dots if p[0] > _today], projected=True)
    _scale_trace(scale_dots)
    if env:
        _peak_projected = include_future and cd > _today
        fig1.add_trace(go.Scatter(
            x=[end_x], y=[env_vals[-1]], mode='markers',
            marker=dict(color='white' if _peak_projected else '#1F77B4', size=13,
                        symbol='diamond', line=dict(color='#1F77B4', width=1.5)),
            hovertext=[f"{'Planned peak' if _peak_projected else 'Current'}: "
                       f"{cn} ({_dc_co_label(cco, unattributed)})<br>"
                       f"{_dc_fmt_value(cv, kind)}<br>"
                       f"{_dc_milestone_dates(cd, site_shift(cn), hover_run_days, site_lag(cn))}"],
            hoverinfo='text', showlegend=False,
        ))
    fig1.update_layout(**_dc_layout(
        log_scale, metric_label, x_start, x_end,
        y_range=_dc_yrange(_dc_visible_vals(env, x_start), log_scale),
        kind=kind))
    st.plotly_chart(fig1, width="stretch")
    _scope_note()
    if key in ('train_flop', 'train_flop_6mo', 'gpt5s', 'mythos'):
        with st.expander("How to read this"):
            _how_to_read()

    comp = _dc_company_series(series)
    peaks = {co: max(v for _, v, _ in steps)
             for co, steps in comp.items() if steps}
    ranked = sorted(peaks, key=lambda c: peaks[c], reverse=True)

    # ══════════════════════════════════════════════════════════════════════
    # Section 2: Current largest single data center by company (snapshot bar chart)
    # ══════════════════════════════════════════════════════════════════════
    st.subheader("Current largest single data center by company")
    st.caption("Each company's single biggest site as of today — not the sum of "
               "all its sites, and excluding any planned / under-construction "
               "buildout.")

    # Snapshot strictly as of today: the latest step dated on or before _today,
    # so planned future buildout never inflates the current bars.
    def _step_at_today(steps):
        cur = None
        for s in steps:
            if s[0] <= _today:
                cur = s
            else:
                break
        return cur

    snap = []
    for co in comp:
        s = _step_at_today(comp[co])
        # A company with nothing online today has no bar to draw.
        if s is not None and s[1] > 0:
            snap.append((co, s[1], s[2]))
    snap.sort(key=lambda t: t[1], reverse=True)
    fig_snap = go.Figure()
    fig_snap.add_trace(go.Bar(
        x=[s[1] for s in snap],
        y=[_dc_co_label(s[0], unattributed) for s in snap],
        orientation='h',
        marker=dict(color=[_dc_color(s[0], i) for i, s in enumerate(snap)]),
        text=[_dc_fmt_value(s[1], kind) for s in snap],
        textposition='outside',
        hovertext=[f"{_dc_co_label(s[0], unattributed)} — {s[2]}<br>"
                   f"{_dc_fmt_value(s[1], kind)}" for s in snap],
        hoverinfo='text',
    ))
    snap_xaxis = dict(title_text=f"Current {metric_label}",
                      type='log' if log_scale else 'linear',
                      gridcolor='rgba(0,0,0,0.12)', tickfont=dict(color='#222222'),
                      title_font=dict(color='#222222'))
    snap_range = _dc_yrange([s[1] for s in snap], log_scale)
    ticks = _dc_axis_ticks(snap_range, log_scale, kind)
    if ticks is not None:
        snap_xaxis.update(tickmode='array', tickvals=ticks[0],
                          ticktext=ticks[1])
    fig_snap.update_layout(
        height=max(300, 38 * len(snap) + 80),
        plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=120, r=70, t=10, b=40),
        font=dict(color='#222222'), showlegend=False,
        xaxis=snap_xaxis,
        yaxis=dict(autorange='reversed', tickfont=dict(color='#222222')),
    )
    st.plotly_chart(fig_snap, width="stretch")

    # ══════════════════════════════════════════════════════════════════════
    # Section 3: Largest single data center by company over time
    # ══════════════════════════════════════════════════════════════════════
    st.subheader("Largest single data center by company over time")
    st.caption("Each line is a company's biggest single site at that time "
               "(not the sum of all its sites). Solid = actual; dashed = planned "
               "/ under construction.")

    fig2 = go.Figure()
    if include_future:
        _dc_add_projection_band(fig2, _today, x_end)
    for i, co in enumerate(ranked):
        color = _dc_color(co, i)
        # The legend shows the marked label; grouping stays on the raw name.
        co_label = _dc_co_label(co, unattributed)
        steps = comp[co]
        (a_x, a_y), (p_x, p_y) = _dc_split_at(steps, _today, end_x)
        # Solid actual / dashed projected lines (hover handled by the dots).
        fig2.add_trace(go.Scatter(
            x=a_x, y=a_y, mode='lines',
            line=dict(color=color, width=2.5, shape='hv'),
            name=co_label, legendgroup=co, hoverinfo='skip',
        ))
        if p_x is not None:
            fig2.add_trace(go.Scatter(
                x=p_x, y=p_y, mode='lines',
                line=dict(color=color, width=2.5, shape='hv', dash='dash'),
                name=co_label, legendgroup=co, showlegend=False,
                hoverinfo='skip',
            ))
        # Filled dots where a *new* data center becomes the company's largest;
        # hollow dots where the same leading site scales up to a new capacity.
        new_dots, scale_dots = [], []
        prev_name, prev_val = None, None
        for s in steps:
            if s[2] != prev_name:
                new_dots.append(s)
            elif prev_val is not None and s[1] != prev_val:
                scale_dots.append(s)
            prev_name, prev_val = s[2], s[1]

        def _dot_trace(pts, hollow, label):
            if not pts:
                return
            fig2.add_trace(go.Scatter(
                x=[s[0] for s in pts], y=[s[1] for s in pts],
                mode='markers',
                marker=dict(size=6,
                            color='white' if hollow else color,
                            line=dict(color=color, width=1.5)),
                name=co_label, legendgroup=co, showlegend=False,
                hovertext=[
                    f"{co_label} — {s[2]} ({label})"
                    f"{' (planned)' if s[0] > _today else ''}<br>"
                    f"{_dc_fmt_value(s[1], kind)}<br>"
                    f"{_dc_milestone_dates(s[0], site_shift(s[2]), hover_run_days, site_lag(s[2]))}"
                    for s in pts],
                hoverinfo='text',
            ))

        _dot_trace(new_dots, hollow=False, label="new leading site")
        _dot_trace(scale_dots, hollow=True, label="scale-up")
    comp_vals = [v for steps in comp.values()
                 for v in _dc_visible_vals(steps, x_start)]
    fig2.update_layout(**_dc_layout(log_scale, metric_label, x_start, x_end,
                                    y_range=_dc_yrange(comp_vals, log_scale),
                                    height=500, show_legend=True, kind=kind))
    st.plotly_chart(fig2, width="stretch")

    st.caption("Data: Epoch AI, ‘Frontier Data Centers’ "
               "(epoch.ai/data/data-centers), CC-BY 4.0.")

    # ══════════════════════════════════════════════════════════════════════
    # Section 5: Largest company capacity when several sites are networked
    # ══════════════════════════════════════════════════════════════════════
    st.subheader("Largest data center by company over time "
                 "(including networking multiple data centers)")
    st.caption(
        "Each line is the **sum** of a company's biggest group of sites that "
        "could be networked into one training job; the selector sets what "
        "counts as a group. Solid = actual; dashed = planned.")

    basis = _DC_NETWORK_OPTIONS[net_label]
    if basis == 'all':
        cluster_of = None
    elif basis == 'none':
        cluster_of = {}
    else:
        cluster_of = _dc_network_site_clusters(level=basis)
    pooled = _dc_company_networked_series(series, cluster_of)
    pooled = {co: steps for co, steps in pooled.items() if steps}
    pool_ranked = sorted(pooled,
                         key=lambda c: max(v for _, v, _, _ in pooled[c]),
                         reverse=True)

    fig_pool = go.Figure()
    if include_future:
        _dc_add_projection_band(fig_pool, _today, x_end)
    for i, co in enumerate(pool_ranked):
        color = _dc_color(co, i)
        co_label = _dc_co_label(co, unattributed)
        steps = pooled[co]
        (a_x, a_y), (p_x, p_y) = _dc_split_at(steps, _today, end_x)
        fig_pool.add_trace(go.Scatter(
            x=a_x, y=a_y, mode='lines',
            line=dict(color=color, width=2.5, shape='hv'),
            name=co_label, legendgroup=co, hoverinfo='skip',
        ))
        if p_x is not None:
            fig_pool.add_trace(go.Scatter(
                x=p_x, y=p_y, mode='lines',
                line=dict(color=color, width=2.5, shape='hv', dash='dash'),
                name=co_label, legendgroup=co, showlegend=False,
                hoverinfo='skip',
            ))
        # One dot per capacity change; the hover names the cluster and the sites
        # in it, so it is clear which buildings the line is adding together.
        dots = [s for j, s in enumerate(steps)
                if j == 0 or s[1] != steps[j - 1][1]]
        fig_pool.add_trace(go.Scatter(
            x=[s[0] for s in dots], y=[s[1] for s in dots], mode='markers',
            marker=dict(size=6, color=color, line=dict(color=color, width=1.5)),
            name=co_label, legendgroup=co, showlegend=False,
            hovertext=[
                f"{co_label}{' (planned)' if s[0] > _today else ''}<br>"
                f"{_dc_fmt_value(s[1], kind)}"
                f"{f' — {s[3]}, {len(s[2])} sites' if s[3] else ''}"
                "<br>" + "<br>".join(f"• {n}" for n in s[2]) + "<br>"
                f"{_dc_milestone_dates(s[0], site_shift(s[2][0]), hover_run_days, site_lag(s[2][0]))}"
                for s in dots],
            hoverinfo='text',
        ))
    pool_vals = [v for steps in pooled.values()
                 for v in _dc_visible_vals(steps, x_start)]
    fig_pool.update_layout(**_dc_layout(log_scale, metric_label, x_start, x_end,
                                        y_range=_dc_yrange(pool_vals, log_scale),
                                        height=500, show_legend=True, kind=kind))
    st.plotly_chart(fig_pool, width="stretch")

    def _groups(basis):
        return ", ".join(lab for lab, b, _ in _DC_NETWORK_CLUSTERS if b == basis)

    if basis == 'none':
        scope = "No pooling: the chart above, redrawn. "
    elif basis == 'all':
        scope = "Every site a company has, summed — an upper bound, not a runnable job. "
    else:
        # List exactly the bases this level pools on, no more.
        scope = f"Curated groups. By proximity: {_groups('proximity')}. "
        if basis in ('fabric', 'plausible'):
            scope += f"By announced fabric: {_groups('fabric')}. "
        if basis == 'plausible':
            scope += (f"By plausible fabric (no link announced): "
                      f"{_groups('plausible')}. ")
        scope += "Everything else stands alone. "
    _fn_caption(
        scope.strip() + (" A shared site counts under each listed user."
                         if _DC_PARTY_OPTIONS[party_label] == 'tenant' else
                         " Every site is credited to the building's owner alone."),
        ("A shared site counts under each listed user",
         "So lines aren't additive across companies; unnamed tenants' halls fall "
         "to the landlord (\u2020).")
        if _DC_PARTY_OPTIONS[party_label] == 'tenant' else
        ("Every site is credited to the building's owner alone",
         "The tenant view instead counts a shared site under each listed user."))

    # By country: US vs China, extrapolated past the end of the recorded data.
    # Rebuilt without the host filter — country is about buildings, not tenants.
    _cty_series = _dc_series_for_metric(
        dc_view, key, cap_date=cap_date - timedelta(days=shift_days))
    if shift_days:
        _cty_series = {n: {'company': v['company'],
                           'companies': v.get('companies', [v['company']]),
                           'pts': [(d + timedelta(days=site_shift(n)), val)
                                   for d, val in v['pts']]}
                       for n, v in _cty_series.items()}
    _dc_render_country_panel(
        _cty_series, {dc['name']: _dc_site_country(dc) for dc in dc_view},
        cluster_of, dcs=dc_view, today=_today, cap_date=cap_date, x_start=x_start,
        metric_label=metric_label, kind=kind, log_scale=log_scale,
        shift_days=shift_days, include_future=include_future,
        pace_mode=_DC_CTY_PACE_OPTIONS[pace_label], since=cty_since,
        horizon=dc_end_year, show_cones=cty_cones, run_days=hover_run_days,
        shift_for=lambda c: _dc_timing_shift(timing_label, _run,
                                             _dc_release_lag(country=c)))

    # Per-company: does the buildout predict releases?
    _cc_company_buildout(_today, cfg["key"], kind)

    # Where the world's compute is, from published estimates rather than the
    # catalogue (which the diamonds show), carried forward by region.
    _render_world_shares(_today, datetime(max(2029, dc_end_year), 12, 31))

    # What the compute buys: the Compute ⟷ ECI exchange rate and the ECI
    # forecast. Its horizon runs to at least end-2029 whatever the chart range.
    _render_compute_eci(_today, include_future,
                        datetime(max(2029, dc_end_year), 12, 31))


def _cc_company_buildout(today, metric_key='perf', kind='sci'):
    """Per-company data-center buildout vs frontier model timing.

    Rendered at the bottom of the Data Centers tab. `metric_key`/`kind` come
    from the tab's capacity-metric selector and drive which metric defines (and
    formats) each "largest DC" capacity step.
    """
    st.subheader("Per-company: does the buildout predict release timing?")
    _fn_caption(
        "A pure timing test: each capacity step of a lab's single largest data "
        f"center, shifted forward {_CC_RELEASE_LAG_DAYS} days to the release "
        "date it implies, against when that lab's models actually shipped. "
        "Capability is ignored. 2024 onward; hollow circles are fallback matches.",
        (f"{_CC_RELEASE_LAG_DAYS} days", f"{_DAYS_2MO}d training + "
                                         f"{_CC_RUN_COMPLETION_LAG.days}d "
                                         "release lag."),
        ("Capability is ignored", "The only thing compared is *when*, never how "
                                  "good the model is."),
        ("fallback matches", "A cluster whose window holds no record-setting "
                             "release falls back to the lab's next release of "
                             "any kind, rather than showing nothing."))

    lab = st.selectbox("Company", _CC_PANEL_LABS, key="cc_company")
    attribution = _cc_lab_attribution(mtime=_dc_meta_mtime())
    milestones = _cc_lab_dc_milestones(lab, attribution, key=metric_key)
    fmodels = _cc_company_frontier_models(mtime=_eci_mtime()).get(lab, [])
    all_rel = _cc_company_all_releases(mtime=_eci_mtime()).get(lab, [])

    lag = timedelta(days=_CC_RELEASE_LAG_DAYS)
    ms_vis = [m for m in milestones if m[0] >= _CC_PANEL_START]
    fm_vis = [m for m in fmodels if m[0] >= _CC_PANEL_START]
    all_dates = [m[0] + lag for m in ms_vis] + [m[0] for m in fm_vis]
    if not all_dates:
        st.info(f"No 2024-onward data for {lab}.")
        return

    x_end = max(all_dates) + timedelta(days=45)

    # Match *causally*, not by nearest date. Two complementary matches use two
    # different clocks:
    #   • forward  — each DC step → the first frontier release on/after its
    #                *expected* date (step + 90d = train + release-prep lag),
    #                minus a 7d grace so a model that beat the pipeline by a few
    #                days still counts (see _CC_EARLY_GRACE_DAYS).
    #   • backward — each release → the most recent cluster that could have
    #                *trained* it: the latest step online at least one training
    #                run (60d) before the release. The extra ~1mo release lag
    #                isn't required here — a model can ship a few weeks faster
    #                than the full pipeline — but a cluster online less than a
    #                training run before the release still can't claim it.
    # Error = actual − expected (release − (step + 90d)), signed: positive = shipped
    # after the implied date; slightly negative = shipped faster than the pipeline.
    act_sorted = sorted(fmodels, key=lambda t: t[0])
    fm_keys = {(t[0], t[2]) for t in fmodels}

    def _responsible_cluster(release, name):
        return _cc_responsible_cluster(release, name, lab, milestones)

    # Which cluster the backward match hands each frontier release to.
    # _cc_forward_match consults it so the two directions can't name different
    # releases for the same cluster.
    fm_resp = {(d, n): _responsible_cluster(d, n)[0] for d, _e, n in fm_vis}

    expected = []
    for step in ms_vis:
        md, mp, mn = step
        pred = md + lag
        nm, fb = _cc_forward_match(step, act_sorted, all_rel, fm_resp, today)
        expected.append({
            'name': mn, 'step': md, 'perf': mp, 'pred': pred,
            'future': md > today, 'model': nm, 'fallback': fb,
            'err': (nm[0] - pred).days if nm else None})

    # Releases shown on the actual-release row: every frontier release, plus any
    # fallback a step pulled in. Both tables and the chart read this one list, so
    # they can't disagree about which releases exist.
    shown = list(fm_vis)
    for e in expected:
        if e['fallback'] and (e['model'][0], e['model'][2]) not in {(d, n) for d, _s, n in shown}:
            shown.append(e['model'])
    shown.sort(key=lambda t: t[0])

    # Per-release backward match (drives the connectors and the recall table).
    model_match = []
    for d, _e, n in shown:
        resp, pinned = _responsible_cluster(d, n)
        pred = (resp[0] + lag) if resp else None
        model_match.append({
            'date': d, 'name': n, 'resp': resp, 'pred': pred, 'pinned': pinned,
            'frontier': (d, n) in fm_keys,
            'err': (d - pred).days if pred else None})

    # ── Timeline: predicted release dates (top) vs actual releases (bottom) ──
    Y_PRED, Y_ACT = 1, 0
    fig = go.Figure()
    _dc_add_projection_band(fig, today, x_end)

    # Connector from each release down to the cluster that could have trained it
    # (its implied +90d date), colored by how far — early or late — the release
    # landed from that implied date.
    for m in model_match:
        if m['pred'] is None:
            continue
        ae = abs(m['err'])
        c = ('#2CA02C' if ae <= _CC_ON_TIME_DAYS else '#FF7F0E'
             if ae <= _CC_LATE_DAYS else '#D62728')
        fig.add_trace(go.Scatter(
            x=[m['pred'], m['date']], y=[Y_PRED, Y_ACT], mode='lines',
            line=dict(color=c, width=1.4), hoverinfo='skip', showlegend=False))

    pa = [e for e in expected if not e['future']]
    pf = [e for e in expected if e['future']]
    if pa:
        fig.add_trace(go.Scatter(
            x=[e['pred'] for e in pa], y=[Y_PRED] * len(pa), mode='markers',
            name=f'Predicted (DC + {_CC_RELEASE_LAG_DAYS}d)',
            marker=dict(symbol='diamond', size=11, color='#1F77B4',
                        line=dict(color='white', width=1)),
            hovertext=[f"{e['name']} — {_dc_fmt_value(e['perf'], kind)}<br>"
                       f"online {e['step']:%b %d, %Y} → predicts release "
                       f"~{e['pred']:%b %d, %Y}"
                       + (f"<br>first release after: {e['model'][2]} "
                          f"{e['model'][0]:%b %d, %Y} ({e['err']:+d}d)"
                          + ("<br><i>not an ECI record for this lab</i>"
                             if e['fallback'] else "")
                          if e['model'] else "<br>no release yet")
                       for e in pa],
            hoverinfo='text', showlegend=True))
    if pf:
        fig.add_trace(go.Scatter(
            x=[e['pred'] for e in pf], y=[Y_PRED] * len(pf), mode='markers',
            name='Predicted (planned DC)',
            marker=dict(symbol='diamond-open', size=11, color='#1F77B4',
                        line=dict(color='#1F77B4', width=1.6)),
            hovertext=[f"{e['name']} (planned) — {_dc_fmt_value(e['perf'], kind)}<br>"
                       f"online {e['step']:%b %d, %Y} → predicts release "
                       f"~{e['pred']:%b %d, %Y}" for e in pf],
            hoverinfo='text', showlegend=True))

    def _rel_hover(m):
        return (f"{m['name']}<br>released {m['date']:%b %d, %Y}"
                + ("" if m['frontier'] else
                   "<br><i>not an ECI record for this lab — shown because its "
                   "cluster had no record-setting release</i>")
                + (f"<br>trained on {m['resp'][2]} "
                   f"({_dc_fmt_value(m['resp'][1], kind)}, online "
                   f"{m['resp'][0]:%b %d, %Y})"
                   + ("<br><i>site pinned by hand, not the largest cluster</i>"
                      if m['pinned'] else "")
                   + f"<br>{m['err']:+d}d after implied "
                   f"{m['pred']:%b %d, %Y}"
                   if m['resp'] else "<br>predates any tracked cluster"))

    for is_front, nm, sym in ((True, 'Actual release', 'circle'),
                              (False, 'Release (no ECI record)', 'circle-open')):
        grp = [m for m in model_match if m['frontier'] is is_front]
        if not grp:
            continue
        fig.add_trace(go.Scatter(
            x=[m['date'] for m in grp], y=[Y_ACT] * len(grp),
            mode='markers', name=nm,
            marker=dict(symbol=sym, size=10, color='#2CA02C',
                        line=dict(color='white' if is_front else '#2CA02C',
                                  width=1 if is_front else 1.8)),
            hovertext=[_rel_hover(m) for m in grp],
            hoverinfo='text', showlegend=True))

    fig.update_layout(
        height=300, plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=120, r=30, t=20, b=40), font=dict(color='#222222'),
        legend=dict(orientation='h', y=1.18, x=0, font=dict(size=11, color='#222')),
        xaxis=dict(range=[_CC_PANEL_START, x_end], gridcolor='rgba(0,0,0,0.12)',
                   tickfont=dict(color='#222')),
        yaxis=dict(range=[-0.6, 1.6], tickmode='array', tickvals=[Y_ACT, Y_PRED],
                   ticktext=['Actual<br>release', 'Predicted<br>(DC + lag)'],
                   tickfont=dict(color='#222'), showgrid=False, zeroline=False))
    st.plotly_chart(fig, width="stretch")

    # ── Verdict line ──
    # Frontier releases only: the sentence is a claim about record-setting
    # models, and the fallbacks are in the panel precisely because they aren't
    # one. They get their own count instead of being averaged in.
    errs = [m['err'] for m in model_match if m['err'] is not None and m['frontier']]
    n_orphan = sum(1 for m in model_match if m['resp'] is None and m['frontier'])
    n_fb = sum(1 for m in model_match if not m['frontier'])
    if not milestones:
        st.info(f"Epoch tracks no {lab} data center, so its releases can't be "
                "timed against a buildout.")
    elif errs:
        med = int(np.median(errs))
        within = sum(1 for x in errs if abs(x) <= _CC_ON_TIME_DAYS)
        orphan_note = (f" {n_orphan} release(s) predate any tracked {lab} cluster."
                       if n_orphan else "")
        fb_note = (f" {n_fb} further release(s) shown (hollow) for clusters that "
                   "set no ECI record — not counted here."
                   if n_fb else "")
        _fn_line(
            f"**{lab}: frontier models ship a median {med:+d} days from the date "
            f"their largest cluster's capacity implies** — {within}/{len(errs)} "
            f"within {_CC_ON_TIME_DAYS} days of it."
            + (" Some clusters match nothing." if (orphan_note + fb_note).strip()
               else ""),
            ("their largest cluster's capacity implies",
             f"Capacity online + {_CC_RELEASE_LAG_DAYS}d. Landing within "
             f"{_CC_ON_TIME_DAYS} days of "
             "it is capacity-gated; large positive gaps mean the model was limited "
             "by something other than compute."),
            *([("Some clusters match nothing", (orphan_note + fb_note).strip())]
              if (orphan_note + fb_note).strip() else []))

    # The fallback releases are drawn hollow; say once why a real flagship can
    # turn up as a non-record.
    if any(e['fallback'] for e in expected):
        st.caption(
            "Hollow circles are not ECI records for this lab (Epoch rescoring can "
            "drop a real flagship off the running max) and are excluded from the "
            "median.")

    _fn_caption(
        f"Diamonds = capacity steps + {_CC_RELEASE_LAG_DAYS}d (hollow = "
        "planned) \u00b7 circles = releases \u00b7 connector colour = days off "
        f"the implied date (green \u2264{_CC_ON_TIME_DAYS}, orange "
        f"\u2264{_CC_LATE_DAYS}, red >{_CC_LATE_DAYS}). Dates "
        "only, never capability.",
        ("circles = releases", "A release matches only a cluster online "
                               f"\u2265 one training run "
                               f"({_CC_TRAIN_FLOOR_DAYS}d) before it; forward "
                               f"matches allow {_CC_EARLY_GRACE_DAYS}d early."))


def _render_world_shares(today, horizon):
    """Where the world's AI compute is, and where it is heading.

    Epoch's data-center catalogue covers a minority of the world's compute
    and is far denser for the US, so this is the outside view: the world
    identity (`_wc_stocks`) puts China's compute mix over the world total and
    splits the rest by published country estimates carried forward at each
    region's rate (the catalogue's own split as diamonds). Bottom of the Data
    Centers tab.
    """
    st.subheader("Share of world AI compute by region")

    # One grid from the tab's usual start to the horizon, with today in it
    # explicitly so the divider and the Today bars land on a sampled point.
    grid = _dc_cty_month_grid(_CC_X_START, horizon)
    dates = sorted(set([d for d in grid if d < today] + [today]
                       + [d for d in grid if d > today]))
    years = [(d - today).days / 365.25 for d in dates]
    i0 = dates.index(today)
    paths = _wc_share_paths(today, years, N_SAMPLES)
    central = _wc_central_shares(today, years)
    world, _cn_stock = _wc_stocks(today, years)
    world = world[:, 0] / 1e6
    shares = {lab: p[i0] for lab, p in paths.items()}
    catalogued = _wc_catalogued_shares(datasets.dc_all(), today)
    # The bars and headline read the central split, the same numbers the
    # projection's "Today" edge prints; the samples supply only the whiskers.
    med = {lab: float(v[i0]) for lab, v in central.items()}
    us, cn = _WC_LABELS[0], _WC_CN
    _identity = (
        f"Epoch's end-2025 chip-sales total, "
        f"{_WC_WORLD_END2025 / 1e6:.1f}M H100e, plus every chip made since: "
        "US-and-allied output from the CTS lithography report and China's "
        "domestic output from its compute mix (the China tab), each "
        f"year's chips retired {_CHIP_LIFE_YEARS} years later. Chips outside China count "
        f"{_WC_ARRIVAL_LAG_YEARS * 12:.0f} months after they are made, the "
        "arrival delay Epoch's chip imports explorer assumes (an assumption, "
        "not a measurement). Both count dense 8-bit H100e.")

    _fn_line(
        f"About **{med[us]:.0f}% ({_wc_range(shares[us])}) of the world's AI "
        f"compute is in the US** and **{med[cn]:.0f}% "
        f"({_wc_range(shares[cn])}) in mainland China** (80% ranges), of "
        f"about {world[i0]:.0f}M H100e installed worldwide. The tracked "
        f"sites alone say {catalogued.get(us, 0):.0f}% and "
        f"{catalogued.get(cn, 0):.0f}%.",
        ("80% ranges", "The Today bars' whiskers, from the same draws: "
                       "CTS's output, China's domestic and smuggled stocks "
                       "and the split outside China."),
        ("installed worldwide", _identity),
        ("tracked sites alone", "Epoch's catalogue, which the rest of this "
                                "tab reads: large frontier sites, mostly "
                                "American, so it overstates the US."))

    st.markdown("**Today**")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[med[l] for l in _WC_LABELS], y=list(_WC_LABELS), orientation='h',
        marker=dict(color=[_DC_REGION_COLORS.get(l, "#999999")
                           for l in _WC_LABELS], opacity=0.85),
        error_x=dict(
            type='data', symmetric=False,
            array=[max(float(np.percentile(shares[l], 90)) - med[l], 0.0)
                   for l in _WC_LABELS],
            arrayminus=[max(med[l] - float(np.percentile(shares[l], 10)), 0.0)
                        for l in _WC_LABELS],
            color='#444444', thickness=1.2, width=6),
        name="Best guess", hoverinfo='text',
        hovertext=[f"<b>{l}</b>: {_wc_band(shares[l])}<br>"
                   + "<br>".join(textwrap.wrap(_WC_NOTES[l], 60))
                   for l in _WC_LABELS]))
    fig.add_trace(go.Scatter(
        x=[catalogued.get(l, 0.0) for l in _WC_LABELS], y=list(_WC_LABELS),
        mode='markers',
        marker=dict(symbol='diamond', size=10, color='#FFFFFF',
                    line=dict(color='#222222', width=1.5)),
        name="Tracked data centers only", hoverinfo='text',
        hovertext=[f"{l}: {catalogued.get(l, 0.0):.1f}% of tracked H100e"
                   for l in _WC_LABELS]))
    layout = _dc_layout(False, "", 0, 100, height=300, show_legend=True)
    layout['xaxis'] = dict(layout['xaxis'], title_text="Share of world compute",
                           ticksuffix='%')
    # _dc_layout's y-axis is a value axis; here it holds region names, and a
    # linear type would render the bars against an empty numeric scale.
    layout['yaxis'] = dict(layout['yaxis'], type='category',
                           autorange='reversed', showgrid=False)
    layout['legend'] = dict(layout['legend'], orientation='h', y=-0.3)
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch")
    _fn_caption(
        "Whiskers are 80% ranges, one region at a time; shares are by "
        "location. Sources: Epoch AI "
        f"([smuggling]({_WC_SOURCE_SMUGGLING}), "
        f"[coverage]({_WC_SOURCE_COVERAGE}), "
        f"[chip sales]({_WC_SOURCE_CHIP_SALES}), "
        f"[chip imports]({_WC_SOURCE_CHIP_IMPORTS}), "
        f"[Stargate UAE]({_WC_SOURCE_STARGATE_UAE})), Reuters, "
        f"[CTS]({_DUV_SOURCE_URL}), IFP, the AI-2027 tracker, RAND.",
        ("80% ranges", "China's comes from the compute mix's ranges for "
                       "domestic chips and smuggling; the world total's from "
                       "CTS's low and high output, which the report gives as "
                       "scenarios, not quantiles, read here as 10th and "
                       f"90th, and from {_WC_US_WIDE_FROM} on widened to "
                       "the spread between forecasts where that is wider: "
                       f"{_WC_US_LOW_RATIO:.0%} of CTS's central (AI-2027's "
                       f"compute forecast) to {_WC_US_HIGH_RATIO:.0%} "
                       "(Epoch's measured chip-sales growth carried "
                       "forward); the split outside China from how much the "
                       "published estimates disagree. They don't add to 100. "
                       "Hover a bar for its sources."),
        ("by location", "Chinese firms' capacity abroad counts under SEA or "
                        "Other."))

    # ── The same split, carried forward ──
    st.markdown("**Where it is heading**")
    fig2 = go.Figure()
    for lab in _WC_LABELS:
        color = _DC_REGION_COLORS.get(lab, "#999999")
        band = [f"{np.percentile(paths[lab][i], 10):.0f}–"
                f"{np.percentile(paths[lab][i], 90):.0f}%"
                for i in range(len(dates))]
        fig2.add_trace(go.Scatter(
            x=dates, y=central[lab], name=lab, mode='lines',
            stackgroup='one', line=dict(width=0.5, color=color),
            fillcolor=f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},"
                      f"{int(color[5:7], 16)},0.75)",
            customdata=band,
            hovertemplate="%{y:.1f}% (80% CI %{customdata})"
                          "<extra>" + lab + "</extra>"))
    # Left of today is partly measured (China's stock to end-2025) and partly
    # back-run (the world before end-2025), right is the projection, and
    # neither half is a measured share — so the past is washed out rather
    # than shaded (a shaded band would sit *under* the filled areas and never
    # show). The divider is heavier than the other tabs' on purpose: it is the
    # only thing separating two halves that otherwise look alike.
    fig2.add_vrect(x0=_CC_X_START, x1=today, fillcolor='#FFFFFF', opacity=0.55,
                   line_width=0, layer='above')
    fig2.add_vline(x=today, line=dict(color='#222222', width=2))
    fig2.add_annotation(x=today, yref='paper', y=1.0, text='<b>Today</b>',
                        showarrow=False, xanchor='right', yanchor='bottom',
                        xshift=-4, font=dict(size=12, color='#222222'))
    fig2.add_annotation(x=dates[-1], yref='paper', y=1.0, text='projected →',
                        showarrow=False, xanchor='right', yanchor='bottom',
                        font=dict(size=10, color='#999999'))
    # Print each end's split in the band itself, so the change is readable
    # without hovering. Thin bands are skipped rather than overlapped.
    for edge, x, anchor, shift in ((i0, today, 'left', 5),
                                   (-1, dates[-1], 'right', -6)):
        base = 0.0
        for lab in _WC_LABELS:
            v = float(central[lab][edge])
            if v >= 4.0:
                fig2.add_annotation(
                    x=x, y=base + v / 2, text=f"{v:.0f}%", showarrow=False,
                    xanchor=anchor, xshift=shift,
                    font=dict(size=11, color=(
                        '#FFFFFF' if lab in (_WC_LABELS[0], _WC_LABELS[1])
                        else '#222222')))
            base += v
    layout2 = _dc_layout(False, "Share of world compute", _CC_X_START,
                         dates[-1], y_range=[0, 100], show_legend=True,
                         height=360)
    fig2.update_layout(**layout2)
    fig2.update_layout(hovermode='x unified')
    fig2.update_yaxes(ticksuffix='%')
    st.plotly_chart(fig2, width="stretch")
    _ci_date, _ci_share, _ci_cn, _ci_world = _WC_CHIP_IMPORTS_CHINA
    _ci_ours = _wc_central_shares(
        today, [(_ci_date - today).days / 365.25])[cn][0]
    _cts_last = load_duv_production(_duv_mtime())["us"][-1][0]
    _fn_caption(
        f"China is its compute mix inside China over a world total that goes "
        f"from {world[i0]:,.0f}M H100e today to {world[-1]:,.0f}M by "
        f"{dates[-1]:%b %Y}; the other regions split the rest at their "
        "central rates from today's split. "
        f"At end-{_ci_date:%b %Y} it reads China at {_ci_ours:.1f}%, "
        f"against {_ci_share:.1f}% in Epoch's chip imports explorer.",
        ("world total", _identity + " Log-linear between year-ends; before "
                        "end-2025 the world runs back at its 2026 growth, "
                        f"and past CTS's last year ({_cts_last}) at that "
                        "year's."),
        ("central rates", "Rates: "
         + ", ".join(f"{lab.replace(' domestic', '')} {mid:g}×/yr"
                     for lab, mid, _, _ in _WC_GROWTH)
         + ". Only their ratios matter. Hover the chart for each region's 80% "
           "range, one region at a time."),
        ("today's split", "The split outside China is set from the "
                          "published estimates; hover a bar above for its "
                          "sources."),
        ("chip imports explorer",
         f"[Epoch]({_WC_SOURCE_CHIP_IMPORTS}): China {_ci_cn / 1e6:.2f}M "
         f"H100e, domestic production included, of {_ci_world / 1e6:.2f}M "
         "arrived worldwide. A check, not an input."))


def _render_compute_eci(_today, include_future, horizon, run_days=_DAYS_2MO):
    """Compute ⟷ ECI exchange rate, the two engines, and the ECI forecast.

    The bottom of the Data Centers tab. Fits the lab-only train-FLOP frontier
    (`_cc_trainflop_frontier`) at `run_days`, dated to run-finished.
    """
    run_key = 'train_flop_6mo' if run_days == _DAYS_6MO else 'train_flop'
    run_mo = run_days // 30
    # Shift capacity dates to the "Training run finished" milestone: a site
    # online at D has trained a model by D+run. The catalogue cap never drops
    # below end-2028, so the segment fits (whose eras all end by Jan 2029) do
    # not move with the horizon.
    cap_date = ((datetime(max(2028, horizon.year), 12, 31) if include_future
                 else _today)
                + timedelta(days=_dc_timing_shift("Training run finished",
                                                  run_days)))
    frontier = _cc_trainflop_frontier(datasets.dc_all(), cap_date, key=run_key,
                                      run_days=run_days)
    if not frontier:
        st.warning("No data-center data available.")
        return
    # The compute frontier itself is not charted; its segment fits supply the
    # capacity growth rates the sections below project on.
    fits = _cc_segment_fits(frontier, _today)

    # ══════════════════════════════════════════════════════════════════════
    # Section 1: The exchange rate — how much capability per FLOP, and how fast
    # that exchange rate improves (algorithmic efficiency / iso-ECI)
    # ══════════════════════════════════════════════════════════════════════
    st.subheader("Compute ⟷ ECI")
    cc_rows = load_eci_compute(mtime=_eci_mtime())
    dec = _cc_decomp(cc_rows)
    eff = _cc_efficiency(cc_rows)
    if dec is None or eff is None:
        st.warning("Not enough models with both ECI and training-compute data.")
        return

    st.markdown(
        "| Exchange rate | Value | What it means |\n"
        "|---|---|---|\n"
        f"| Compute → capability | **+{eff['eci_per_oom']:.0f} ECI** per 10× compute "
        "| at a fixed moment in time |\n"
        f"| Capability gets cheaper | **−{eff['g_central']:.1f} OOM/yr** "
        f"(÷{eff['algo_mult']:.1f}/yr) | hold ECI fixed → less compute needed |")
    _fn_caption(
        f"Based on {dec['n']} models reporting training compute. Row 2 is "
        "algorithmic efficiency.",
        ("algorithmic efficiency", "Better architectures, data, RL, "
                                   "post-training, scaffolding \u2014 i.e. "
                                   "\u201ceffective compute per real "
                                   "operation\u201d going up."))

    # Iso-ECI scatter: compute vs date. Continuous ECI-by-color reads poorly, so
    # we use discrete capability bands — each band's dots and its downward fit
    # line share a distinct color; models outside any band are grey context.
    _BAND_COLORS = {105: '#4C78A8', 115: '#F58518', 125: '#54A24B'}
    band_centers = {b['center'] for b in eff['bands']}

    def _in_band(m, c):
        return abs(m['eci'] - c) <= _CC_BAND_HALFWIDTH

    figx = go.Figure()
    other = [m for m in cc_rows if not any(_in_band(m, c) for c in band_centers)]
    figx.add_trace(go.Scatter(
        x=[m['date'] for m in other], y=[10.0 ** m['log10_flop'] for m in other],
        mode='markers', marker=dict(size=5, color='#D9D9D9', line=dict(width=0)),
        text=[f"{m['name']}<br>ECI {m['eci']:.0f}" for m in other],
        hoverinfo='text', name='outside bands', showlegend=True))
    for bseg in eff['bands']:
        c = bseg['center']
        col = _BAND_COLORS.get(c, '#D62728')
        rate = 10 ** (-bseg['slope'])
        mem = [m for m in cc_rows if _in_band(m, c)]
        figx.add_trace(go.Scatter(
            x=[m['date'] for m in mem], y=[10.0 ** m['log10_flop'] for m in mem],
            mode='markers',
            marker=dict(size=7, color=col, line=dict(color='white', width=0.5)),
            text=[f"{m['name']}<br>ECI {m['eci']:.0f}" for m in mem],
            hoverinfo='text', legendgroup=str(c),
            name=f"ECI {c}±{_CC_BAND_HALFWIDTH:.0f}  →  compute ÷{rate:.1f}/yr",
            showlegend=True))
        figx.add_trace(go.Scatter(
            x=bseg['fit_x'], y=[10.0 ** v for v in bseg['fit_y']], mode='lines',
            line=dict(color=col, width=2.5, dash='dot'),
            legendgroup=str(c), hoverinfo='skip', showlegend=False))
    figx.update_layout(
        height=440, plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=70, r=20, t=10, b=40), font=dict(color='#222222'),
        legend=dict(font=dict(size=11, color='#222'), x=0.01, y=0.99,
                    bgcolor='rgba(255,255,255,0.75)', bordercolor='#DDD',
                    borderwidth=1),
        xaxis=dict(gridcolor='rgba(0,0,0,0.12)', tickfont=dict(color='#222'),
                   title_font=dict(color='#222')),
        yaxis=dict(gridcolor='rgba(0,0,0,0.12)'))
    _cc_logop_yaxis(figx, "Training compute (log₁₀ OP)")
    st.plotly_chart(figx, width="stretch")
    _fn_caption(
        "The compute needed to stay in a band slopes <i>down</i> over time "
        "\u2014 that downward slope is the efficiency rate.",
        ("a band", "Each colored set is a fixed-capability band (ECI \u00b1 "
                   f"{_CC_BAND_HALFWIDTH:.0f}); its matching dotted line is the "
                   "within-band fit. Grey dots sit outside these bands."))

    # Time-to-cheaper table.
    st.markdown("**Time to reach the same ECI at less compute** "
                f"(central ≈{eff['g_central']:.2f} OOM/yr; range "
                f"{eff['g_lo']:.2f}–{eff['g_hi']:.2f} from the band vs all-data fits):")
    tmd = ["| Compute reduction | Time to match capability | Range |",
           "|---|---|---|"]
    for f in (2, 5, 10):
        tm = eff['times'][f]
        tmd.append(f"| **{f}× less** | ~{_pc_span(tm['central'], 0)} | "
                   f"{_pc_span(tm['lo'], 0)}–{_pc_span(tm['hi'], 0)} |")
    st.markdown("\n".join(tmd))
    _fn_caption(
        f"Inverse regression gives \u2212\u03b2\u209c = {eff['g_inv']:.2f} "
        f"OOM/yr (R\u00b2 {eff['r2']:.2f}); the iso-ECI bands give a median "
        f"{eff['band_median']:.2f} OOM/yr. This is total capability efficiency.",
        ("Inverse regression", "log10(OP) = \u03b1\u00b7ECI + "
                               "\u03b2\u209c\u00b7t + c."),
        ("total capability efficiency", "ECI rewards reasoning/RL/post-training, "
                                        "so this runs faster than "
                                        "pure-pretraining algorithmic "
                                        "efficiency."))

    # Mirror image: hold compute fixed, watch ECI climb.
    isoc = _cc_iso_compute(cc_rows)
    if isoc is not None:
        _fn_line(
            "**The mirror image — same compute, rising capability.** A model "
            f"trained on the same compute a year later scores about "
            f"**+{isoc['eci_per_yr']:.0f} ECI points** higher.",
            ("The mirror image", "Same engine as the chart above, axes flipped: "
                                 "hold the compute budget fixed and watch ECI "
                                 "climb."),
            ("higher", f"Range {isoc['lo']:.0f}\u2013{isoc['hi']:.0f} across "
                       "budgets."))
        _CBAND_COLORS = {23.5: '#8C6BB1', 24.5: '#3690C0', 25.5: '#02818A'}

        def _in_cband(m, c):
            return abs(m['log10_flop'] - c) <= _CC_CBAND_HALFWIDTH

        cband_centers = {b['center'] for b in isoc['bands']}
        figc = go.Figure()
        cother = [m for m in cc_rows
                  if not any(_in_cband(m, c) for c in cband_centers)]
        figc.add_trace(go.Scatter(
            x=[m['date'] for m in cother], y=[m['eci'] for m in cother],
            mode='markers', marker=dict(size=5, color='#D9D9D9', line=dict(width=0)),
            text=[f"{m['name']}<br>ECI {m['eci']:.0f}" for m in cother],
            hoverinfo='text', name='outside bands', showlegend=True))
        for bseg in isoc['bands']:
            c = bseg['center']
            col = _CBAND_COLORS.get(c, '#02818A')
            mem = [m for m in cc_rows if _in_cband(m, c)]
            figc.add_trace(go.Scatter(
                x=[m['date'] for m in mem], y=[m['eci'] for m in mem],
                mode='markers',
                marker=dict(size=7, color=col, line=dict(color='white', width=0.5)),
                text=[f"{m['name']}<br>ECI {m['eci']:.0f}" for m in mem],
                hoverinfo='text', legendgroup=str(c),
                name=f"~{_logop_num(c)} log OP  →  +{bseg['slope']:.0f} ECI/yr",
                showlegend=True))
            figc.add_trace(go.Scatter(
                x=bseg['fit_x'], y=bseg['fit_y'], mode='lines',
                line=dict(color=col, width=2.5, dash='dot'),
                legendgroup=str(c), hoverinfo='skip', showlegend=False))
        figc.update_layout(
            height=420, plot_bgcolor='white', paper_bgcolor='white',
            margin=dict(l=55, r=20, t=10, b=40), font=dict(color='#222222'),
            legend=dict(font=dict(size=11, color='#222'), x=0.01, y=0.99,
                        bgcolor='rgba(255,255,255,0.75)', bordercolor='#DDD',
                        borderwidth=1),
            xaxis=dict(gridcolor='rgba(0,0,0,0.12)', tickfont=dict(color='#222'),
                       title_font=dict(color='#222')),
            yaxis=dict(title_text="ECI score", gridcolor='rgba(0,0,0,0.12)',
                       tickfont=dict(color='#222'), title_font=dict(color='#222')))
        st.plotly_chart(figc, width="stretch")
        _fn_caption(
            "Each dotted line slopes <i>up</i> \u2014 that's ECI gained per year at "
            "a constant compute budget.",
            ("Each dotted line", "Each colored set is a fixed compute band "
                                 f"(log\u2081\u2080 OP \u00b1 "
                                 f"{_CC_CBAND_HALFWIDTH:.1f} dex). Same engine as "
                                 "the chart above, axes flipped."))

        # Mirror of the time-to-cheaper table: hold the compute budget fixed and
        # read off the ECI gained over time. The last column converts that gain to
        # the compute multiplier it's worth (via the exchange rate), tying this
        # table back to the one above.
        st.markdown("**ECI gained at a fixed compute budget** "
                    f"(central ≈{isoc['eci_per_yr']:.0f} ECI/yr; range "
                    f"{isoc['lo']:.0f}–{isoc['hi']:.0f} across budgets):")
        epo = eff['eci_per_oom']
        imd = ["| Time at same compute | ECI gained | Range | Worth ~ |",
               "|---|---|---|---|"]
        for yrs in (1, 2, 3):
            c = isoc['eci_per_yr'] * yrs
            lo, hi = isoc['lo'] * yrs, isoc['hi'] * yrs
            oom = c / epo if epo else float('nan')
            imd.append(f"| **{yrs} year{'s' if yrs > 1 else ''}** | "
                       f"+{c:.0f} ECI | +{lo:.0f} to +{hi:.0f} | "
                       f"{10 ** oom:.0f}× more compute |")
        st.markdown("\n".join(imd))
        _fn_caption(
            f"At a constant budget, a year's algorithmic progress adds "
            f"~{isoc['eci_per_yr']:.0f} ECI \u2014 the same capability you'd "
            f"otherwise have to buy with "
            f"~{10 ** (isoc['eci_per_yr'] / epo):.0f}\u00d7 more compute.",
            ("more compute", f"At {epo:.0f} ECI per \u00d710 compute. The mirror "
                             "image of the table above: there capability gets "
                             "cheaper, here the same spend buys more."))

    # Two engines — what a compute slowdown really costs. Flows on from the
    # exchange-rate section above (no separate header).
    eci_per_oom = eff['eci_per_oom']
    g_frontier = dec['frontier_compute_oom']          # frontier-model physical OOM/yr
    obs_slope = dec['eci_frontier_slope']             # observed frontier ECI pts/yr
    g_recent = fits[-2]['slope_oom'] if len(fits) >= 2 else g_frontier   # capacity now
    g_planned = fits[-1]['slope_oom'] if len(fits) >= 1 else g_recent    # capacity planned

    # Algorithmic efficiency is bracketed by the two views of Section 2, which
    # disagree by ~2× (regression dilution). Low end = iso-ECI (hold capability,
    # compute falls); high end = iso-compute (hold compute, ECI rises) converted
    # to OOM/yr via the neutral (geometric-mean) exchange rate. The truth sits
    # between; we report the band and use the geometric mean as central.
    g_algo_lo = eff['g_central']                      # iso-ECI family, OOM/yr
    xr_neutral = (dec['a_partial'] * eci_per_oom) ** 0.5 if dec['a_partial'] > 0 else eci_per_oom
    g_algo_hi = (isoc['eci_per_yr'] / xr_neutral) if (isoc and xr_neutral > 0) else g_algo_lo
    if g_algo_hi < g_algo_lo:
        g_algo_lo, g_algo_hi = g_algo_hi, g_algo_lo
    g_algo_mid = (g_algo_lo * g_algo_hi) ** 0.5

    def _phys_share(g_algo):
        return g_recent / (g_recent + g_algo) if (g_recent + g_algo) else 0.0

    share_hi = _phys_share(g_algo_lo)                 # compute-favorable
    share_mid = _phys_share(g_algo_mid)
    share_lo = _phys_share(g_algo_hi)                 # algo-favorable

    # No live number in the heading: its anchor is a shareable `?to=` link.
    st.markdown(
        "#### Physical compute  +  algorithmic efficiency  →  effective compute")
    st.caption(
        f"The frontier climbs ~{obs_slope:.0f} ECI/yr. "
        "The two views above (compute-constant and ECI-constant) disagree by ~2× "
        "due to regression dilution, so each engine below is given as a range.")
    phys_lo, phys_hi = obs_slope * share_lo, obs_slope * share_hi
    algo_lo, algo_hi = obs_slope * (1 - share_hi), obs_slope * (1 - share_lo)
    e1, e2, e3 = st.columns(3)
    e1.metric("Physical compute", f"~{phys_lo:.0f}–{phys_hi:.0f} ECI/yr",
              f"×{10**g_recent:.1f}/yr capacity")
    e2.metric("Algorithmic efficiency", f"~{algo_lo:.0f}–{algo_hi:.0f} ECI/yr",
              "iso-ECI ↔ iso-compute")
    e3.metric("Compute's share of ECI growth",
              f"{share_lo*100:.0f}–{share_hi*100:.0f}%",
              f"≈ {_frac_words(share_lo)} to {_frac_words(share_hi)}")
    _fn_caption(
        f"The \u00d7{10**g_recent:.1f}/yr capacity pace comes from the "
        "catalogue above, on lab-attributable sites only.",
        ("lab-attributable sites only",
         f"The \u201c{fits[-2]['label'] if len(fits) >= 2 else ''}\u201d fit of "
         "the largest-lab-site train-FLOP series, restricted to sites "
         "attributable to a model-shipping lab \u2014 neutral hosts excluded, "
         "deliberately stricter than that tab's own record line."))
    st.markdown(
        f"So **physical compute drives roughly {_frac_words(share_lo)} to "
        f"{_frac_words(share_hi)}** of the "
        f"~{obs_slope:.0f} ECI-points/yr.")

    # Distillation control: the same regression on frontier-grade models only —
    # near-frontier ECI at frontier-scale compute, the subset that could not
    # lean on a stronger teacher.
    fg = _cc_frontier_grade_algo(
        cc_rows, load_eci_frontier(mtime=_eci_mtime(), full_window=True))
    share_fg = None
    if fg is not None:
        xr_fg = ((fg['a_partial'] * eci_per_oom) ** 0.5
                 if fg['a_partial'] > 0 else xr_neutral)
        if xr_fg > 0:
            share_fg = _phys_share(fg['b_time'] / xr_fg)
            _lvl = _cc_cn_level_offset(cc_rows)
            _lvl_note = (
                f" China's edge is a level, not a rate: at matched compute and "
                f"date its models sit ~{_lvl[0]:+.0f} ECI above US peers "
                f"(n={_lvl[1]}), while the two countries' iso-compute slopes "
                "are indistinguishable." if _lvl else "")
            _fn_caption(
                f"<b>Distillation control:</b> refitting on frontier-grade models "
                f"slows the time coefficient, so at the frontier the algo engine is "
                f"smaller and compute's share is nearer ~{share_fg * 100:.0f}% even on "
                "the algo-favorable estimator.",
                ("frontier-grade models",
                 f"Within 5 ECI of the running frontier at release AND trained "
                 f"within {_CC_FG_FLOP_MARGIN:.0f} OOM of the frontier run, "
                 f"n={fg['n']}. The compute screen matters: near-frontier ECI at "
                 "10\u2013100\u00d7 less compute is the distillation fingerprint "
                 "itself (DeepSeek, Qwen, Kimi), so a capability margin alone "
                 "admits the heaviest distillers to the control." + _lvl_note),
                ("slows the time coefficient",
                 f"+{fg['b_time']:.1f} ECI/yr at fixed compute vs "
                 f"+{dec['b_time']:.1f} all-model \u2014 followers ride a teacher, "
                 "the frontier cannot. The compute coefficient does <i>not</i> "
                 f"steepen (+{fg['a_partial']:.1f} vs +{dec['a_partial']:.1f} per "
                 "\u00d710): reasoning-era models reach the frontier at "
                 "sub-frontier compute."))

    # One 100%-of-growth split bar. The boundary between the two engines isn't
    # pinned down, so the contested middle (iso-compute share → iso-ECI share) is
    # drawn as a hatched band, with a solid line marking the central-view split.
    algo_min = (1 - share_hi) * 100          # guaranteed-algorithmic share
    contested = (share_hi - share_lo) * 100  # boundary could lie anywhere here
    phys_min = share_lo * 100                # guaranteed-physical share
    central_split = (1 - share_mid) * 100    # central-view boundary (algo share)
    figs = go.Figure()
    figs.add_trace(go.Bar(
        y=[''], x=[algo_min], orientation='h', name='Algorithmic efficiency',
        marker_color='#1F77B4', hovertemplate='Algorithmic ≥%{x:.0f}%<extra></extra>'))
    figs.add_trace(go.Bar(
        y=[''], x=[contested], orientation='h', name='contested boundary',
        marker=dict(color='#ECECEC',
                    pattern=dict(shape='/', fgcolor='#9AA0A6', size=8, solidity=0.35)),
        hovertemplate='either engine: %{x:.0f}%<extra></extra>'))
    figs.add_trace(go.Bar(
        y=[''], x=[phys_min], orientation='h', name='Physical compute',
        marker_color='#D62728', hovertemplate='Physical ≥%{x:.0f}%<extra></extra>'))
    figs.add_annotation(x=algo_min / 2, y=0, text='Algorithmic', showarrow=False,
                        font=dict(color='white', size=13))
    figs.add_annotation(x=algo_min + contested + phys_min / 2, y=0, text='Physical',
                        showarrow=False, font=dict(color='white', size=13))
    figs.add_vline(x=central_split, line=dict(color='#111', width=2.5),
                   annotation_text=f'central view (~{share_mid*100:.0f}% physical)',
                   annotation_position='top', annotation_yshift=2,
                   annotation_font=dict(size=10, color='#111'))
    if share_fg is not None:
        figs.add_vline(x=(1 - share_fg) * 100,
                       line=dict(color='#555555', width=1.8, dash='dash'),
                       annotation_text=f'frontier-grade (~{share_fg*100:.0f}%)',
                       annotation_position='bottom',
                       annotation_font=dict(size=10, color='#555555'))
    figs.update_layout(
        barmode='stack', height=190, plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=10, r=10, t=28, b=30), font=dict(color='#222222'),
        legend=dict(orientation='h', y=-0.55, x=0.5, xanchor='center',
                    font=dict(size=11, color='#222')),
        xaxis=dict(title_text="Share of frontier ECI growth", range=[0, 100],
                   ticksuffix='%', gridcolor='rgba(0,0,0,0.12)',
                   tickfont=dict(color='#222'), title_font=dict(color='#222')),
        yaxis=dict(showticklabels=False))
    st.plotly_chart(figs, width="stretch")
    _fn_caption(
        f"<b>Hatched band</b> = physical compute's contested share, "
        f"<b>{share_lo*100:.0f}\u2013{share_hi*100:.0f}%</b>; <b>solid "
        f"line</b> = central view (~{share_mid*100:.0f}%). Algorithms are the "
        "rest.",
        ("contested share", "Low = iso-compute fit, high = iso-ECI fit. "
                            "Frontier-model compute growth "
                            f"(\u00d7{10**g_frontier:.1f}/yr) argues for the "
                            "high end."))

    _top_band = (max(isoc['bands'], key=lambda b: b['center'])
                 if isoc and isoc.get('bands') else None)
    # st.warning takes no HTML, so the caveats render as a flagged markdown
    # line rather than a yellow box — the hovers are worth more than the box.
    _fn_line(
        "\u26a0\ufe0f **Caveats.** Order-of-magnitude, not forecasts. The two "
        "engines aren't independent; ECI is not pretraining efficiency; "
        "cheap-model data is sparse; and the capacity series is a ceiling"
        + ("; the iso-compute rates include distillation." if _top_band else "."),
        ("aren't independent", "Algorithmic progress is compute-fed, so a "
                               "physical slowdown drags the algorithmic rate "
                               "too, making a stall worse than the "
                               "\u2153\u2013\u00bd shown."),
        ("not pretraining efficiency", "ECI bundles post-training/RL, so this is "
                                       "total-capability efficiency."),
        ("cheap-model data is sparse", "Labs rarely retrain small models to "
                                       "re-hit old levels (Qwen, Kimi, "
                                       "distilled MoEs)."),
        ("a ceiling", f"The {run_mo}mo-capacity series is a ceiling, not "
                      "per-model training compute."),
        *([("include distillation", "Which the frontier itself cannot use "
                                    "\u2014 the top compute band runs "
                                    f"+{_top_band['slope']:.0f} vs "
                                    f"+{isoc['eci_per_yr']:.0f} ECI/yr central. "
                                    "The frontier-grade refit above is the "
                                    "control.")] if _top_band else []))
    _fn_caption(
        "Data: Epoch AI Capabilities Index + Frontier Data Centers. The "
        "efficiency band spans two OLS directions.",
        ("two OLS directions", "Iso-ECI (compute on ECI+time) and iso-compute "
                               "(ECI on compute+time), which bracket the true "
                               "rate (errors-in-variables dilution). Frontier "
                               "rates use the running-max-ECI subset."))

    # ══════════════════════════════════════════════════════════════════════
    # ECI Forecasts — quarterly frontier projection to the horizon
    # ══════════════════════════════════════════════════════════════════════
    st.subheader("ECI Forecasts")
    _cc_eci_forecast(cc_rows, frontier, _today, obs_slope, g_recent, g_planned,
                     share_lo, share_mid, share_hi, horizon=horizon)
