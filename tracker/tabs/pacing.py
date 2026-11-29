"""The Pacing tab (`render_pacing`): the plan builder, the US pause and why it plays out as it does."""

from datetime import datetime, timedelta
import bisect

import numpy as np
import pandas
import plotly.graph_objects as go
import streamlit as st

import takeoff_model as takeoff

from tracker import datasets
from tracker.config import N_SAMPLES
from tracker.dates import _pc_add_months
from tracker.fmt import _log_op, _pc_span, pretty
from tracker.stats import _pctiles
from tracker.captions import _fn_caption, _fn_line, _heading_anchor, _newest, _tab_intro
from tracker.widgets import _ss_number_input
from tracker.today_forward import _gap_hover, _tf
from tracker.fig_memo import _fig_memo
from tracker.data.eci import _eci_mtime, load_eci_compute, load_eci_frontier
from tracker.data.datacenters import _DAYS_2MO, _DAYS_6MO
from tracker.ship_lag import _ship_lag, _SHIP_LAG_DEFAULTS
from tracker.models.eci_metr import _eci_to_metr_p50_min, _eci_to_metr_p80_min
from tracker.models.datacenters import (
    _CC_CN_COMPUTE_HI, _CC_CN_COMPUTE_LO, _dc_add_projection_band, _DC_CN_ACCESS_ABROAD,
    _DC_CN_USABLE, _DC_CN_USABLE_LOGIT_SD, _dc_color, _dc_country_groups, _dc_country_steps,
    _DC_CTY_CN, _DC_CTY_CN_ACCESS, _DC_CTY_CN_DOMESTIC, _DC_CTY_COLORS, _dc_cty_fit,
    _DC_CTY_OTHER_COLORS, _DC_CTY_PLAN_HORIZON_DAYS, _DC_CTY_US, _DC_DEFAULTS,
    _dc_hidden_companies, _DC_NETWORK_OPTIONS, _dc_network_site_clusters, _dc_series_for_metric,
    _dc_site_country, _dc_through, _DC_TIMING_OPTIONS, _dc_timing_shift,
    _dc_unattributed_companies, _dc_with_party, _PC_HORIZON, _pc_projection,
)
from tracker.models.china_sources import (
    _CN_SOURCES, _cn_src_channel_cut, _CN_SRC_CHIP_PERF_GROWTH, _cn_src_compute_ratio,
    _cn_src_growth_kw, _CN_SRC_IN_CHINA, _CN_SRC_LEGAL_COUNT_GROWTH, _cn_src_mtime,
    _CN_SRC_PROJ_YEARS, _CN_SRC_SMUGGLED_COUNT_GROWTH, _CN_SRC_SOURCE_IFP, _cn_src_supply_cut,
    _cn_src_with_policy, _DUV_CN_OUTPUT_GROWTH_RANGE, _duv_cut_path, _duv_policy_cut,
    _DUV_SERVICE_DECAY_MAX, _DUV_SOURCE_URL, _DUV_WAFER_BY, _DUV_WAFER_FROM,
    _DUV_WAFER_SHARE_NOW, load_china_compute_sources,
)
from tracker.models.china import (
    _CC_CHANNELS, _cc_cn_channels, _cc_cn_crossing_sim, _cc_cn_level_offset, _cc_cn_pace_band,
    _cc_country_frontier, _cc_country_pace_check, _cc_decomp, _cc_frontier_anchor,
    _cc_frontier_eci_slope, _cc_frontier_level_sd, _cc_innovation_algo_band,
    _cc_iso_compute_rate, _cc_logop_yaxis, _CC_PROJECTED, _cc_pure_innovation_band,
    _cc_rate_calibration, _cc_release_gap_days, _CC_SOURCES_HEAD, _cc_us_compute_band,
    _pc_cn_installed, _pc_us_installed,
)
from tracker.models.rsi_evidence import _RSI_DEFAULTS
from tracker.models.takeoff import (
    _PC_HOLD, _tk_cut_start, _TK_R_REF_PARALLEL, _tk_seed, _tk_ultra_eci,
)
from tracker.models.pacing import (
    _pc_add_phase, _PC_AI_OPTIONS, _pc_ai_rule, _pc_apply_preset, _pc_at_years, _PC_BAN_OPTIONS,
    _pc_ban_rule, _PC_CAP_OPTIONS, _pc_cap_rule, _pc_capacity_at, _PC_CHANNEL_LABELS,
    _PC_CN_RUN_MAX, _pc_compute_lead, _pc_compute_lead_band, _pc_compute_payoff,
    _pc_compute_total, _pc_cross_years, _pc_crossing_idx, _pc_cut_equivalent, _PC_CUT_OPTIONS,
    _pc_cut_schedule, _pc_cut_spans, _PC_DEFAULTS, _pc_dist_cut_label, _PC_DIST_CUT_OPTIONS,
    _pc_dist_keep, _PC_DIST_PER_OOM, _PC_DOM_SLOW_MAX, _PC_ECI_VIEW_PAST_ULTRA, _PC_END_YEARS,
    _pc_entity_rows, _pc_eta_dates, _pc_even_odds_start, _pc_first_phase_mo, _pc_fmt_horizon,
    _PC_HBM_CUT, _pc_idx_date, _PC_IFP_MO_PER_OOM, _pc_internal_pts, _PC_LEAD, _PC_LIFT_OPTIONS,
    _pc_loading, _pc_loading_start, _PC_MS_SYMBOL, _pc_pace_changes, _PC_PACE_COLOR,
    _pc_pace_label, _PC_PACE_OPTIONS, _pc_pace_plan, _pc_pace_rule_label, _pc_pace_windows,
    _pc_paced_clock, _PC_PARTY_OPTIONS, _PC_PAUSE_MO_MAX, _pc_payoff_fit, _PC_PAYOFF_OPTIONS,
    _pc_phase_effect, _PC_PHASE_HELP, _pc_phase_kind, _PC_PHASE_KINDS, _pc_plan_crossing,
    _pc_plan_phases, _pc_plan_presets, _PC_PLAN_USE_COLORS, _PC_PRESET_HELP, _pc_race_threshold,
    _pc_rate_at, _pc_ratio_paths, _pc_remove_phase, _PC_RESET_KEYS, _pc_rsi_atc_samples,
    _pc_rsi_projection_samples, _PC_RSI_W_KEY, _PC_RSI_WEIGHTS, _PC_RUN_OPTIONS, _PC_SCALE_SENS,
    _pc_sec_keep, _PC_SEC_ON_OPTIONS, _pc_slow_args, _pc_table_years, _PC_TB_COLORS,
    _pc_tb_layout, _PC_TB_SHIFTS, _PC_TB_VIEWS, _pc_time_bought, _PC_TIMING_RELEASE,
    _pc_tk_interp, _pc_tri, _PC_USE_OPTIONS, _PC_USES, _pc_uses_label, _pc_when, _pc_when_date,
    _PC_WHEN_NOW, _pc_when_options, _PC_WHY_OTHER, _PC_WIN_MAX, _PC_WT_MODES,
)
from tracker.models.takeoff_china import _cn_tk_calibration, _cn_tk_leak, _cn_tk_rows
from tracker.models.takeoff_runs import _tk_hist_compute, _tk_run_seeded
from tracker.models.pacing_plan import _pc_cn_takeoff_paths, _pc_plan_when, _pc_takeoff_us
from tracker.tabs.shared import _ship_lag_inputs
from tracker.tabs.eci_gap import _ecg_frontier_date_at_score


def _pc_cut_plan_note(eq, moved, banned):
    """Under the plan: the pacing plan its compute changes and bans (on
    runaway RSI, on AI in AI R&D) are nearest, `eq` = (pace %, months) from `_pc_cut_equivalent`."""
    pct, months = eq
    what = ("the compute changes and the ban or cap" if moved and banned
            else "the compute changes" if moved else "the ban or cap")
    _fn_caption(
        f"About the same as pacing at {pct}% for {months} months, then no pacing.",
        ("About the same", f"The pacing plan whose US path best tracks the "
         f"median ECI under {what}, on those alone whatever the pace says. A "
         "plan cannot run faster than no pacing, so it misses the rebound "
         "when a cut ends."))


def _pc_compute_total_note(kept):
    """Caption: what `kept` does to total US R&D compute."""
    total = _pc_compute_total(kept)
    if all(k == 1 for k in kept):
        return
    st.caption(
        "Compute moves between uses; the total is unchanged." if abs(total - 1) < 0.005
        else f"Uses {total:.0%} of the R&D compute the US would have; the "
             f"other {1 - total:.0%} leaves AI research." if total < 1
        else f"Needs {total:.0%} of the R&D compute the US would have, "
             f"{total - 1:.0%} more than it has.")


def _pc_render_plan_builder(today):
    """The plan builder at the top of the tab, one open expander: only its
    buttons change the plan, one per kind of phase (`_PC_PHASE_KINDS`,
    `_pc_add_phase`) and presets (`_pc_apply_preset`), and whatever they do
    lands as phases in the list, up to `_PC_WIN_MAX`, each a row naming its
    kind with only that kind's setting(s), its dates and an X
    (`_pc_remove_phase`). Phases write the
    `pc_win*` settings `_pc_plan_phases` reads. Returns (the pacing month,
    the earliest phase's start or today with none; the slot for the
    nearest-plan note; the slot for the plan's chart)."""
    months = list(range(_PC_PAUSE_MO_MAX + 1))

    def month(m):
        return ("No end" if m == _PC_PAUSE_MO_MAX
                else f"{_pc_add_months(today, m):%b %Y}")
    if st.session_state.get("pc_win_n") not in range(_PC_WIN_MAX + 1):
        st.session_state.pop("pc_win_n", None)
    # Not a widget, so it is written here to outlive a rerun.
    win_n = st.session_state.setdefault("pc_win_n", _PC_DEFAULTS["pc_win_n"])
    with st.expander("Pacing plan", expanded=True, key="pc_ex_plan",
                     icon=":material/timeline:"):
        st.caption("Each button adds to the list of phases below, where "
                   "each can be adjusted or removed. A phase does one thing "
                   "between two dates; with no phases the US is not paced.")
        with st.container(horizontal=True):
            for kind, name in _PC_PHASE_KINDS.items():
                st.button(name, key=f"pc_add_{kind}", icon=":material/add:",
                          disabled=win_n >= _PC_WIN_MAX, help=_PC_PHASE_HELP[kind],
                          on_click=_pc_add_phase, args=(kind,))
        st.caption("Or start from a ready-made plan:")
        with st.container(horizontal=True):
            for j, (name, phases) in enumerate(_pc_plan_presets(today).items()):
                st.button(name, key=f"pc_preset_{j}", type="tertiary" if not phases else "secondary",
                          help=_PC_PRESET_HELP.get(name),
                          disabled=win_n + len(phases) > _PC_WIN_MAX,
                          on_click=_pc_apply_preset, args=(phases,))
        if win_n + 1 > _PC_WIN_MAX:
            st.caption(f"The plan is full at {_PC_WIN_MAX} phases: remove one "
                       "with its X, or *Clear plan*, to add more.")
        elif win_n + 5 > _PC_WIN_MAX:
            st.caption(f"A greyed-out button adds more phases than the "
                       f"{_PC_WIN_MAX - win_n} the plan has room for.")
        pause_mo = _pc_first_phase_mo()
        if not win_n:
            return pause_mo, st.container(), st.container()
        st.markdown("**Phases**", help=(
            "Where pacing phases overlap, the slowest pace applies; compute "
            "changes that overlap multiply. Phases banning runaway RSI make "
            "one ban from the first one's start to the last one's end, at the "
            "longest review; phases banning AI in AI R&D likewise, at the "
            "strictest level. The earliest phase's start is the pacing date, which sets "
            "the snapshot, the *Compute Thresholds* race's bar and the date "
            "the model-access lever bites."))
        st.caption(f"Pacing starts {month(pause_mo)}, the earliest phase's start.")
        values = {
            "pace": (("pace", "US pace", _PC_PACE_OPTIONS, _pc_pace_label),),
            "cut": (("cut", "Compute for research", _PC_CUT_OPTIONS, lambda k: f"÷{k}"),),
            "realloc": tuple((u, f"Compute for {name}", _PC_USE_OPTIONS, lambda p: f"{p}%")
                             for u, name in _PC_USES.items()),
            "ban": (("ban", "Review per gain", _PC_BAN_OPTIONS,
                     lambda m: f"{m} month" + ("s" if m > 1 else "")),),
            "noai": (("ai", "Banned", _PC_AI_OPTIONS,
                      lambda e: f"AI above ECI {e}" if e else "All AI"),),
            "hold": (),
            "cap": (("capeci", "Highest ECI", _PC_CAP_OPTIONS,
                     lambda e: f"ECI {e}" if e else "Today's frontier"),
                    ("lift", "How it lifts", _PC_LIFT_OPTIONS,
                     lambda m: "All at once" if not m
                     else "Rises at today's pace" if m == 1
                     else f"Rises at {m}× today's pace"))}
        dates = (("start", "Starts", months[:-1], month), ("end", "Ends", months, month))
        for i in range(1, win_n + 1):
            kind = _pc_phase_kind(i)
            cols = st.columns([1.4, 1, 1, 1, 1, 1, 0.4], vertical_alignment="bottom")
            cols[0].markdown(f"**{i}. {_PC_PHASE_KINDS[kind]}**")
            vals = values[kind]
            for col, (f, label, options, fmt) in zip(
                    cols[1:1 + len(vals)] + cols[4:6], vals + dates):
                key = f"pc_win{i}_{f}"
                if st.session_state.get(key) not in options:
                    st.session_state[key] = _PC_DEFAULTS[key]
                col.selectbox(label, options, key=key, format_func=fmt)
            cols[-1].button(":material/close:", key=f"pc_win{i}_x",
                            type="tertiary", help=f"Remove phase {i}",
                            on_click=_pc_remove_phase, args=(i,))
            a, b, _, uses, _ = _pc_phase_effect(i)
            if b <= a:
                st.caption(f"Phase {i} ends before it starts, so it is ignored.")
            elif kind == "realloc":
                _pc_compute_total_note(uses)
        return pause_mo, st.container(), st.container()


def _pc_render_plan_chart(box, today, pause_d, pace, horizon):
    """The plan's chart, into the builder's `box`, once the plan does anything."""
    if not _pc_plan_phases(today):
        return
    with box:
        st.plotly_chart(_pc_plan_fig(today, pause_d, pace, horizon), width="stretch")
        _fn_caption(
            "The plan: the pace the US runs at, and each use's R&D compute "
            "against no plan.",
            ("R&D compute", "A training freeze is drawn for the median scenario's "
             "compute growth; each scenario runs on its own. Compute changes "
             "rerun the Takeoff model, so the US "
             "slows by less than a cut (researchers and algorithms carry on) "
             "and speeds up when compute moves into research. The pace then "
             "applies on top of that path."))


def _pc_render_rsi_blend(components, origin, survival=None, horizon=None,
                         raw_components=None):
    """The weighted blend of the milestone ETAs, plus its own weights editor.

    `survival` (from `_pc_condition_on_today`) multiplies each entered weight
    for the mix only — with the components already truncated, that pair is
    the mixture conditioned on "nothing has crossed yet". The adjustment is
    shown two ways: the Weight column reads prior → effective share, and
    `raw_components` (the pre-conditioning draws) supply a dotted
    before-the-reality-check curve on the CDF, whose value at today is the
    mass the update removed. `horizon` (the tab's *Project through* year end)
    caps the CDF's axis. The conditioning controls render in the weights
    expander but are consumed a rerun earlier (in `_pc_render_milestones`,
    via session state), like the weights themselves.
    """
    # Read before the editor renders: Streamlit has already applied any change
    # to session state by the time this run reaches the widgets below.
    weights = {slug: float(st.session_state.get(_PC_RSI_W_KEY + slug,
                                                _PC_RSI_WEIGHTS.get(slug, 0.0)))
               for slug, _, _, _ in components}
    mix, blend_days, raw_days = _pc_rsi_projection_samples(
        components, weights, origin, survival, raw_components, _tk_seed())
    if blend_days is None:
        return
    penalty = st.session_state.get("rsi_atc_penalty", 0)
    model_days = blend_days if penalty else None
    blend_days = _pc_rsi_atc_samples(blend_days, penalty)
    early, med, late = (origin + timedelta(days=float(d))
                        for d in np.percentile(blend_days, [10, 50, 90]))

    st.subheader("Automated coder projection")
    _b1, _b2 = st.columns(2)
    with _b1:
        st.metric("Blended median", med.strftime('%b %Y'))
    with _b2:
        st.metric("80% CI", f"{early:%b %Y} \u2013 {late:%b %Y}")

    def _build():
        fig = _pc_rsi_dist_fig(blend_days, origin, early, med, late,
                               horizon=horizon, raw_days=raw_days,
                               model_days=model_days)
        return None if fig is None else _tf(fig)
    _dist = _fig_memo(_build)
    if _dist is not None:
        st.plotly_chart(_dist, width="stretch")
    if penalty:
        st.caption(
            f"All-things-considered adjustment: a model probability of 10% "
            f"becomes {10 * (1 - penalty / 100):g}%. The dashed curve is "
            "the model before this adjustment; the cards above use the "
            "adjusted blend. Individual milestone dates below are unchanged.")

    with st.expander("Milestone weights and dates", key="pc_ex_weights"):
        _total = sum(weights.values()) or 1.0
        _mix_total = sum(mix.values()) or 1.0
        st.table([{
            "Milestone": lab,
            "Weight": (f"{weights[slug] / _total * 100:.3g}%" if survival is None
                       else f"{weights[slug] / _total * 100:.3g}% \u2192 "
                            f"{mix[slug] / _mix_total * 100:.0f}%"),
            "Median": _pc_eta_dates(a, d)[1].strftime('%b %Y'),
            "80% CI": "{:%b %Y} \u2013 {:%b %Y}".format(*_pc_eta_dates(a, d)[::2]),
        } for slug, lab, a, d in components])
        if survival is not None:
            _fn_caption(
                "Weight reads prior \u2192 effective credence: a Bayesian update on not "
                "seeing RSI by today. The dotted curve above is the blend before it.",
                ("a Bayesian update", "Each weight is multiplied by the share of its "
                                      "milestone's dates still possible, so a milestone "
                                      "claiming RSI should already be here loses weight "
                                      "in proportion."),
                ("The dotted curve", "Its height at today is the mass the update "
                                     "removed."))

        with st.expander("Set your own weights"):
            # Assign the defaults rather than popping the keys: a popped key is
            # re-hydrated straight back out of the URL on the next run, so the
            # reset would never take on a shared link.
            st.button("Reset weights", key="reset_pc_rsiw",
                      on_click=lambda: st.session_state.update(
                          {_PC_RSI_W_KEY + s: _PC_RSI_WEIGHTS.get(s, 0.0)
                           for s, _, _, _ in components}))
            cols = st.columns(min(len(components), 4))
            for i, (slug, lab, _, _) in enumerate(components):
                _ss_number_input(
                    cols[i % len(cols)], lab, _PC_RSI_W_KEY + slug,
                    _PC_RSI_WEIGHTS.get(slug, 0.0),
                    min_value=0.0, max_value=100.0, step=5.0)
            st.caption(f"Entered weights total {sum(weights.values()):.0f}; they are "
                       "normalised, so any scale works. All zero falls back to the "
                       "defaults above.")
            _notyet = st.checkbox(
                "Condition milestones on “not crossed yet”",
                key="rsi_notyet",
                help="Bayesian reality check: samples dating a milestone before "
                     "today are dropped and the rest renormalized, and the blend "
                     "down-weights each milestone by the mass it put in the past. "
                     "Assumes a crossing would be known by now.")
            _q = float(st.session_state.get("rsi_unseen_pct",
                                            _RSI_DEFAULTS["rsi_unseen_pct"]))
            _why = ""
            if _notyet and raw_days is not None and 0 < _q < 100:
                # Pre-penalty, so the arithmetic closes; the readout is the curve's.
                _before = np.mean(raw_days <= 0) * 100
                _after = np.mean((model_days if penalty else blend_days) <= 0) * 100
                _why = (f"\n\nWhy the chance at today is lower than this: seeing no "
                        f"sign is {100 / _q:.3g}\u00d7 likelier if it hasn't happened. "
                        f"Before the check the blend puts {_before:.0f}% before "
                        f"today; the check keeps {_q:.0f}% of that, "
                        f"{_q * _before / 100:.0f} points, against the "
                        f"{100 - _before:.0f}% after today, nearly all of which "
                        f"survives, so {_after:.0f}% of what is left is before "
                        "today: Bayes' rule.")
            st.number_input(
                "Chance a crossing would still be unseen (%)", min_value=0.0,
                max_value=100.0, step=1.0, key="rsi_unseen_pct", disabled=not _notyet,
                help="If a milestone had already been crossed inside a lab, the "
                     "chance we would still see no sign of it: a likelihood, not "
                     "the chance at today. The reality check keeps that share of "
                     "every date before today, a passed milestone's included, so "
                     "each milestone that passes raises the chance at today. 0 is "
                     "the hard cut: nothing crossed by today. 100 is no update."
                     + _why)
            if _notyet:
                st.caption(f"Today (est.): {np.mean(blend_days <= 0) * 100:.0f}% "
                           "already crossed, the curve's value at today.")
            st.number_input(
                "Also discount the next … days", min_value=0.0, max_value=365.0,
                step=5.0, key="rsi_notyet_ramp", disabled=not _notyet,
                help="A crossing this close would already be visible in its "
                     "run-up, so “no signs today” argues against it: a sample t "
                     "days out is kept with probability t/N inside the window. "
                     "On the release clock the window extends by 30 days — a "
                     "model shipping that soon finished training ~a month "
                     "earlier. 0 keeps only the hard cut at today.")
            st.slider(
                "All-things-considered penalty (%)", 0, 90, step=5,
                key="rsi_atc_penalty",
                help="0 is off. 50 turns the model's 10% chance by a date into "
                     "5% by that date. Larger values shift more probability "
                     "toward later dates. This is a subjective adjustment to "
                     "the blended forecast, applied after the reality check.")
            st.caption(
                "The penalty reduces early probabilities most in relative terms. "
                "It preserves eventual arrival in the model; it does not add "
                "a chance that RSI never happens.")


def _pc_rsi_dist_fig(days, origin, early, med, late, horizon=None,
                     raw_days=None, model_days=None):
    """Cumulative probability that the blend has landed by each date.

    A CDF rather than a histogram: the blend is a mixture of milestones,
    so a density is lumpy where its components sit and the bin width becomes a
    presentation choice. The cumulative curve has neither problem, and reading
    "X% by date D" off it is the question this section answers. Sampled daily
    so the hover tracks continuously. `horizon` (the tab's *Project through*
    year end) sets where the axis stops; without one it falls back to the
    98th percentile, past which the curve is a flat tail that only costs
    width. A median past the horizon simply isn't annotated — the curve
    ending below 50% already says so. `raw_days` (the unconditioned blend)
    draws as a dotted ghost behind the main curve; the grid starts at the
    earlier of the two 0.5th percentiles so the ghost's nonzero value at
    today — the mass the reality check removed — is visible.
    """
    srt = np.sort(days)
    d0 = float(np.percentile(srt, 0.5))
    d1 = (float((horizon - origin).days) if horizon is not None
          else float(np.percentile(srt, 98)))
    raw_srt = np.sort(raw_days) if raw_days is not None else None
    if raw_srt is not None:
        d0 = min(d0, float(np.percentile(raw_srt, 0.5)))
    if model_days is not None:
        d0 = min(d0, float(np.percentile(model_days, 0.5)))
    if d1 - d0 < 2:
        return None
    grid = np.arange(np.floor(d0), np.ceil(d1) + 1, 1.0)
    cdf = np.searchsorted(srt, grid, side='right') / len(srt) * 100
    dates = [origin + timedelta(days=float(g)) for g in grid]

    fig = go.Figure()
    if raw_srt is not None:
        raw_cdf = np.searchsorted(raw_srt, grid, side='right') \
            / len(raw_srt) * 100
        fig.add_trace(go.Scatter(
            x=dates, y=raw_cdf.tolist(), mode='lines',
            line=dict(color='#9aa5b1', width=1.5, dash='dot'),
            hovertext=[f"By {d:%b %d, %Y}<br>{v:.0f}% before reality check"
                       for d, v in zip(dates, raw_cdf)],
            hoverinfo='text', showlegend=False))
    if model_days is not None:
        model_cdf = np.searchsorted(np.sort(model_days), grid, side='right') \
            / len(model_days) * 100
        fig.add_trace(go.Scatter(
            x=dates, y=model_cdf.tolist(), mode='lines',
            line=dict(color='#b77720', width=1.5, dash='dash'),
            hovertext=[f"By {d:%b %d, %Y}<br>{v:.1f}% before subjective penalty"
                       for d, v in zip(dates, model_cdf)],
            hoverinfo='text', showlegend=False))
    fig.add_trace(go.Scatter(
        x=dates, y=cdf.tolist(), mode='lines',
        line=dict(color='#4F8DFD', width=2.5),
        fill='tozeroy', fillcolor='rgba(79,141,253,0.12)',
        hovertext=[f"By {d:%b %d, %Y}<br>{v:.0f}% chance"
                   for d, v in zip(dates, cdf)],
        hoverinfo='text', showlegend=False))
    fig.add_vrect(x0=early, x1=late, fillcolor='rgba(52,152,219,0.10)',
                  line_width=0, layer='below')
    # The median as a point on the curve where it crosses 50%, with a faint
    # guide from the axis, rather than a full-height line.
    if horizon is None or med <= horizon:
        fig.add_trace(go.Scatter(
            x=[dates[0], med], y=[50, 50], mode='lines', hoverinfo='skip',
            line=dict(color='#2c3e50', width=1, dash='dot'), showlegend=False))
        fig.add_trace(go.Scatter(
            x=[med], y=[50], mode='markers+text', showlegend=False,
            text=[f"median (50%): {med:%b %Y}"], textposition='middle right',
            textfont=dict(size=11, color='#2c3e50'),
            marker=dict(symbol='circle', size=10, color='#2c3e50',
                        line=dict(color='white', width=1)),
            hovertemplate=f"Median: {med:%b %d, %Y}<extra></extra>"))
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    if dates[0] <= today <= dates[-1]:
        v = float(np.interp((today - origin).days, grid, cdf))
        fig.add_trace(go.Scatter(
            x=[today], y=[v], mode='markers+text', showlegend=False,
            text=[f"today (est.) {v:.0f}%"], textposition='top right',
            textfont=dict(size=12),
            marker=dict(symbol='diamond', size=13, color='#7f8c8d',
                        line=dict(color='white', width=1)),
            hovertemplate=f"Today (est.): {v:.1f}% already crossed<extra></extra>"))
    fig.update_layout(
        height=300, margin=dict(l=50, r=30, t=30, b=35),
        font=dict(color='#1a1a2e'),
        xaxis=dict(range=[dates[0], dates[-1]],
                   gridcolor='rgba(0,0,0,0.1)', zeroline=False,
                   showspikes=True, spikemode='across', spikethickness=1,
                   spikedash='dot', spikecolor='#9aa5b1',
                   tickfont=dict(color='#1a1a2e')),
        yaxis=dict(title="Chance crossed by then", range=[0, 100],
                   ticksuffix='%', gridcolor='rgba(0,0,0,0.1)', zeroline=False,
                   tickfont=dict(color='#1a1a2e'),
                   title_font=dict(color='#1a1a2e')),
        hovermode='x unified', plot_bgcolor='white', paper_bgcolor='white')
    return fig


def _pc_render_compute_mix(ci):
    """China's installed compute by source under these levers, 2025-2030,
    with the no-lever total for comparison (`_cn_src_with_policy`)."""
    m = ci.get('mix')
    if not m:
        return
    today = ci['today']
    base = _cn_src_with_policy(today, **_cn_src_growth_kw(m))
    pol = _cn_src_with_policy(today, **m)
    # From last year to *Project through*, or the mix's last year if sooner.
    years = [p for p in pol["stock"]
             if today.year - 1 <= int(p) <= ci['horizon'].year]
    if not years:
        return
    fig = go.Figure()
    for key, label, color in _CN_SOURCES:
        vals = [pol["stock"][p][key][0] / 1e6 for p in years]
        tots = [sum(r[0] for r in pol["stock"][p].values()) for p in years]
        fig.add_trace(go.Bar(
            x=years, y=vals, name=label,
            marker=dict(color=color, line=dict(color='white', width=1)),
            customdata=[f"{v:,.2f}M H100e ({v * 1e6 / t:.0%} of China's)"
                        if t else "0" for v, t in zip(vals, tots)],
            hovertemplate="End-%{x}: %{customdata}<extra>" + label
                          + "</extra>"))
    b_tot = [sum(r[0] for r in base["stock"][p].values()) / 1e6
             for p in years]
    fig.add_trace(go.Scatter(
        x=years, y=b_tot, name="Total with no levers", mode='markers+lines',
        line=dict(color='#555555', width=2, dash='dash'),
        marker=dict(size=8, symbol='line-ew-open', color='#555555'),
        hovertemplate="End-%{x}: %{y:,.1f}M H100e with no levers"
                      "<extra></extra>"))
    fig.update_layout(
        barmode='stack', height=360, plot_bgcolor='white',
        paper_bgcolor='white', font=dict(color='#222222'),
        margin=dict(l=60, r=20, t=10, b=40),
        legend=dict(orientation='h', y=-0.15, font=dict(size=11)),
        yaxis=dict(title_text="Installed, M H100e",
                   gridcolor='rgba(0,0,0,0.12)'),
        xaxis=dict(type='category'))
    st.markdown("##### China's compute by source")
    st.plotly_chart(fig, width="stretch")
    end = years[-1]
    p_tot = sum(r[0] for r in pol["stock"][end].values())
    b_end = b_tot[-1] * 1e6
    _chg = p_tot / b_end - 1
    _fn_caption(
        f"By end-{end} China has ~{p_tot / 1e6:.1f}M H100e under these "
        f"settings against ~{b_end / 1e6:.1f}M with no levers"
        + (f" ({_chg:+.0%})." if round(_chg * 100) else ".")
        + (f" The mix ends at end-{end}; *Project through* runs to "
           f"{ci['horizon'].year}." if ci['horizon'].year > int(end) else ""),
        ("these settings",
         "Chips China can use, from the China tab's compute mix "
         "(Epoch to 2025, IFP for 2026\u201327, our projection after). "
         "Past 2027 legal sales grow "
         f"{100 * m.get('legal_growth', _CN_SRC_LEGAL_COUNT_GROWTH):.0f}% "
         "and smuggling "
         f"{100 * m.get('smug_growth', _CN_SRC_SMUGGLED_COUNT_GROWTH):.0f}% "
         "more chips a year, each chip "
         f"\u00d7{_CN_SRC_CHIP_PERF_GROWTH:g}/yr more powerful, with or "
         "without levers. "
         "Legal sales stop, smuggling falls and remote access stops (its "
         "stock lost) from their cut-off dates; HBM controls remove "
         f"{_PC_HBM_CUT:.0%} of domestic output, and the DUVi bans and any "
         "further slowdown under Advanced slow its growth. Installed chips, not the largest single run the catch-up "
         "above reads; China's AI speed-up scales with this total, to the "
         "Takeoff model's parallelization exponent."))
    st.caption(f"Sources, ranges and the check against published estimates: "
               f"[China tab](?tab=china&to={_heading_anchor(_CC_SOURCES_HEAD)}).")


def _pc_render_compute_ratios(ci):
    """How far ahead the US is in compute (`_pc_ratio_paths`), the gap
    between its clusters and its trained run being the overhang; and total
    installed compute, the US from the world identity and China from its
    compute mix (`_pc_us_installed`, `_pc_cn_installed`). Solid lines
    are these settings, dashed the same with no compute levers. A table
    gives the readings at the pacing date and at the crossing.
    """
    rp = _pc_ratio_paths(ci)
    if rp is None:
        return
    today, pause_d = ci['today'], ci['pause_d']
    t_p, t_x, cross, end_d = rp['t_p'], rp['t_x'], rp['cross'], rp['end_d']
    _path, _us, _us_cap, series = rp['path'], rp['us'], rp['us_cap'], rp['series']
    g_us, pace = rp['g_us'], rp['pace']
    windowed = bool(ci.get('windowed'))
    paused = pace <= 0 and not windowed
    paced = pace < 1 or windowed
    # Like the tab's other charts, the axis runs to *Project through*.
    end = ci.get('horizon') or (today + timedelta(days=t_x * 365.25))
    t_end = max((end - today).days / 365.25, t_x)
    ts = np.linspace(0.0, t_end, 80)
    dates = [today + timedelta(days=float(t) * 365.25) for t in ts]
    t_cross_d = end_d
    levers = bool(ci.get('levers'))

    def _marks(fig):
        for x, txt in (*([(pause_d, "US pauses" if paused
                           else "US pacing starts")] if paced else []),
                       *([(t_cross_d, "China crosses")] if cross else [])):
            fig.add_vline(x=x, line=dict(color='#999999', width=1, dash='dot'))
            fig.add_annotation(x=x, yref='paper', y=1.0, text=txt,
                               showarrow=False, yanchor='bottom',
                               font=dict(size=11, color='#555555'))

    def _layout(fig, height=360):
        fig.update_layout(
            height=height, plot_bgcolor='white', paper_bgcolor='white',
            margin=dict(l=70, r=20, t=28, b=10), font=dict(color='#222222'),
            hovermode='x unified',
            legend=dict(orientation='h', x=0, y=-0.12, yanchor='top',
                        font=dict(size=12, color='#222')),
            xaxis=dict(gridcolor='rgba(0,0,0,0.10)', tickfont=dict(color='#222'),
                       range=[today, today + timedelta(days=t_end * 365.25)]))

    def _line(fig, name, color, ys, dash='solid', ratio=None, unit="",
              log_op=False):
        cd = ([f"US {r:.1f}\u00d7 ahead" if r is not None else ""
               for r in ratio] if ratio is not None else None)
        # Raw operation counts read "472000Y" through Plotly's SI format, so
        # a run's hover gives its log, as the axis does.
        txt = ([f"{np.log10(y):.1f} log OP" if y else "" for y in ys]
               if log_op else None)
        fig.add_trace(go.Scatter(
            x=dates, y=ys, mode='lines', name=name, customdata=cd, text=txt,
            line=dict(color=color, width=3 if dash == 'solid' else 2,
                      dash=dash),
            hovertemplate=('%{x|%b %Y}: '
                           + ('%{text}' if log_op else '%{y:.3s}' + unit)
                           + (' (%{customdata})' if cd is not None else '')
                           + '<extra>' + name + '</extra>')))

    # Chart 1: the largest run each side's clusters could train, in log OP,
    # and the largest the US actually trains; the gap is its overhang.
    fig1 = go.Figure()
    if g_us > 0 and paced:
        _line(fig1, "US clusters: largest run they could train", '#9EC5E8',
              [10 ** _us_cap(t) for t in ts], dash='dash',
              ratio=None, log_op=True)
    us_y = [10 ** _us(t) for t in ts]
    _line(fig1, ("US largest run trained (frozen at the pause)" if paused else
                 "US largest run trained (paced on a schedule)" if windowed else
                 f"US largest run trained (paced: {pace:.0%} of cluster growth)"
                 if pace < 1 else "US largest run trained"), '#1F77B4', us_y,
          log_op=True)
    short = {series[0][0]: "China, largest run it can use",
             series[1][0]: "China, domestic clusters only"}
    for name, color, cur, base in series[::-1]:
        lv = [_path(*cur, t) for t in ts]
        _line(fig1, short[name], color,
              [10 ** v if v is not None else None for v in lv],
              ratio=[10 ** (_us(t) - v) if v is not None else None
                     for t, v in zip(ts, lv)], log_op=True)
    if levers:
        name, color, _cur, base = series[0]
        lv = [_path(*base, t) for t in ts]
        _line(fig1, short[name] + ", no compute levers", color,
              [10 ** v if v is not None else None for v in lv], dash='dash',
              ratio=[10 ** (_us(t) - v) if v is not None else None
                     for t, v in zip(ts, lv)], log_op=True)
    _marks(fig1)
    _layout(fig1)
    _cc_logop_yaxis(fig1, "Largest run (log\u2081\u2080 OP)")

    # Chart 2: total installed compute, millions of H100e: the US's share of
    # the world outside China, China's compute mix under the levers and,
    # dashed, with none, each against the US of the same world.
    mix = ci.get('mix')
    mix_base = _cn_src_growth_kw(mix)

    def _cn_inst(t, m):
        return _pc_cn_installed(today, m, t) / 1e6

    us_tot = _pc_us_installed(today, ts, mix) / 1e6
    cn_tot = _cn_inst(ts, mix)
    fig2 = go.Figure()
    _unit = "M H100e"
    _line(fig2, "US (keeps installing whatever it trains)", '#1F77B4',
          list(us_tot), unit=" " + _unit)
    _line(fig2, "China, incl. remote access abroad", '#D62728', list(cn_tot),
          unit=" " + _unit, ratio=list(us_tot / cn_tot))
    cn_base = _cn_inst(ts, mix_base)
    if levers and not np.allclose(cn_base, cn_tot):
        us_base = _pc_us_installed(today, ts, mix_base) / 1e6
        _line(fig2, "China, no compute levers", '#D62728', list(cn_base),
              dash='dash', unit=" " + _unit, ratio=list(us_base / cn_base))
    _marks(fig2)
    _layout(fig2, height=320)
    _ticks = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
    fig2.update_yaxes(type='log',
                      title_text="Installed compute (millions of H100e)",
                      tickvals=_ticks, ticktext=[f"{v:,}" for v in _ticks],
                      gridcolor='rgba(0,0,0,0.10)', tickfont=dict(color='#222'),
                      title_font=dict(color='#222'))

    # The table: one row per comparison, each cell both values then the
    # ratio, columns dated.
    def _ratio(r, lead="US"):
        other = "China" if lead == "US" else "US"
        if r < 1:
            r, lead = 1 / r, other
        return f"{lead} {r:.1f}\u00d7" if r < 10 else f"{lead} {r:,.0f}\u00d7"

    def _runs(a, b, lead="US"):
        if a is None or b is None:
            return "\u2014"
        return f"{a:.1f} vs {b:.1f} log OP \u2192 {_ratio(10 ** (a - b), lead)}"

    def _inst(t, m):
        us_v = float(_pc_us_installed(today, t, m)) / 1e6
        cn_v = float(_cn_inst(t, m))
        return (f"{us_v:,.0f}M vs {cn_v:,.0f}M H100e \u2192 "
                f"{_ratio(us_v / cn_v)}")

    c_p = (f"{'Pause' if paused else 'Pacing starts'}, {pause_d:%b %Y}"
           if paced else f"{pause_d:%b %Y}")
    _xl = end_d
    c_x = (f"China catches up, {_xl:%b %Y}" if cross
           else f"End-{_xl:%Y}, China not caught up")
    c_b = f"{_xl:%b %Y}, no compute levers"
    rows = []
    for (name, _c, cur, base), label in zip(series, (
            "Largest run: US trained vs. all China can use",
            "Largest run: US trained vs. China's domestic clusters")):
        row = {"Compares": label,
               c_p: _runs(_us(t_p), _path(*cur, t_p)),
               c_x: _runs(_us(t_x), _path(*cur, t_x))}
        if ci.get('levers'):
            row[c_b] = _runs(_us(t_x), _path(*base, t_x))
        rows.append(row)
    if g_us > 0 and paced:
        def _over(t):
            return (f"{_us_cap(t):.1f} vs {_us(t):.1f} log OP \u2192 "
                    f"{10 ** (_us_cap(t) - _us(t)):.1f}\u00d7 unused")
        rows.append({"Compares": "US overhang: what its clusters could train "
                                 "vs. what it trains",
                     c_p: _over(t_p), c_x: _over(t_x),
                     **({c_b: _over(t_x)} if ci.get('levers') else {})})
    trow = {"Compares": "Installed compute: US vs. China, incl. remote access abroad",
            c_p: _inst(t_p, mix),
            c_x: _inst(t_x, mix)}
    if ci.get('levers'):
        trow[c_b] = _inst(t_x, mix_base)
    rows.append(trow)

    st.markdown("##### Compute: largest run, trained and trainable")
    st.plotly_chart(_tf(fig1), width="stretch")
    st.markdown("##### Compute: total installed")
    st.plotly_chart(_tf(fig2), width="stretch")
    st.markdown("**How far ahead the US is**")
    st.table(pandas.DataFrame(rows).style.hide(axis="index"))


def _pc_render_time_bought(today, horizon, origin, draw=None):
    """*Time bought*, under Pacing's milestone table once the plan does
    anything: per milestone, the US's median date with no plan and under the
    plan, each scenario's delay, and the chance the milestone comes after a
    chosen date; then one of three charts (`_PC_TB_VIEWS`): the share of
    scenarios not there yet over time, or, against the plan's start moved
    through `_PC_TB_SHIFTS`, that chance or the median time bought. Only
    the two by-start views run extra Takeoff runs, one per start.
    `origin` is the date Takeoff's day sits at on the chart's clock, and
    `draw` the scenario each of the panel's samples follows, so the table's
    plan dates are the milestone table's."""
    if not _pc_plan_phases(today):
        return
    plan = _pc_plan_when(today, 0, horizon)
    if plan is None:
        return
    free = _pc_takeoff_us(today)
    names = [n for n in _PC_TB_COLORS if n in plan]
    pick = (lambda w: w if draw is None else w[draw])
    base = {n: pick(np.nan_to_num(np.asarray(free['when'][n], float), nan=np.inf))
            for n in names}
    end_yrs = (horizon - origin).days / 365.25

    def to_date(u):
        return origin + timedelta(days=float(u) * 365.25)

    def cap(w):
        """Dates past the chart's end read as never, as the milestone table's."""
        return np.where(w <= end_yrs, w, np.inf)
    opts = [datetime(y, m, 1) for y in range(today.year, horizon.year + 1)
            for m in (3, 6, 9, 12) if today < datetime(y, m, 1) <= horizon]
    if not opts:
        return
    st.markdown("##### Time bought")
    labels = [f"{d:%b %Y}" for d in opts]
    if st.session_state.get("pc_tb_date") not in labels:
        st.session_state.pop("pc_tb_date", None)   # a bookmarked month now past
    if st.session_state.get("pc_tb_view") not in _PC_TB_VIEWS:
        st.session_state.pop("pc_tb_view", None)
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    dflt = _PC_DEFAULTS["pc_tb_date"]
    label = c1.selectbox(
        "Chance the milestone comes after", labels,
        index=labels.index(dflt) if dflt in labels else len(labels) - 1,
        key="pc_tb_date",
        help="The date the chance columns and the by-start chart are read "
             "against: the share of Takeoff scenarios in which the US reaches "
             "the milestone later than the end of this month, or not by the "
             "chart's end.") or labels[-1]
    view = c2.segmented_control(
        "Chart", _PC_TB_VIEWS, default=_PC_DEFAULTS["pc_tb_view"], key="pc_tb_view",
        help="*Over time* reads the plan as set. The two *By start date* "
             "views move the whole plan earlier and later, every phase by "
             "the same months, and rerun the Takeoff model once per start "
             "date.") or _PC_DEFAULTS["pc_tb_view"]
    after_d = _pc_add_months(opts[labels.index(label)], 1)
    after = (after_d - origin).days / 365.25

    def when(u):
        return f"{to_date(u):%b %Y}" if np.isfinite(u) else f"after {horizon.year}"

    def bought(u):
        return (_pc_span(max(u, 0.0) * 12) if np.isfinite(u)
                else f"past {horizon.year}")
    rows = []
    for n in names:
        r = _pc_time_bought(cap(base[n]), cap(pick(plan[n])), after)
        lo, med, hi = r["bought"]
        rows.append({
            "Milestone": n[0].upper() + n[1:],
            "No plan (median)": when(r["base"]),
            "With the plan (median)": when(r["plan"]),
            "Time bought (median, 80%)": f"{bought(med)} ({bought(lo)} \u2013 {bought(hi)})",
            f"After {label}, no plan": f"{r['p_base']:.0%}",
            f"After {label}, with the plan": f"{r['p_plan']:.0%}",
        })
    st.table(rows)
    _fn_caption(
        "US dates only. Time bought is read scenario by scenario, "
        "every scenario with and without the plan.",
        ("Time bought", "Each Takeoff scenario's own delay: its date under "
         "the plan less its date without, over the scenarios that reach the "
         "milestone without the plan. The median delay is not the "
         "difference of the two median dates, since the scenarios in the "
         "middle differ. *Past* the chart's end means the plan's run does "
         "not get there inside *Project through*."),
        ("every scenario", "The plan is assumed to be perfectly enforced and "
         "to bind only the US; China's dates under it are in the milestone "
         "table above."))
    fig = go.Figure()
    if view == _PC_TB_VIEWS[0]:
        grid = np.linspace(0.0, end_yrs, int(end_yrs * 12) + 1)
        xs = [to_date(u) for u in grid]
        for n in names:
            for w, dash, tag in ((cap(pick(plan[n])), "solid", "with the plan"),
                                 (cap(base[n]), "dot", "no plan")):
                fig.add_trace(go.Scatter(
                    x=xs, y=[100.0 * float(np.mean(~(w <= u))) for u in grid],
                    mode="lines", line=dict(color=_PC_TB_COLORS[n], width=2, dash=dash),
                    name=f"{n[0].upper() + n[1:]}, {tag}",
                    hovertemplate="%{y:.0f}% not yet, %{x|%b %Y}<extra>"
                                  f"{n[0].upper() + n[1:]}, {tag}</extra>"))
        fig.add_vline(x=after_d, line=dict(color="#888", width=1, dash="dash"))
        fig.update_layout(xaxis=dict(range=[xs[0], horizon]),
                          yaxis=dict(title="Scenarios not there yet", ticksuffix="%",
                                     range=[0, 101]))
        st.plotly_chart(_tf(_pc_tb_layout(fig)), width="stretch")
        _fn_caption(
            f"The share of scenarios in which the US has not reached each "
            f"milestone yet; the dashed line is the end of {label}.")
        return
    first = _pc_first_phase_mo()
    sweep = [(k, plan if not k else _pc_plan_when(today, k, horizon))
             for k in _PC_TB_SHIFTS if first + k >= 0]
    starts = [origin + (p["start"] - free['day']) for _, p in sweep]
    here = [k for k, _ in sweep].index(0)
    chance = view == _PC_TB_VIEWS[1]
    notes = []
    for n in names:
        rs = [_pc_time_bought(cap(base[n]), cap(pick(p[n])), after) for _, p in sweep]
        title = n[0].upper() + n[1:]
        if chance:
            ys = [100.0 * r["p_plan"] for r in rs]
            fig.add_trace(go.Scatter(
                x=[starts[0], starts[-1]], y=[100.0 * rs[0]["p_base"]] * 2, mode="lines",
                line=dict(color=_PC_TB_COLORS[n], width=1, dash="dot"),
                name=f"{title}, no plan", hoverinfo="skip"))
            d, edge = _pc_even_odds_start(starts, [r["p_plan"] for r in rs])
            notes.append(f"{n} by {d:%b %Y}" if d else
                         f"{n} at every start shown" if edge == "all" else
                         f"{n} at no start shown")
        else:
            ys = [12.0 * r["bought"][1] if np.isfinite(r["bought"][1]) else None
                  for r in rs]
        fig.add_trace(go.Scatter(
            x=starts, y=ys, mode="lines+markers", connectgaps=False,
            line=dict(color=_PC_TB_COLORS[n], width=2),
            marker=dict(size=[11 if i == here else 5 for i in range(len(starts))],
                        color=_PC_TB_COLORS[n], line=dict(color="white", width=1)),
            name=title,
            hovertemplate=("%{y:.0f}%" if chance else "%{y:.1f} months")
                          + " if the plan starts %{x|%b %Y}<extra>" + title + "</extra>"))
    fig.update_layout(
        xaxis=dict(title="The plan's first phase starts"),
        yaxis=(dict(title=f"Chance it comes after {label}", ticksuffix="%",
                    range=[0, 101]) if chance
               else dict(title="Median time bought (months)", rangemode="tozero")))
    st.plotly_chart(_pc_tb_layout(fig), width="stretch")
    if chance:
        _fn_caption(
            f"The whole plan moved earlier and later; the large dot is the plan "
            f"as set. Even odds or better of coming after {label} need a start "
            f"for {', for '.join(notes)}.",
            ("Even odds", "The latest start at which at least half the "
             "scenarios reach the milestone after the date, read between "
             "the starts shown. Dotted lines are the chance with no plan."))
    else:
        _fn_caption(
            "The whole plan moved earlier and later; the large dot is the plan "
            "as set. Median time bought is the middle scenario's delay.",
            ("Median time bought", "A gap in a line is a start from which at "
             "least half the scenarios do not reach the milestone inside "
             "*Project through*. The spread around a median is wide: the "
             "table's 80% range and the chance view show it."))


def _pc_plan_fig(today, pause_d, pace, horizon):
    """The plan as two step panels on one time axis: the pace the US runs at
    (`_pc_pace_changes`) and each use's R&D compute against no plan
    (`_pc_cut_spans`, overlapping spans multiplying)."""
    from plotly.subplots import make_subplots
    chg =_pc_pace_changes(pause_d, pace, _pc_pace_windows(today))
    spans = _pc_cut_spans(today)
    dates = sorted({today, horizon, *(d for d, _ in chg),
                    *(d for a, b, _ in spans for d in (a, b) if d is not None)})
    # A training freeze deepens month by month: the median scenario's
    # compute growth since its start, Takeoff's own rate and slowdown.
    holds = [(a, b) for a, b, k in spans if k == _PC_HOLD]
    run = _tk_run_seeded(today.replace(hour=0, minute=0, second=0, microsecond=0)) \
        if holds else None
    grown = None
    if isinstance(run, dict) and "error" not in run:
        prm, rates = run["result"]["params"], run["inputs"]["rest"][3]
        rate = float(np.median(rates)) if rates is not None else np.log(prm["compute_growth"])

        def grown(d):
            return takeoff.log_level(max((d - today).days, 0) / 365.25, rate,
                                     rate * prm["compute_slowdown"] / 100,
                                     prm["compute_slow_years"])
        h0, h1 = min(a for a, _ in holds), max(b for _, b in holds)
        dates = sorted({*dates, *(_pc_add_months(h0, m) for m in range(
            1, (min(h1, horizon).year - h0.year) * 12 + min(h1, horizon).month - h0.month + 1))})
    dates = [d for d in dates if today <= d <= horizon]

    def pace_at(d):
        return next((p for when, p in reversed(chg) if when <= d), 1.0)

    def kept_at(d, i):
        kept = float(np.prod([k[i] for a, b, k in spans
                              if a <= d and (b is None or d < b) and k != _PC_HOLD]))
        if i == 0 and grown is not None and h0 <= d < h1:
            kept *= float(np.exp(-max(grown(d) - grown(h0), 0.0)))
        return kept
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        row_heights=[0.45, 0.55])
    fig.add_trace(go.Scatter(
        x=dates, y=[100 * pace_at(d) for d in dates], mode='lines',
        line=dict(color=_PC_PACE_COLOR, width=2.5, shape='hv'), name='US pace',
        fill='tozeroy', fillcolor='rgba(123,63,160,0.12)',
        hovertemplate='%{x|%b %Y}<br>%{y:.0f}% of its own speed<extra>US pace</extra>'),
        row=1, col=1)
    for i, name in enumerate(_PC_USES.values()):
        fig.add_trace(go.Scatter(
            x=dates, y=[100 * kept_at(d, i) for d in dates], mode='lines',
            line=dict(color=_PC_PLAN_USE_COLORS[i], width=2, shape='hv',
                      dash=('solid', 'dash', 'dot')[i]),
            name=name.capitalize() if i < 2 else name,
            hovertemplate='%{x|%b %Y}<br>%{y:.0f}% of no-plan compute'
                          f'<extra>{name}</extra>'), row=2, col=1)
    top = max(110.0, *(100 * kept_at(d, i) for d in dates for i in range(3)))
    fig.update_yaxes(title_text="US pace", ticksuffix="%", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="R&D compute", ticksuffix="%", range=[0, top * 1.05],
                     row=2, col=1)
    fig.update_xaxes(range=[today, horizon])
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
                      hovermode='x unified')
    return fig


def _pc_render_why(chan, grid0, traj0, target0, years, years_base, *,
                   cn_gain, cn_extra, cn_run_mo, us_run_mo, anchor_name,
                   anchor_d, anchor_eci, horizon_year, notes=(),
                   t_pause=None, pause_label=None, surpass_mo=None,
                   withhold=False, dist_stop_t=None, remote_stop_t=None,
                   comp_dead=None, pause_date=None,
                   us_gain=None, paced=False, cn_lag_d=_SHIP_LAG_DEFAULTS["cn_ship_lag"]):
    """Bottom-of-panel breakdown: why China's catch-up takes the months it does.

    The table gives each source's rate at the pause, its average from the
    pause to the crossing (what it closes over that span) and its rate at the
    crossing (`_pc_rate_at`), then the months the gap would take at each total
    rate: the average's is the actual catch-up. A distillation cell reads
    "Stopped" from the stop lever's date (`dist_stop_t`, years from China's
    anchor) and "Dried up" once China has caught its teacher (the last
    pre-freeze release when `withhold`, else the bar); the abroad compute
    row reads "Stopped" from the remote-access cut (`remote_stop_t`), and the
    compute rate "Regrowing" inside that cut's setback window (`comp_dead`).
    `years` is
    the final crossing
    (run-length shift included), `target0`/`traj0`/`grid0` the organic bar
    and paths the channels accumulated against, `t_pause` years from China's
    anchor per sample, `surpass_mo` the card's months. `us_gain` is, per
    sample, how far a paced US climbs from the pacing date to the crossing
    (None or 0 when paused): China must close that too, so the months to
    close the gap at a rate use the rate net of the US's average climb.
    `cn_lag_d` is China's release lag, netted out as the card nets it.
    """
    ok = np.isfinite(years)
    if ok.sum() < 100 or t_pause is None:
        return
    t_cross = np.where(ok, np.maximum(years - cn_extra - 1e-6, 0.0), np.nan)
    # Compute splits in two when the sim carried a domestic-only shadow: what
    # domestic clusters alone would have contributed, and the rest. The split
    # is a counterfactual with no rate of its own, so the measured compute
    # rate is shown once, on the first compute row.
    keys = _CC_CHANNELS + tuple(k for k in ('speedup', 'theft') if k in chan)
    cum = {k: chan[k] for k in keys}
    if 'compute_domestic' in chan:
        cum['compute_domestic'] = chan['compute_domestic']
        cum['compute_abroad'] = chan['compute'] - chan['compute_domestic']
        del cum['compute']
    rates = {k: tuple(float(np.nanmedian(_pc_rate_at(chan[k], grid0, t)))
                      for t in (t_pause, t_cross)) for k in keys}
    after = {k: float(np.nanmedian(_pc_at_years(arr, grid0, t_cross)
                                   - _pc_at_years(arr, grid0, t_pause)))
             for k, arr in cum.items()}
    if 'speedup' in after and after['speedup'] < 0.05 \
            and max(rates['speedup']) < 0.05:
        # China never reached its automated coder before the crossing.
        del after['speedup'], rates['speedup']
    if cn_run_mo != us_run_mo:
        after['run'] = cn_gain
    # Unrounded, for tests: a small row can display as 0.0.
    st.session_state["_pc_why_after"] = dict(after)
    # Years from the pause to the crossing (median over paths): each source's
    # average rate is what it closes over that span.
    span = float(np.nanmedian((t_cross - t_pause)[ok]))
    at_pause = _pc_at_years(traj0, grid0, t_pause)
    cn_at = float(np.nanmedian(at_pause))
    gap = float(np.nanmedian(np.asarray(target0) - at_pause))
    us_up = (float(np.nanmedian(np.asarray(us_gain)[ok]))
             if us_gain is not None else 0.0)
    us_avg = us_up / span if span > 0 else 0.0
    split = 'compute_domestic' in cum
    # Distillation scales with China's remaining gap to its teacher, so it
    # reaches zero as China catches it; the monthly sim sets each month's
    # rate from the gap at the month's start, which leaves a sliver in the
    # crossing month. Under a tenth of its pace at the pause, it reads as 0.
    d0, d1 = rates['distillation']
    if d1 < max(0.05, 0.1 * d0):
        rates['distillation'] = (d0, 0.0)
    c0, c1, c2 = ("China ECI/yr at US pacing start" if paced
                  else "China ECI/yr at US pause", "Overall China ECI/yr",
                  "China ECI/yr at US/China cross")

    def _fmt(v):
        return "\u2014" if v is None else f"{v:.1f}"

    # Average rates: each source's median post-pause ECI over the span. The
    # total is the gap over the span; the medians of the parts fall short of
    # the median of the whole, and that difference is its own row, so the
    # rows still add up.
    ravg = (gap + us_up) / span if span > 0 else None

    def _avg(v):
        return v / span if span > 0 else None

    rows, shown, row_sum = [], False, 0.0
    for k, eci in sorted(after.items(), key=lambda kv: -kv[1]):
        avg = _avg(eci)
        if k == 'run':
            label, r = (f"Longer training run, {cn_run_mo} mo instead of "
                        f"{us_run_mo}"), (None, None)
        else:
            label = _PC_CHANNEL_LABELS[k]
            if k == 'diffusion':
                _cut = st.session_state.get("pc_leak_cut",
                                            _PC_DEFAULTS["pc_leak_cut"])
                _stolen = st.session_state.get(
                    "pc_theft_share", _PC_DEFAULTS["pc_theft_share"])
                _leak = f"cut {_cut}%" if _cut else "not cut"
                label += (f" ({_stolen}% stolen, leak of the rest {_leak})"
                          if _stolen else f" (leak {_leak})")
            r = rates.get(k, (None, None))
            if split and k in ('compute_domestic', 'compute_abroad'):
                # The split is a counterfactual with no rate of its own: the
                # measured compute rate shows once, on the first compute row.
                if shown:
                    r, avg = (None, None), None
                else:
                    r = rates['compute']
                    avg = _avg(after['compute_domestic']
                               + after['compute_abroad'])
                    label += " (rate: all compute)"
                shown = True
        start, mid, end = _fmt(r[0]), _fmt(avg), _fmt(r[1])
        if (comp_dead is not None and r[0] is not None
                and k in ('compute', 'compute_domestic', 'compute_abroad')):
            # Inside the setback China is rebuilding to the run size it had
            # abroad, which adds no new capability.
            for when, col in ((t_pause, 0), (t_cross, 1)):
                if comp_dead[0] <= float(np.nanmedian(when)) < comp_dead[1] \
                        and r[col] < 0.05:
                    if col == 0:
                        start = "Regrowing"
                    else:
                        end = "Regrowing"
        if k == 'compute_abroad' and remote_stop_t is not None:
            if float(np.nanmedian(t_pause)) >= remote_stop_t:
                start = mid = "Stopped"
            if float(np.nanmedian(t_cross)) >= remote_stop_t:
                end = "Stopped"
        if k == 'diffusion' and r[1] is not None and r[1] < 0.05:
            end = "Dried up"
        if k == 'distillation':
            # Two different reasons for a zero: the lever cut it, or China
            # caught the model it learns from.
            for when, col in ((t_pause, 'start'), (t_cross, 'end')):
                t_med = float(np.nanmedian(when))
                val = r[0] if col == 'start' else r[1]
                if dist_stop_t is not None and t_med >= dist_stop_t:
                    tag = "Stopped"
                elif val is not None and val < 0.05:
                    tag = "Dried up"
                else:
                    continue
                if col == 'start':
                    start = tag
                else:
                    end = tag
            # Cut by the pause, it closes nothing over the whole catch-up.
            if start == "Stopped":
                mid = "Stopped"
        rows.append({"Source": label, c0: start, c1: mid, c2: end})
        row_sum += avg or 0.0
    other = ravg - row_sum if ravg is not None else 0.0
    if abs(other) >= 0.05:
        rows.append({"Source": _PC_WHY_OTHER, c0: "", c1: _fmt(other),
                     c2: ""})
    r0 = sum(r[0] for r in rates.values())
    r1 = sum(r[1] for r in rates.values())
    rows.append({"Source": "Total", c0: _fmt(r0), c1: _fmt(ravg),
                 c2: _fmt(r1)})

    # Months net of China's release lag, as on the card ("Time for China to
    # surpass"), so the table and the card net out the same days.
    lag_mo = cn_lag_d / 30.44

    def _months(rate):
        # Net of the US's own average climb when it is paced.
        net = (rate or 0.0) - us_avg
        return gap / net * 12 - lag_mo if net > 1e-9 else None

    def _mo(rate):
        m = _months(rate)
        return _pc_span(m) if m is not None else "never"

    rows.append({"Source": f"Time to close the {gap:.0f} ECI gap",
                 c0: _mo(r0), c1: _mo(ravg), c2: _mo(r1)})

    def _date(rate):
        m = _months(rate)
        if pause_date is None or m is None:
            return "never" if pause_date is not None else "\u2014"
        return f"{pause_date + timedelta(days=m * 30.44):%b %Y}"

    # At the crossing's own rate the date is not meaningful (it is the rate
    # at the end, not one China holds from the pause), so that cell is blank.
    rows.append({"Source": "Crossover date", c0: _date(r0), c1: _date(ravg),
                 c2: ""})
    st.markdown("##### Why this US-China gap?")

    _fn_line(
        f"At the {'pacing start' if paced else 'pause'} ({pause_label}) "
        f"China is at ~{cn_at:.0f}, **{gap:.0f} ECI** short"
        + (f", and the paced US keeps climbing ~{us_avg:.1f} ECI/yr"
           if paced else "")
        + ". At its starting pace that would take "
        f"{_mo(r0)}; as distillation and diffusion run out it slows, so the "
        f"actual average gives **{_mo(ravg)}**.",
        ("run out",
         ("Diffusion fades after the leak is cut, over the absorption time "
          "under *Advanced*. "
          if st.session_state.get("pc_leak_cut", _PC_DEFAULTS["pc_leak_cut"])
          else "Diffusion shrinks as the gap it feeds on closes. ")
         + ("Distillation fades as China nears the best model it can learn "
            "from, which with models withheld sits below the bar."
            if withhold else
            "Distillation fades as China nears the US frontier it learns "
            "from.")),
        ("actual average", f"Net of China's {cn_lag_d:.0f}-day lag from a "
                           "model finishing training to its release, as on "
                           "the card; the card is a median over paths, so "
                           "the two can differ by a few weeks."))

    def _shade(v):
        return {"Stopped": "background-color: #F4CCCC; color: #7F1010",
                "Dried up": "background-color: #FCE8D5; color: #8A4B00",
                "Regrowing": "background-color: #E3EAF5; color: #2B4C7E"
                }.get(v, "")

    df = pandas.DataFrame(rows)
    # The average is the column that sets the months, so it is lifted and the
    # endpoint rates are muted. Translucent fills read in either theme.
    st.table(df.style
             .map(lambda v: "background-color: rgba(31,119,180,0.14); "
                            "font-weight: 600", subset=[c1])
             .map(lambda v: "color: rgba(128,128,128,0.95)", subset=[c0, c2])
             .map(_shade)
             .apply(lambda r: ["font-weight: bold" if r.name >= len(df) - 3
                               else ""] * len(r), axis=1)
             .hide(axis="index"))
    tags = {v for row in rows for v in row.values()}
    legend = []
    if abs(other) >= 0.05:
        legend.append("<b>Other</b>: each source shows its own median over "
                      "the simulated runs, and those medians add up to less "
                      "than the median run closes, since the sources vary "
                      "from run to run. This row is the difference.")
    if "Stopped" in tags:
        cut = [n for n, on in (("distillation", dist_stop_t is not None),
                               ("remote-access", remote_stop_t is not None))
               if on]
        legend.append("<b>Stopped</b>: cut by the " + " and ".join(cut)
                      + (" levers." if len(cut) > 1 else " lever."))
    if "Regrowing" in tags:
        legend.append("<b>Regrowing</b>: rebuilding on domestic clusters to "
                      "the run size it had abroad, which adds no capability, "
                      f"until {anchor_d + timedelta(days=comp_dead[1] * 365.25):%b %Y}.")
    if "Dried up" in tags:
        dry = {row["Source"].split(",")[0] for row in rows
               if "Dried up" in row.values()}
        why = []
        if "US software" in dry:
            why.append("US software, China has absorbed the US methods that "
                       "leaked before the " + ("cut" if st.session_state.get(
                           "pc_leak_cut", _PC_DEFAULTS["pc_leak_cut"])
                           else "pause"))
        if "Distillation" in dry:
            why.append("distillation, China has caught "
                       + ("the last model the US released before withholding "
                          "began" if withhold else "the paused US frontier"))
        legend.append("<b>Dried up</b>: for " + "; for ".join(why) + ".")
    if legend or notes:
        _fn_caption(" ".join(legend + (["Rates under these settings."]
                                       if notes else [])),
                    *([("these settings", " ".join(notes))] if notes else []))


def _pc_render_us_pause(today, pause_d, caps, run_days=_DAYS_2MO,
                        us_steps=None, timing_label=_DC_TIMING_OPTIONS[0],
                        horizon=None, caps_now=None, state_out=None,
                        levers_box=None, pace=0.0, advanced_box=None,
                        cut_box=None, review=None, limit=None, cap=None):
    """If the US paused or paced: China's catch-up to the US frontier, in ECI.

    The plan's compute changes (`_pc_cut_schedule`) and `review`, its ban on
    runaway RSI ((start date, end date or None, months), `_pc_ban_rule`,
    `takeoff.simulate`'s `review`), and `limit`, its ban on AI in AI R&D
    (`_pc_ai_rule`, `takeoff.simulate`'s `ai_limit`), and `cap`, its capability cap
    (`_pc_cap_rule`, `_tk_cap`), rerun the US and China's takeoff, and
    `cut_box` takes their equivalent pacing plan.

    The pause is the **plan's first phase's start** (`_pc_first_phase_mo`, read by
    `render_pacing` so the bar it implies is available to both halves of
    the tab), not a compute threshold: the question the panel answers is
    "if the US stopped *then*, how long until China is level", and the
    compute scale reached by then is an output of that choice rather than
    its input. That scale is what the *Compute Thresholds* race below then
    uses as its bar — there is no separate threshold control.

    `pause_d` is the pause on the run-finished clock and `caps` the
    `_pc_capacity_at()` reading of each country at that date, both from the
    caller. `us_steps` is the sidebar-pooled US country series
    (capacity-online dates, run-length units) so the climb pace follows the
    tab's networking selector; single-site fallback without it.

    Until the pause the US frontier climbs at the compute-derived rate, and
    the bar China must cross is the best model the US has *trained* by then:
    that climb plus `_PC_SHIP_LAG_DAYS` of extra climb, since the trained
    frontier leads the released one (that the climb is calibrated on) by the
    realized ship lag. The paused stock stays distillable while a gap
    remains, then China runs on its indigenous algorithmic rate
    (_cc_innovation_algo_band) plus its compute term alone.

    The pause arrives on the **run-finished** clock, the panel's natural
    one; the date shown carries `timing_label`'s offset like every other
    date here, which is what keeps the US-China gap milestone-invariant
    (see below).

    Dates follow `timing_label` (the sidebar's *Date points at*): both
    countries' events shift in lockstep to the chosen milestone — run
    starts / run finishes / model releases — so the US–China gap never
    depends on the setting. Internally the math runs on natural clocks (the
    pause at run completion, China's ECI data at release dates); the
    display offsets are `shift − run` for compute-side events and
    `shift − run − 30d` for release-dated ones. No stochastic release-queue
    wait is added anywhere (deliberately unlike the CC tab's 161 section):
    a queue delays both countries alike, so it would widen the window
    without moving the gap.

    `horizon` is the sidebar's *Project through* date: it bounds the sim's
    search grid and the chart's x-axis alike, so this panel ends where the
    timeline chart above it does. A crossing past it is reported as "not
    by <year>" rather than searched for anyway.

    The state-of-play table's rows go into `state_out` (a list) for the
    caller to draw above *Compute Thresholds*. The policy levers draw into
    `levers_box`, the caller's slot at the top of the sidebar, and their
    finer settings into `advanced_box`, a slot at the top of the caller's
    *Advanced* expander (its own expander when None).

    `pace` (0–1, `_pc_pace_plan`) is the share of its ECI growth the
    US keeps from `pause_d`: its path runs on a clock that ticks `pace` years
    a year from then (`_pc_paced_clock`), so 0 is the pause and 1 no pacing.
    The bar China must cross then keeps moving, and the released frontier
    the distillation gap reads trails it by the ship lag.
    """
    # Lockstep milestone offsets (see docstring).
    shift = _dc_timing_shift(timing_label, run_days)
    us_lag_d, cn_lag_d = _ship_lag("us"), _ship_lag("cn")

    def _to_ms(lag):
        """Days from a run finishing to the sidebar's milestone; a release
        comes each side's own trained-to-release lag later."""
        return lag if timing_label == _PC_TIMING_RELEASE else shift - run_days
    off_us = timedelta(days=_to_ms(us_lag_d))              # US trained events
    off_us_rel = off_us - timedelta(days=us_lag_d)         # US release dates
    off_cn = timedelta(days=_to_ms(cn_lag_d) - cn_lag_d)   # China release dates
    d_pause_v = pause_d + off_us
    if levers_box is None:
        levers_box = st.sidebar.container()
    # Every compute change in the plan, [(date, label)], for the chart's rules.
    _cut_spans = _pc_cut_spans(today)
    _cut_rules = [r for a, b, kept in _cut_spans for r in (
        [(a, _pc_uses_label(kept))] + ([(b, "R&D compute restored")] if b else []))]
    _no_pace = (pace >= 1 and not _pc_pace_windows(today) and not _cut_spans
                and review is None and limit is None and cap is None)
    # What the Takeoff rerun is under, for the labels: "compute cut", "RSI
    # ban", both, or None.
    _lever = (" and ".join(n for n, on in (("compute cut", _cut_rules), ("RSI ban", review),
                                           ("AI R&D ban", limit), ("capability cap", cap))
                           if on) or None)
    with levers_box:
        withhold = st.checkbox(
            "US does not give access to strongest models from pacing start",
            key="pc_withhold",
            value=_PC_DEFAULTS["pc_withhold"], disabled=_no_pace,
            help="A release freeze: once the run that ends at the pacing date "
                 "starts, the US ships nothing new to the public, so the best "
                 "queryable teacher is the last generation released before "
                 "then: one run's climb (plus the ship lag) below the bar. Off: "
                 "the US keeps serving its frontier, paced or paused. Greyed "
                 "out, and off, with no pacing.") and not _no_pace
        _lvl = _cc_cn_level_offset(load_eci_compute(mtime=_eci_mtime()))
        stop_dist = st.checkbox(
            "Cut Chinese distillation as of today", key="pc_stop_dist",
            help="API-level controls and labs coordinating against "
                 "harvesting US model outputs: the distillation channel is cut "
                 "from today onward, by the share set below, instead of "
                 "decaying only as the gap closes. The cut slows the forward "
                 "rate only — measured distillation is mostly a level "
                 + (f"(~{_lvl[0]:+.0f} ECI at matched compute and date vs US "
                    "models, iso-compute rates indistinguishable), "
                    if _lvl else "advantage, ")
                 + "and points already banked stay banked.")
        if st.session_state.get("pc_dist_cut") not in _PC_DIST_CUT_OPTIONS:
            st.session_state.pop("pc_dist_cut", None)
        dist_cut = st.select_slider(
            "Share of harvested data stopped", options=_PC_DIST_CUT_OPTIONS,
            value=_PC_DEFAULTS["pc_dist_cut"], key="pc_dist_cut",
            disabled=not stop_dist,
            format_func=_pc_dist_cut_label,
            help="Distilled capability falls about "
                 f"{_PC_DIST_PER_OOM:.0%} per 10\u00d7 less harvested data "
                 f"([IFP]({_CN_SRC_SOURCE_IFP}), 20\u201335%, the range in "
                 "brackets), so a 90% cut keeps ~75% of the channel and only "
                 "a total cut stops it. "
                 "Anthropic reports its defences cut harvested data 90\u201399%; "
                 "IFP's antitrust safe harbour aims at 95%. Needs the checkbox "
                 "above.")
        dist_keep = _pc_dist_keep(dist_cut) if stop_dist else 1.0
        stop_remote = st.checkbox(
            "Cut Chinese remote access to compute abroad", key="pc_stop_remote",
            help="Chinese labs lose the Johor sites and rented "
                 "clusters abroad: their largest run falls back to the biggest "
                 "domestic cluster (a level setback the domestic buildout must "
                 "first regrow), and grows at the domestic catalogued pace "
                 "thereafter.")
        _duv_end = horizon if horizon is not None else _PC_HORIZON
        # The growth slider sits under Advanced, below this help text, so read it
        # a rerun early, as the blend weights are.
        _imp_cut = _duv_policy_cut(
            today, _duv_end, growth=st.session_state.get(
                "pc_duv_growth", _PC_DEFAULTS["pc_duv_growth"])) or 0.0
        duv_ban = st.checkbox(
            "Ban DUV immersion lithography exports to China from 2027",
            key="pc_duv_ban",
            help="The China-wide DUVi import ban CTS proposes (Brown & Khan, "
                 f"[report]({_DUV_SOURCE_URL})). It lowers the report's ceiling "
                 "on China's AI chip output, but China's real output today sits "
                 "far below even the banned ceiling, so the ban bites only once "
                 f"output grows into it: **{_imp_cut:.0%}** less growth to "
                 f"{_duv_end.year}. That cut comes off China's domestic compute "
                 "growth, compounding with the other chip levers. See the "
                 "China tab's lithography chart.")
        _ss = st.session_state
        _svc_path = _duv_cut_path(
            (2028,), False,
            _ss.get("pc_duv_decay", _PC_DEFAULTS["pc_duv_decay"]) / 100.0,
            _ss.get("pc_duv_growth", _PC_DEFAULTS["pc_duv_growth"]),
            _ss.get("pc_duv_wafer", _PC_DEFAULTS["pc_duv_wafer"]) / 100.0)
        duv_service = st.checkbox(
            "Ban servicing of DUVi at China's advanced fabs from 2027",
            key="pc_duv_service",
            help="No foreign servicing, spare parts or field upgrades for the "
                 "scanners making China's AI chips, so that fleet erodes at the "
                 "rate set under *Advanced*. The output bound by 7nm wafer "
                 "capacity shrinks with it at once; the HBM-limited rest only "
                 "once the fleet falls below what HBM supply allows. At these "
                 f"settings: **{_svc_path['2028']:.0%}** less chip-output "
                 "growth in 2028.")
        _cut_end = horizon if horizon is not None else _PC_HORIZON
        legal_growth = st.slider(
            "Legal US chip sales grow, chips a year past 2027", 0, 50,
            value=_PC_DEFAULTS["pc_legal_growth"], step=5, format="%d%%",
            key="pc_legal_growth",
            help="How fast the number of chips sold legally to China grows "
                 "after IFP's 2027 estimate, with no new controls. Each chip "
                 f"also gets ×{_CN_SRC_CHIP_PERF_GROWTH:g} more powerful "
                 "a year (Epoch's hardware trend; legal chips stay a "
                 "generation behind the frontier). Sets China's compute mix "
                 "with or without levers, so it sizes what stopping legal "
                 "sales removes; China's experiment compute follows it.")
        # The smuggling growth slider sits below this help text, so read it
        # a rerun early, as the cut-off dates are.
        _grow = dict(legal_growth=legal_growth / 100.0,
                     smug_growth=st.session_state.get(
                         "pc_smug_growth", _PC_DEFAULTS["pc_smug_growth"])
                     / 100.0)
        # The cut-off dates sit under Advanced, below this help text, so
        # read them a rerun early, as the DUVi growth rate is.
        _legal_cut = _cn_src_channel_cut(
            _pc_when_date(st.session_state.get("pc_legal_when"), today),
            _cut_end, {"legal": 1.0}, **_grow)
        stop_legal = st.checkbox(
            "Stop legal US chip sales to China", key="pc_stop_legal",
            help="No more H200 licences or RTX gaming and workstation cards, "
                 "IFP's [package]"
                 f"({_CN_SRC_SOURCE_IFP}): legal sales are ~25% of what China "
                 "adds at home in 2026 (China tab, *Where China's compute "
                 f"comes from*). **{_legal_cut:.0%}** less domestic compute "
                 f"growth to {_cut_end.year}, compounding with the other chip "
                 "levers. "
                 "From today unless dated later under *Advanced*.")
        _hbm_g = _cn_src_channel_cut(
            _pc_when_date(st.session_state.get("pc_hbm_when"), today),
            _cut_end, {"domestic": _PC_HBM_CUT}, **_grow)
        hbm_ctl = st.checkbox(
            "Control smuggled foreign HBM", key="pc_hbm",
            help="Close the co-packaging loophole, red-flag guidance and "
                 "investigations, from IFP's [package]"
                 f"({_CN_SRC_SOURCE_IFP}). China cannot make HBM at scale, so "
                 "memory, not lithography, binds its chip output; IFP sizes "
                 f"these controls at {_PC_HBM_CUT:.0%} of domestic output. "
                 f"**{_hbm_g:.0%}** less domestic compute growth to "
                 f"{_cut_end.year}. From today unless dated later under "
                 "*Advanced*.")
        smug_growth = st.slider(
            "Smuggled chips grow, chips a year past 2027", 0, 50,
            value=_PC_DEFAULTS["pc_smug_growth"], step=5, format="%d%%",
            key="pc_smug_growth",
            help="How fast the number of chips smuggled into China grows "
                 "after IFP's 2027 estimate, with no new enforcement. Each "
                 f"chip also gets ×{_CN_SRC_CHIP_PERF_GROWTH:g} more "
                 "powerful a year (Epoch's hardware trend). 0% holds the "
                 "count at 2027's, since larger flows are easier to catch. "
                 "Sets China's compute mix with or without levers, so it "
                 "sizes what the smuggling cut removes; China's experiment "
                 "compute follows it.")
        _f = load_china_compute_sources(_cn_src_mtime())["flow"]
        _smug_share = (sum(_f[y]["smuggled"][0] for y in ("2026", "2027"))
                       / sum(_f[y][k][0] for y in ("2026", "2027")
                             for k in _CN_SRC_IN_CHINA))
        cut_smuggling = st.slider(
            "Cut smuggling to China by", 0, 100,
            value=_PC_DEFAULTS["pc_cut_smuggling"], step=5, format="%d%%",
            key="pc_cut_smuggling",
            help="Due diligence and enforcement against diversion; IFP models "
                 "its package as halving smuggling. Smuggled chips are "
                 f"~{_smug_share:.0%} "
                 "of what China adds at home in 2026\u201327. The cut comes "
                 "off China's domestic compute growth with the other supply "
                 "levers, from today unless dated later under *Advanced*.")
        # The absorption slider sits under Advanced, below this help text, so
        # read it a rerun early, as the DUVi growth rate is.
        _absorb = float(st.session_state.get(
            "pc_leak_absorb", _PC_DEFAULTS["pc_leak_absorb"]))
        st.markdown("**US software reaching China**")
        _s0 = st.session_state.get("_pc_leak_share")
        theft_share = st.slider(
            "Share of US research stolen", 0, 100,
            value=_PC_DEFAULTS["pc_theft_share"], step=10, format="%d%%",
            key="pc_theft_share",
            help="Covert theft of the US labs' code and data, from today or "
                 "the date under *Advanced*. On this share China gets US "
                 "software progress at once rather than through the leak: it "
                 "jumps by that share of the ECI gap compute does not "
                 "explain, moves its research compute into training, then "
                 "keeps pace with US software there. Compartments limit what "
                 "one compromised person or device gives away. 0%: US "
                 "software stays secure.")
        theft_soft = theft_share > 0
        leak_cut = st.slider(
            "Open leak stopped", 0, 100,
            value=_PC_DEFAULTS["pc_leak_cut"], step=5, format="%d%%",
            key="pc_leak_cut", disabled=theft_share >= 100,
            help="Papers, talent moving, conferences: the open ways US "
                 "methods reach Chinese labs"
                 + (f", about {_s0:.0%} of US software progress today"
                    if _s0 else "")
                 + ". It runs on the share not stolen, so at 100% stolen "
                 "there is nothing left to stop. From today (or the date "
                 "under *Advanced*) this share of it stops; China absorbs "
                 f"what already leaked over ~{_absorb:g} yr (set under "
                 "*Advanced*). 0%: the leak runs at full rate.")
        stop_leak = leak_cut > 0
        sec_sched = st.checkbox(
            "Defenses tighten over time", key="pc_sec_sched",
            help="Security against distillation and US software reaching "
                 "China (the leak and theft alike) improves "
                 "on a schedule rather than in one cut: from today (or the "
                 "date under *Advanced*) a six-month sprint removes "
                 f"{_ss.get('pc_sec_sprint', _PC_DEFAULTS['pc_sec_sprint'])}% "
                 "of each channel, then what is left halves every "
                 f"{_ss.get('pc_sec_halve', _PC_DEFAULTS['pc_sec_halve']):g} "
                 "yr. It stacks on the cuts above. The schedule is the same "
                 "whatever the US does, so it flatters pacing if faster AI "
                 "would speed up security work. Set under *Advanced*.")
        theft_weights = st.checkbox(
            "China steals US model weights", key="pc_theft_weights",
            help="China lifts its frontier to the best model the US has "
                 "trained, once or every month after (set under *Advanced*), "
                 "then keeps progressing from there. Off, the model assumes "
                 "~SL5-secure weights (SL5: RAND's top security level, weights "
                 "protected against the most capable state attackers).")
        with (advanced_box if advanced_box is not None
              else st.expander("Advanced")):
            st.markdown("**When the controls bite**")
            _opts = _pc_when_options(today)
            for _k in ("pc_dist_when", "pc_leak_when", "pc_remote_when",
                       "pc_smug_when", "pc_legal_when", "pc_hbm_when",
                       "pc_sec_when"):
                if st.session_state.get(_k, _PC_WHEN_NOW) not in _opts:
                    st.session_state.pop(_k, None)
            dist_when = st.select_slider(
                "Distillation cut off", options=_opts,
                value=_PC_DEFAULTS["pc_dist_when"], key="pc_dist_when",
                disabled=not stop_dist,
                help="Enforcement takes time. Until this date China keeps "
                     "distilling under the gap-decay law; after it the channel "
                     "runs at the share *Share of harvested data stopped* leaves. "
                     "Needs the checkbox above.")
            leak_when = st.select_slider(
                "Methods leak cut off", options=_opts,
                value=_PC_DEFAULTS["pc_leak_when"], key="pc_leak_when",
                disabled=not stop_leak,
                help="Until this date the leak runs at full rate; after it "
                     "the leaked stock is absorbed over the time set below. "
                     "Needs the leak slider above.")
            leak_absorb = st.slider(
                "Years to absorb what already leaked", 0.0, 3.0,
                value=float(_PC_DEFAULTS["pc_leak_absorb"]), step=0.25,
                format="%.2g yr", key="pc_leak_absorb",
                disabled=not stop_leak and _no_pace,
                help="After the leak is cut, or once the US slows, diffusion "
                     "fades linearly over this long to the share left, as "
                     "China works through the methods it already has; a "
                     "paced US leaks new ones at its pace. 0 stops it at "
                     "once.")
            remote_when = st.select_slider(
                "Remote access cut off", options=_opts,
                value=_PC_DEFAULTS["pc_remote_when"], key="pc_remote_when",
                disabled=not stop_remote,
                help="China's compute grows on the export-control band until "
                     "this date, then takes the setback and continues at the "
                     "domestic pace — so a later cut costs more OOM to regrow. "
                     "Needs the checkbox above.")
            smug_when = st.select_slider(
                "Smuggling cut starts", options=_opts,
                value=_PC_DEFAULTS["pc_smug_when"], key="pc_smug_when",
                disabled=not cut_smuggling,
                help="Due diligence and enforcement take time to stand up. "
                     "Needs the smuggling slider above.")
            legal_when = st.select_slider(
                "Legal sales stop", options=_opts,
                value=_PC_DEFAULTS["pc_legal_when"], key="pc_legal_when",
                disabled=not stop_legal,
                help="The date licences stop being granted. Needs the "
                     "checkbox above.")
            hbm_when = st.select_slider(
                "HBM controls start", options=_opts,
                value=_PC_DEFAULTS["pc_hbm_when"], key="pc_hbm_when",
                disabled=not hbm_ctl,
                help="Needs the HBM checkbox above.")
            st.caption("All default to *Now*, which is what the levers on "
                       "their own mean. Moving a slider right buys China more "
                       "time on that channel before it closes.")
            st.divider()
            st.markdown("**Theft**")
            for _k in ("pc_theft_when", "pc_wt_when"):
                if st.session_state.get(_k, _PC_WHEN_NOW) not in _opts:
                    st.session_state.pop(_k, None)
            theft_when = st.select_slider(
                "Software theft starts", options=_opts,
                value=_PC_DEFAULTS["pc_theft_when"], key="pc_theft_when",
                disabled=not theft_soft,
                help="Needs the theft slider above.")
            theft_realloc = st.slider(
                "Training compute after moving research compute", 1.0, 10.0,
                value=float(_PC_DEFAULTS["pc_theft_realloc"]), step=0.5,
                format="%.2gx", key="pc_theft_realloc",
                disabled=not theft_soft,
                help="With the US's methods in hand China needs fewer of its "
                     "own experiments, so it trains on more of its compute, "
                     "on the stolen share. 2.5× moves all of Takeoff's "
                     "experiment and agent compute into training; 10×"
                     "assumes training is a tenth of R&D compute today.")
            wt_when = st.select_slider(
                "Weight theft", options=_opts,
                value=_PC_DEFAULTS["pc_wt_when"], key="pc_wt_when",
                disabled=not theft_weights,
                help="Needs the weight-theft checkbox above.")
            if st.session_state.get("pc_wt_mode") not in _PC_WT_MODES:
                st.session_state.pop("pc_wt_mode", None)
            wt_mode = st.selectbox(
                "Weights stolen", _PC_WT_MODES,
                index=_PC_WT_MODES.index(_PC_DEFAULTS["pc_wt_mode"]),
                key="pc_wt_mode", disabled=not theft_weights,
                help="Once: China gets that month's best US model and "
                     "carries on from it. Ongoing: it gets every new one.")
            st.divider()
            st.markdown("**Defenses that tighten over time**")
            sec_when = st.select_slider(
                "Defenses start", options=_opts,
                value=_PC_DEFAULTS["pc_sec_when"], key="pc_sec_when",
                disabled=not sec_sched,
                help="When the sprint begins. Needs the checkbox above.")
            sec_sprint = st.slider(
                "Removed by the six-month sprint", 0, 90,
                value=_PC_DEFAULTS["pc_sec_sprint"], step=5, format="%d%%",
                key="pc_sec_sprint", disabled=not sec_sched,
                help="Share of each channel the first six months of work "
                     "remove. 50% is the ambitious case: half gone six "
                     "months in.")
            sec_halve = st.slider(
                "Then what is left halves every", 0.5, 5.0,
                value=float(_PC_DEFAULTS["pc_sec_halve"]), step=0.5,
                format="%.2g yr", key="pc_sec_halve", disabled=not sec_sched,
                help="After the sprint, the channel halves this often. 1 yr "
                     "is the ambitious case; slower security work is a "
                     "longer halving time.")
            if st.session_state.get("pc_sec_on") not in _PC_SEC_ON_OPTIONS:
                st.session_state.pop("pc_sec_on", None)
            sec_on = st.selectbox(
                "Defenses apply to", _PC_SEC_ON_OPTIONS,
                index=_PC_SEC_ON_OPTIONS.index(_PC_DEFAULTS["pc_sec_on"]),
                key="pc_sec_on", disabled=not sec_sched,
                help="Distillation defenses (API controls, output monitoring) "
                     "can't reach ideas that diffuse through papers and "
                     "vendors, so the two can be set apart. On US software "
                     "they shrink the leak and the share stolen alike; "
                     "weight theft is untouched.")
            st.divider()
            st.markdown("**Any other slowdown of China's buildout**")
            dom_slow_user = st.slider(
                "Slow China's domestic compute growth by a further", 0,
                _PC_DOM_SLOW_MAX, value=_PC_DEFAULTS["pc_dom_slow"], step=1,
                format="%d%%", key="pc_dom_slow",
                help="For anything the chip levers above don't cover: other "
                     "equipment or fab controls, or a weaker buildout than "
                     "the catalogue shows. China's own clusters grow this "
                     "much slower than the catalogued domestic pace, "
                     "compounding with the DUVi, HBM, smuggling and "
                     "legal-sales cuts. It bites whether or not remote access "
                     "is cut, and a slower domestic pace also makes the "
                     "remote-access setback take longer to regrow. 0% = the "
                     "catalogued buildout.")
            st.divider()
            st.markdown("**DUVi fleet without servicing**")
            duv_decay = st.slider(
                "Advanced-fab DUVi capacity lost per year", 0,
                _DUV_SERVICE_DECAY_MAX, value=_PC_DEFAULTS["pc_duv_decay"],
                step=1, format="%d%%", key="pc_duv_decay",
                disabled=not duv_service,
                help="A judgment, not the report's: CTS says a servicing ban "
                     "would degrade the fleet but gives no rate. Low values "
                     "assume China self-services and cannibalizes its legacy "
                     "fleet for parts; high ones that lasers and stages go down "
                     "without foreign consumables. Needs the checkbox above.")
            duv_wafer = st.slider(
                "Share of China's AI chip output limited by 7nm wafers, "
                f"{int(_DUV_WAFER_BY)}", 0,
                100, value=_PC_DEFAULTS["pc_duv_wafer"], step=5,
                format="%d%%", key="pc_duv_wafer", disabled=not duv_service,
                help="The rest is limited by HBM supply. This share is bound "
                     "by advanced-fab wafer capacity (CTS names the non-HBM "
                     "Ascend 950PR), so every scanner those fabs lose costs it "
                     "output at once; the HBM-limited rest loses output only "
                     "once the shrunken fleet falls below it. It runs from "
                     f"{_DUV_WAFER_SHARE_NOW:.0%} in mid-"
                     f"{int(_DUV_WAFER_FROM)} to this share in mid-"
                     f"{int(_DUV_WAFER_BY)}, held after, as China's own HBM "
                     "eases that limit. Both shares are judgments: no source "
                     "splits China's output this way. Needs the checkbox "
                     "above.")
            duv_growth = st.slider(
                "Growth of China's AI chip output (\u00d7/yr, median)",
                *_DUV_CN_OUTPUT_GROWTH_RANGE,
                value=_PC_DEFAULTS["pc_duv_growth"], step=0.1, format="\u00d7%.1f",
                key="pc_duv_growth", disabled=not (duv_ban or duv_service),
                help="How fast China's real output, in H100e, grows toward the "
                     "lithography ceiling. The import ban bites only once output "
                     "reaches the banned ceiling, so this rate decides how soon "
                     "it matters. Epoch and SemiAnalysis put Ascend unit growth "
                     "at \u00d71.3\u20132.7/yr for 2026\u201327, with per-chip "
                     "performance rising on top. Needs a DUVi checkbox above.")
            st.divider()
            st.markdown("**What compute buys**")
            if st.session_state.get("pc_payoff") not in _PC_PAYOFF_OPTIONS:
                st.session_state.pop("pc_payoff", None)
            _pf, _, _pr = _pc_payoff_fit(load_eci_compute(mtime=_eci_mtime()))
            _pi = _pc_compute_payoff(_pf, _pr, "ifp")
            payoff_label = st.radio(
                "Capability from 10\u00d7 more training compute",
                list(_PC_PAYOFF_OPTIONS),
                index=list(_PC_PAYOFF_OPTIONS).index(
                    _PC_DEFAULTS["pc_payoff"]),
                key="pc_payoff",
                help=f"Our fit on frontier-grade models gives ~{_pf:.1f} ECI "
                     f"(~{_pf / _pr * 12:.0f} months of US progress at "
                     f"{_pr:.1f} ECI a year) per 10\u00d7; IFP's lead model "
                     f"gives {_PC_IFP_MO_PER_OOM:g} months (~{_pi:.0f} ECI) before "
                     "distillation. Neither is settled, so the default is "
                     "their average. China's total pace still matches its "
                     "observed slope, so this changes what the chip levers "
                     f"buy (about {_pi / _pf:.1f}\u00d7 as much at IFP's value "
                     "as at ours), not the catch-up without them.")
    # China's catch-up run is drawn beside the US run length, under the
    # caller's compute settings.
    us_run_mo = max(int(round(run_days / 30)), 1)
    cn_run_mo = int(st.session_state.get("pc_cn_run", us_run_mo))
    if not us_run_mo <= cn_run_mo <= _PC_CN_RUN_MAX:
        cn_run_mo = us_run_mo
    # The DUVi policies and the slider are independent levers: they compound.
    duv_cut = (_duv_policy_cut(today, _duv_end, ban_imports=duv_ban,
                               decay=(duv_decay / 100.0 if duv_service
                                      else 0.0), growth=duv_growth,
                               wafer=duv_wafer / 100.0) or 0.0)
    d_smug = _pc_when_date(smug_when, today)
    d_legal = _pc_when_date(legal_when, today)
    _grow = dict(legal_growth=legal_growth / 100.0,
                 smug_growth=smug_growth / 100.0)
    smug_cut = _cn_src_channel_cut(d_smug, _cut_end,
                                   {"smuggled": cut_smuggling / 100.0},
                                   **_grow)
    legal_cut = (_cn_src_channel_cut(d_legal, _cut_end, {"legal": 1.0},
                                     **_grow)
                 if stop_legal else 0.0)
    d_hbm = _pc_when_date(hbm_when, today)
    hbm_g = (_cn_src_channel_cut(d_hbm, _cut_end, {"domestic": _PC_HBM_CUT},
                                 **_grow)
             if hbm_ctl else 0.0)
    dom_slow_pct = int(round(100 * (1 - (1 - dom_slow_user / 100.0)
                                    * (1 - duv_cut) * (1 - smug_cut)
                                    * (1 - legal_cut) * (1 - hbm_g))))
    duv_names = " and ".join(n for n, on in (("import", duv_ban),
                                             ("servicing", duv_service)) if on)
    # Each chip-supply lever that is on, with its share of the cut.
    _supply = ([(f"the DUVi {duv_names} ban"
                 + ("s" if duv_ban and duv_service else ""), duv_cut)]
               if duv_names else [])
    if cut_smuggling:
        _supply.append((f"a {cut_smuggling}% smuggling cut", smug_cut))
    if stop_legal:
        _supply.append(("stopping legal sales", legal_cut))
    if hbm_ctl:
        _supply.append(("the HBM controls", hbm_g))
    _supply_txt = ", ".join(f"{c:.0%} from {n}" for n, c in _supply)
    d_dist = _pc_when_date(dist_when, today)
    d_leak = _pc_when_date(leak_when, today)
    d_sec = _pc_when_date(sec_when, today)
    d_theft = _pc_when_date(theft_when, today)
    d_wt = _pc_when_date(wt_when, today)
    sec_dist = sec_sched and sec_on != "US software only"
    sec_leak = sec_sched and sec_on != "Distillation only"
    d_remote = _pc_when_date(remote_when, today)
    cc_rows = load_eci_compute(mtime=_eci_mtime())
    eci_all = load_eci_frontier(mtime=_eci_mtime())
    us_fr = _cc_country_frontier(eci_all, 'United States of America')
    cn_fr = _cc_country_frontier(eci_all, 'China')
    dec = _cc_decomp(cc_rows)
    inno = _cc_innovation_algo_band(cc_rows)
    if len(us_fr) < 2 or len(cn_fr) < 2 or dec is None or inno is None:
        st.info("Not enough ECI data for the pause scenario.")
        return
    # Both sides start from `_cc_frontier_anchor`'s blend, each path drawn
    # across its spread.
    _ud, _ue, us_half, _un = _cc_frontier_anchor(us_fr)
    us_best = (_ud, _ue, _un)
    anchor_d, anchor_eci, cn_half, anchor_name = _cc_frontier_anchor(cn_fr)
    if anchor_eci >= us_best[1]:
        st.success(f"{pretty(anchor_name)} is already at the US frontier.")
        return

    a_fit, b_algo, _us_rate24 = _pc_payoff_fit(cc_rows)
    a_partial = _pc_compute_payoff(a_fit, _us_rate24,
                                   _PC_PAYOFF_OPTIONS[payoff_label])
    # A longer Chinese run is a one-off *level* move, not a faster rate: it
    # puts ×(L/L_us) the compute into one model, worth a_partial per ×10 of
    # capability, and needs proportionally less cluster so the hardware is
    # there sooner — but that model lands L−L_us months later. So China's
    # whole deliverable path lifts by `cn_gain` and shifts right by
    # `cn_extra`. Which way the crossing moves is the point of the control:
    # the lift is worth cn_gain / (China's ECI rate) of time, and beyond a
    # few months the extra wall clock outruns it. The organic sim is
    # untouched — the algorithmic channels don't speed up because a run is
    # longer — so the lift is applied by reading the same sampled paths
    # against a bar lowered by cn_gain.
    cn_gain = a_partial * float(np.log10(cn_run_mo / us_run_mo))
    cn_extra = (cn_run_mo - us_run_mo) * 30.44 / 365.25
    us_algo, _, _ = _cc_iso_compute_rate(cc_rows, 'United States of America')
    cn_algo, _, _ = _cc_iso_compute_rate(cc_rows, 'China')
    if us_algo is None or cn_algo is None:
        a_lo = a_mid = a_hi = b_algo
    else:
        a_lo, a_hi = min(us_algo, cn_algo), max(us_algo, cn_algo)
        a_mid = cn_algo
    # The China tab's channel sizes, so its rate fits China's observed slope
    # and distillation is sized as there; the measured bands are the fallback.
    ch = _cc_cn_channels(cc_rows, cn_fr, a_partial)
    if ch:
        a_lo, a_mid, a_hi = ch['algo']
        inno = ch['inno']
    # The US pace and hardware clock come from the sidebar-pooled US series
    # (capacity-online dates, run-length units) — the same roster the table
    # above races — falling back to the single-site country fit. σ-sampled,
    # so the pause date and bar carry the pace uncertainty.
    plan_end = today + timedelta(days=_DC_CTY_PLAN_HORIZON_DAYS)
    chk_pace = _cc_country_pace_check(today)
    us_fit, pooled = None, False
    if us_steps:
        us_fit = _dc_cty_fit(us_steps, since=_DC_DEFAULTS["dc_cty_since"],
                             t_end=plan_end)
        pooled = us_fit is not None
    if us_fit is None:
        us_fit = chk_pace.get(_DC_CTY_US)
    n_s = N_SAMPLES
    if us_fit is not None:
        g_s = np.maximum(
            np.random.normal(us_fit['g'], us_fit['sigma_g'], n_s), 0.05)
        # Scaled by the China tab's US calibration (observed slope / build-up
        # rate), so the climb fits the US frontier's history while the
        # networking selector still moves it.
        _, _g_lo, _g_hi = _cc_us_compute_band(
            today, datetime(2029, 12, 31),
            'train_flop_6mo' if run_days == _DAYS_6MO else 'train_flop',
            run_days)
        k_us = _cc_rate_calibration(
            us_fr, b_algo + a_partial * 0.5 * (_g_lo + _g_hi))
        us_rate = k_us * (b_algo + a_partial * us_fit['g'])
        us_rate_s = np.maximum(k_us * (b_algo + a_partial * g_s), 1.0)
    else:
        g_s = None
        us_rate = _cc_frontier_eci_slope(us_fr, datetime(2024, 1, 1)) or 15.0
        us_rate_s = np.full(n_s, us_rate)
    g_mid = 0.5 * (_CC_CN_COMPUTE_LO + _CC_CN_COMPUTE_HI)
    pace_lo, pace_hi, _obs = _cc_cn_pace_band(
        cn_fr, ch['obs'] if ch else a_mid + a_partial * g_mid)
    # The pause is the date the slider names, so every sample pauses
    # together and only the climb to it is uncertain — the frozen bar
    # carries the pace spread, the date does not.
    t_today = max((today - anchor_d).days, 0) / 365.25
    t_pause_s = np.full(n_s, max((pause_d - anchor_d).days, 0) / 365.25)
    t_pause_s = np.maximum(t_pause_s, t_today)
    # The plan's pacing windows, in years from China's anchor
    # and on the pause's clock.
    pace_wins = [(max((a - anchor_d).days / 365.25, t_today),
                  max((b - anchor_d).days / 365.25, t_today), p)
                 for a, b, p in _pc_pace_windows(today)]

    def _us_clock(t):
        return _pc_paced_clock(t, float(t_pause_s[0]) if pace_wins
                               else t_pause_s[:, None], pace, pace_wins)
    # The bar is the best model the US has *trained* by the pause — the
    # 1e28 flagship itself. The released frontier trails the trained one by
    # the US trained-to-release lag (sidebar), and the climb is measured
    # from us_best's own release date (the time grid is anchored on China's
    # last release, ~a month later — omitting that offset understated the
    # released level too). Per sample, so pace uncertainty widens both the
    # date and the bar.
    _us_dt = ((anchor_d - us_best[0]).days + us_lag_d) / 365.25
    _ship = us_lag_d / 365.25
    # China's sim runs on its release dates: a model released at t finished
    # training `_cn_ship` earlier, so it races (and distills from) the US as
    # of then. Every crossing is trained against trained.
    _cn_ship = cn_lag_d / 365.25
    # The US path is the Takeoff tab's: each sample follows one of its
    # scenarios' ECI paths (trained frontier, years from today), so
    # automated coding and RSI speed the US up exactly as they do there.
    # Without a Takeoff run, the compute-derived straight climb stands in.
    # Under an R&D compute cut or a ban on runaway RSI, `tk` is that run and
    # `tk_free` the one with neither, which the no-lever lines read.
    tk = tk_free = _pc_takeoff_us(today)
    _sched = _pc_cut_schedule(today, tk['day']) if tk is not None else None
    _slow = (_pc_slow_args(tk_free, _sched, review, limit, horizon, cap)
             if tk is not None else None)
    if _slow is not None:
        _c0 = min(([_tk_cut_start(_sched)] if _sched else [])
                  + [r[0] for r in _slow[2:] if r])
        tk = _pc_takeoff_us(today, *_slow)
        _eq = _pc_cut_equivalent(tk_free, tk, _c0)
        _m1 = np.median(tk['paths'], axis=0)
        with cut_box if cut_box is not None else st.container():
            if float(np.sum(_m1 - np.median(tk_free['paths'], axis=0)[:len(_m1)])) >= 0:
                st.caption("These changes do not slow the US, so no "
                           "pacing plan matches them.")
            elif _eq is None:
                st.caption("Too little of the run is left after the date to "
                           "fit a pacing plan to it.")
            else:
                _pc_cut_plan_note(_eq, bool(_cut_spans),
                                  review is not None or limit is not None or cap is not None)
    _t_day = ((tk['day'] if tk else today) - anchor_d).days / 365.25
    # Each sample follows one Takeoff scenario, cycling through those China's
    # takeoff pairs with (`_cn_tk_rows`), so every sample has a Chinese twin.
    _cn_rows = _cn_tk_rows(len(tk['paths'])) if tk else None
    _draw = _cn_rows[np.arange(n_s) % len(_cn_rows)] if tk else None

    _us_start = (np.random.uniform(-us_half, us_half, n_s)
                 if tk is None and us_half > 0 else np.zeros(n_s))

    def _us_trained_unpaced(t):
        """Trained US frontier at `t` (years from China's anchor), unpaced;
        `t` is (n_s, m)."""
        t = np.asarray(t, dtype=float)
        if tk is None:
            return (us_best[1] + _us_start[:, None]
                    + us_rate_s[:, None] * (t + _us_dt))
        return _pc_tk_interp(tk, _draw, t - _t_day)

    def _us_trained_free(t):
        """`_us_trained_unpaced` with no R&D compute cut either."""
        if tk is tk_free:
            return _us_trained_unpaced(t)
        return _pc_tk_interp(tk_free, _draw, np.asarray(t, dtype=float) - _t_day)

    # China's own takeoff (`_pc_cn_takeoff_paths`) gives it automated coding
    # and RSI at the ECI the US got them, from its own model; the channel
    # sim it replaces took no AI speed-up of its own.
    cn_speedup = None

    level_s = _us_trained_unpaced(_us_clock(t_pause_s[:, None]))[:, 0]
    lvl50 = float(np.median(level_s))
    # Best *queryable* model under the release freeze: the released frontier
    # as of the pause run's start — the freeze means nothing new ships while
    # the final run proceeds, so distillation dries at this level, about one
    # run's climb (plus the ship lag) below the bar.
    teacher_s = _us_trained_unpaced(_us_clock(
        np.maximum(t_pause_s - run_days / 365.25, 0.0)[:, None] - _ship))[:, 0]
    teach50 = float(np.median(teacher_s))

    def us_path(grid):
        t = np.broadcast_to(np.asarray(grid, dtype=float), (n_s, len(grid)))
        trained = _us_trained_unpaced(_us_clock(t))
        released = np.minimum(_us_trained_unpaced(_us_clock(t - _ship)), trained)
        return trained, released

    # Diffusion at year t is the methods that reached China over the
    # absorption window before it: each moment's US pace (a paced US makes
    # fewer new ones) times the share the leak lets through, averaged over
    # the window. One window for both, so a pause and a leak cut never
    # stack into a faster drop than either alone.
    _t_leak = (max((d_leak - anchor_d).days, 0) / 365.25 if stop_leak
               else np.inf)
    _leak_keep = 1.0 - leak_cut / 100.0
    _t_sec = max((d_sec - anchor_d).days, 0) / 365.25

    def _sec(t):
        return _pc_sec_keep(t, _t_sec, sec_sprint / 100.0, sec_halve)

    # With a Takeoff path the leak follows the US's own ECI/yr, AI speed-up
    # included, against the trend it was measured on (the path runs back at
    # that trend before today, so a window wholly in the past passes 1).
    _eci_memo = {}

    def _us_eci_cn(x):
        k = round(x * 12.0)
        if k not in _eci_memo:
            _eci_memo[k] = _us_trained_unpaced(_us_clock(
                np.full((n_s, 1), k / 12.0 - _cn_ship)))[:, 0] / tk['ppy']
        return _eci_memo[k]

    def _diff_flow(t):
        a = max(leak_absorb, 1.0 / 12.0)
        if tk is not None:
            e = np.linspace(t - a, t, max(int(round(a * 12)), 1) + 1)
            c = np.array([_us_eci_cn(x) for x in e])
            mid = 0.5 * (e[1:] + e[:-1])
            w = (np.where(mid >= _t_leak, _leak_keep, 1.0)
                 * (_sec(mid) if sec_leak else 1.0))
            return np.maximum(np.sum(np.diff(c, axis=0) * w[:, None], axis=0)
                              / a, 0.0)
        clk = lambda x: float(_pc_paced_clock(
            x - _cn_ship, float(t_pause_s[0]), pace, pace_wins))
        if not sec_leak:
            lo, cut = t - a, min(max(_t_leak, t - a), t)
            return ((clk(cut) - clk(lo))
                    + _leak_keep * (clk(t) - clk(cut))) / a
        # The schedule varies within the window: each month's leak passes
        # at that month's share.
        e = np.linspace(t - a, t, max(int(round(a * 12)), 1) + 1)
        c = np.array([clk(x) for x in e])
        mid = 0.5 * (e[1:] + e[:-1])
        w = np.where(mid >= _t_leak, _leak_keep, 1.0) * _sec(mid)
        return float(np.sum(np.diff(c) * w)) / a

    def us_path_cn(grid):
        """`us_path` as a China release at `grid` meets it: the US as of
        that model's training run finishing."""
        return us_path(np.asarray(grid, dtype=float) - _cn_ship)
    # Three-channel algorithmic engine: distillation decays with the gap,
    # diffusion over ~a year after the leak is cut (leaked stock absorbed),
    # innovation never. The checkboxes tighten two channels: distillation
    # cut at `d_dist` (not at the gap's close), and remote compute cut at
    # `d_remote` as a *level setback* — losing the sites abroad drops
    # China's largest run back to its biggest domestic cluster, so the
    # compute term contributes nothing until the domestic buildout regrows
    # the lost OOMs at its own catalogued pace, and runs at that pace
    # thereafter. A cut dated later costs *more* to regrow (the two paces
    # diverge until then) but leaves the band untouched until it bites, so
    # a later cut is never worse for China. The pace band above stays on
    # the default band on purpose — it is shared with the CC tab's
    # crossing, and a scenario toggle must not re-tune the reality-check
    # factor.
    # Theft. The US software share of its ECI growth is the algorithmic term
    # of its build-up rate; the compute gap is today's largest trainable runs,
    # US against all China can use, at the catch-up's exchange rate.
    _cap_now = caps_now or caps
    _us_c, _cn_c = (_cap_now.get(k) for k in (_DC_CTY_US, _DC_CTY_CN_ACCESS))
    theft_gap_oom = (float(np.log10(_us_c[1] / _cn_c[1]))
                     if _us_c and _cn_c and _cn_c[1] > 0 else 0.0)
    _theft_soft = _theft_wt = None
    _soft = np.clip(b_algo / np.maximum(b_algo + a_partial * g_s, 1e-9)
                    if g_s is not None else b_algo / max(us_rate, 1e-9),
                    0.0, 1.0)
    if theft_soft:
        _x = theft_share / 100.0
        _theft_soft = (max((d_theft - anchor_d).days, 0) / 365.25, _x,
                       a_partial * max(theft_gap_oom, 0.0),
                       a_partial * float(np.log10(1.0 + _x * (theft_realloc
                                                              - 1.0))),
                       _soft)
        if sec_leak:
            _theft_soft = _theft_soft + (_sec,)
    if theft_weights:
        _theft_wt = (max((d_wt - anchor_d).days, 0) / 365.25,
                     wt_mode == "Ongoing")
    g_lo_eff, g_hi_eff = _CC_CN_COMPUTE_LO, _CC_CN_COMPUTE_HI
    # The chip levers, as the compute-mix chart reads them; China's AI
    # speed-up runs on that compute, so it shrinks with it. The DUVi cuts go
    # year by year, so a cut that binds in the 2030s costs nothing sooner.
    _duv_path = _duv_cut_path(
        range(today.year, 2031), duv_ban,
        duv_decay / 100.0 if duv_service else 0.0, duv_growth,
        duv_wafer / 100.0)
    _mix = dict(smug_cut=cut_smuggling / 100.0, smug_start=d_smug,
                stop_legal=bool(stop_legal), legal_start=d_legal,
                remote_cut=d_remote if stop_remote else None,
                dom_cut=dom_slow_user / 100.0, dom_cut_path=_duv_path,
                hbm_cut=_PC_HBM_CUT if hbm_ctl else 0.0, hbm_start=d_hbm,
                **_grow)
    # Share of China's domestic compute growth the chip-supply levers remove,
    # year by year (t in years from China's anchor); the slider is constant.
    _sup = _cn_src_supply_cut(
        today, anchor_d,
        {k: v for k, v in _mix.items() if k not in ("remote_cut", "dom_cut")})

    def _regrow_end(t0, oom, g):
        """When a domestic buildout growing g x (1 - supply cut) OOM/yr has
        regrown `oom` (scalar or per run) from year `t0`."""
        ts = t0 + np.arange(1, 60 * 52 + 1) / 52.0
        lvl = np.cumsum([g * (1.0 - _sup(t)) / 52.0 for t in ts])
        return ts[np.minimum(np.searchsorted(lvl, np.asarray(oom)),
                             len(ts) - 1)]

    # The further-slowdown slider is constant; the supply levers enter the
    # sim as `_sup`, year by year.
    dom_keep = 1.0 - dom_slow_user / 100.0
    comp_dead, comp_slow, dlvl_oom = None, None, 0.0
    g_dom_lo = g_dom_hi = None       # domestic band, for the Assumes line
    comp_shadow = None               # domestic-only compute, for the breakdown
    t_cut_r = max((d_remote - anchor_d).days, 0) / 365.25
    chk_dom = chk_pace.get(_DC_CTY_CN_DOMESTIC)
    if chk_dom is not None:
        # The domestic-only counterfactual is computed whether or not the
        # checkbox is on: with it off it is the shadow the breakdown
        # subtracts to price China's access to compute abroad; with it on
        # it also sets the run's own band and setback.
        _ser = _dc_series_for_metric(datasets.dc_all(), 'train_flop')
        _cty = {dc['name']: _dc_site_country(dc) for dc in datasets.dc_all()}
        _grp = _dc_country_groups(_ser, _cty, 'abroad')

        def _cur_level(names, share=None):
            vals = [v for d, v, *_ in
                    _dc_country_steps(_ser, names, 'site', {}, share)
                    if d <= today and v > 0]
            return vals[-1] if vals else None

        # Each run draws how much of the Johor campus Chinese labs could use
        # as one run (_DC_CN_USABLE), so the remote-access setback carries
        # that uncertainty; the rest of the group is read as catalogued.
        _acc_names = _grp.get(_DC_CTY_CN_ACCESS, [])
        _rest = _cur_level([n for n in _acc_names if n not in _DC_CN_USABLE])
        acc = np.full(n_s, _rest or 0.0)
        for _site, _med in _DC_CN_USABLE.items():
            _raw = _cur_level([_site], share=1.0) if _site in _acc_names else None
            if _raw:
                _f = 1.0 / (1.0 + np.exp(-(np.log(_med / (1.0 - _med))
                                           + _DC_CN_USABLE_LOGIT_SD
                                           * np.random.normal(size=n_s))))
                acc = np.maximum(acc, _f * _raw)
        dom = _cur_level([n for n in _ser if _cty.get(n) == _DC_CTY_CN])
        g_dom = max(chk_dom['g'], 0.05)
        g_dom_hi = min(g_hi_eff, g_dom)
        g_dom_lo = min(g_lo_eff, g_dom_hi)
        if dom_keep < 1.0:
            # The domestic-growth lever. Compute growth is a rate in OOM/yr
            # and the run's band is the domestic buildout plus whatever
            # access abroad adds on top, so the cut comes off the *domestic
            # component* of both bands: the export-control band keeps the
            # abroad excess, while a run already confined to domestic
            # clusters takes the cut in full. Scaling the whole band
            # instead would charge the slowdown twice over for capacity
            # the policy doesn't touch.
            g_hi_eff = max(g_hi_eff - g_dom_hi * (1.0 - dom_keep), 0.0)
            g_lo_eff = max(g_lo_eff - g_dom_lo * (1.0 - dom_keep), 0.0)
            g_dom_hi *= dom_keep
            g_dom_lo *= dom_keep
            # Floored so the regrowth window below stays finite.
            g_dom = max(g_dom * dom_keep, 0.01)
        dlvl_today = (np.maximum(np.log10(np.maximum(acc, dom) / dom), 0.0)
                      if dom else np.zeros(n_s))
        comp_shadow = (a_partial * g_dom_hi,
                       (t_today, _regrow_end(t_today, dlvl_today, g_dom))
                       if dlvl_today.any() else None)
        # Drawn whether or not the box is ticked, so ticking it leaves the
        # other draws, and the pairing with an unticked run, unchanged.
        _dom_draw = a_partial * _pc_tri(g_dom_lo, g_dom_hi, n_s)
        if stop_remote:
            if t_cut_r <= t_today:
                # Bites now: the whole sim runs on the domestic band.
                g_lo_eff, g_hi_eff = g_dom_lo, g_dom_hi
            else:
                # Export-control band until the cut, domestic band after.
                comp_slow = (t_cut_r, _dom_draw)
            if dlvl_today.any():
                # The setback is the gap at the cut date: today's gap,
                # widened by how far the two paces diverge before it bites.
                dlvl_oom = np.maximum(dlvl_today + (g_mid - g_dom)
                                      * max(t_cut_r - t_today, 0.0), 0.0)
                comp_dead = (max(t_cut_r, t_today),
                             _regrow_end(max(t_cut_r, t_today), dlvl_oom,
                                         g_dom))
    elif dom_keep < 1.0:
        # No catalogued domestic pace to decompose the band against, so the
        # whole band takes the cut — the conservative reading of the lever.
        g_lo_eff, g_hi_eff = g_lo_eff * dom_keep, g_hi_eff * dom_keep
    pure = ch['pure'] if ch else _cc_pure_innovation_band(cc_rows)
    # The leak's share of US software progress, for the leak slider's help
    # (drawn above, so it reads this a rerun late).
    if pure:
        _cal = _cn_tk_calibration(_eci_mtime(), _cn_src_mtime(), payoff_label)
        _hist = _tk_hist_compute(today)
        st.session_state["_pc_leak_share"] = (
            _cn_tk_leak(_cal, _hist)[0] if _cal is not None and _hist is not None
            else float((0.5 * (inno[0] + inno[1]) - 0.5 * (pure[0] + pure[1]))
                       / max(float(np.median(_soft * us_rate_s)), 1e-9)))
    # The US level the distillation gap sees is the trend's value at China's
    # anchor date, not the US's later best (the bar's climb already counts
    # from us_best's own date via _us_dt).
    us_anchor_cn = us_best[1] - us_rate * (us_best[0] - anchor_d).days / 365.25
    # ECI/yr of domestic compute growth the supply cut applies to.
    _g_dom_ref = (0.5 * (g_dom_lo + g_dom_hi) if g_dom_hi is not None
                  else 0.5 * (g_lo_eff + g_hi_eff))
    _sp_power = float(st.session_state.get("tk_parallelization",
                                           _TK_R_REF_PARALLEL))
    _cn_sp_scale = (_cn_src_compute_ratio(today, anchor_d, _mix, _sp_power)
                    if cn_speedup is not None else None)
    kw = dict(us_anchor=us_anchor_cn, us_rate=us_rate_s, us_pause_level=level_s,
              a_partial=a_partial, g_lo=g_lo_eff,
              g_hi=g_hi_eff, algo_lo=a_lo, algo_mid=a_mid,
              algo_hi=a_hi, pace_lo=pace_lo, pace_hi=pace_hi,
              n=n_s, comp_dead=comp_dead,
              comp_slow=comp_slow,
              t_dist_stop=(max((d_dist - anchor_d).days, 0) / 365.25
                           if stop_dist else None),
              dist_keep=dist_keep if stop_dist else 0.0,
              dist_teacher=teacher_s if withhold else None,
              # Release-step scatter, as on the China tab's catch-up panel.
              us_path=us_path_cn, speedup=cn_speedup,
              speedup_follow=(0.0, 0.0),
              speedup_scale=_cn_sp_scale, diff_flow=_diff_flow,
              dist_sched=_sec if sec_dist else None,
              theft_soft=_theft_soft, theft_weights=_theft_wt,
              comp_cut=(lambda t: a_partial * _g_dom_ref * _sup(t)),
              level_sd=_cc_frontier_level_sd(cn_fr), anchor_spread=cn_half,
              level_ramp_yrs=(_cc_release_gap_days(
                  cn_fr, since=today - timedelta(days=730)) or 47.5) / 365.25,
              **({'pure_lo': pure[0], 'pure_hi': pure[1]} if pure else {}))
    if horizon is not None:
        # Search only as far as the sidebar's projection range, keeping at
        # least a year of grid so a near-term horizon still draws.
        kw['horizon_yrs'] = max((horizon - anchor_d).days / 365.25, 1.0)
    # China's path is China's takeoff, under these levers, beside each US
    # scenario; without a Takeoff run, the channel sim stands in.
    _pc_loading(1)
    _cnp = None if tk is None else _pc_cn_takeoff_paths(
            today, tk, n_s=n_s, draw=np.arange(n_s) % len(_cn_rows), t_day=_t_day,
            cn_ship=_cn_ship,
            anchor_eci=anchor_eci, cn_fr=cn_fr, a_partial=a_partial,
            payoff=payoff_label, horizon_yrs=kw.get('horizon_yrs', 12.0),
            us_path_cn=us_path_cn,
            clock=(None if pace >= 1 and not pace_wins else
                   (lambda u: _pc_paced_clock(
                       u + _t_day, float(t_pause_s[0]) if pace_wins
                       else t_pause_s[:u.shape[0], None], pace, pace_wins) - _t_day)),
            teacher_cap=teacher_s if withhold else None,
            dist=(max((d_dist - anchor_d).days, 0) / 365.25, dist_keep) if stop_dist else None,
            sec=_sec, sec_dist=sec_dist, sec_leak=sec_leak,
            leak=(_t_leak, _leak_keep), leak_absorb=leak_absorb,
            theft_soft=_theft_soft, theft_weights=_theft_wt,
            band=(g_lo_eff, g_hi_eff), comp_slow=comp_slow, comp_dead=comp_dead,
            supply=(_g_dom_ref, _sup), mix=_mix, anchor_d=anchor_d,
            comp_shadow=comp_shadow, level_sd=kw['level_sd'],
            ramp=kw['level_ramp_yrs'])
    if _cnp is not None:
        years, grid_yrs, traj, traj_free, chan = _cnp
    else:
        chan = {}
        _rng0 = np.random.get_state()
        years, grid_yrs, traj = _cc_cn_crossing_sim(
            anchor_eci, level_s, inno_lo=inno[0], inno_hi=inno[1],
            channels=chan, comp_shadow=comp_shadow, **kw)
        # The dashed "China if the US kept going" line: the same sim from the
        # same draws, with the US unpaced and every lever off, so at defaults it
        # is the projection and any gap is what the settings did.
        _rng1 = np.random.get_state()
        np.random.set_state(_rng0)

        def _diff_free(t):
            # The leak with the US unpaced and uncut: its own pace, no lever.
            if tk is None:
                return 1.0
            a = max(leak_absorb, 1.0 / 12.0)
            x = np.array([[t - a - _cn_ship, t - _cn_ship]])
            v = _us_trained_free(np.broadcast_to(x, (n_s, 2)))
            return np.maximum((v[:, 1] - v[:, 0]) / (a * tk['ppy']), 0.0)

        def _us_path_free(grid):
            t = np.broadcast_to(np.asarray(grid, dtype=float) - _cn_ship,
                                (n_s, len(grid)))
            trained = _us_trained_free(t)
            return trained, np.minimum(_us_trained_free(t - _ship), trained)
        _, _, traj_free = _cc_cn_crossing_sim(
            anchor_eci, level_s, inno_lo=inno[0], inno_hi=inno[1],
            **{**kw, 'us_path': _us_path_free,
               'g_lo': _CC_CN_COMPUTE_LO, 'g_hi': _CC_CN_COMPUTE_HI,
               'comp_dead': None, 'comp_slow': None, 't_pause': None,
               't_dist_stop': None, 'dist_teacher': None,
               'speedup_scale': None, 'comp_cut': None, 'diff_flow': _diff_free,
               'dist_sched': None, 'theft_soft': None, 'theft_weights': None})
        np.random.set_state(_rng1)
    # The run-length trade-off, read off the *same* sampled paths so the
    # comparison is paired (no MC noise between the two answers): the bar
    # drops by cn_gain, then the extra wall clock is added back. The organic
    # paths are kept for the breakdown, whose channels accumulated on them.
    years_base, traj0, grid0, target0 = years, traj, grid_yrs, level_s
    if cn_run_mo != us_run_mo:
        # China's model lands cn_extra later and cn_gain higher, so its path
        # at s meets the US bar at s + cn_extra.
        target0 = level_s - cn_gain
        years = _pc_cross_years(
            traj, grid_yrs, us_path_cn(grid_yrs + cn_extra)[0] - cn_gain) + cn_extra
        traj = traj + cn_gain
        grid_yrs = grid_yrs + cn_extra
    # ── State of play at pause start: what each side has when the music
    # stops, handed to the caller via `state_out`. Compute comes from the
    # threshold race's own projection (so the two sections cannot disagree),
    # capability from the same sampled ECI paths the chart draws, and the
    # METR horizon from the ECI->METR bridge the ECI tabs use. ──
    cn_pause_s = _pc_at_years(traj0, grid0, t_pause_s)

    def _state_row(label, eci_s, behind=None):
        e10, e50, e90 = (float(np.nanpercentile(eci_s, q))
                         for q in (10, 50, 90))
        c = caps.get(label)
        return {
            ("At pause start" if pace <= 0 and not pace_wins
             else "Today" if _no_pace
             else f"At the {_lever}" if pace >= 1 and not pace_wins
             else "At pacing start"): label,
            "Largest trainable run (capacity)": (
                f"{_log_op(c[1])} log OP ({_log_op(c[0])}–{_log_op(c[2])})"
                if c else "—"),
            "Frontier ECI": f"~{e50:.0f} ({e10:.0f}–{e90:.0f})",
            "METR horizon (p50, work time: 1 week = 40 h)": _pc_fmt_horizon(
                _eci_to_metr_p50_min(e50)[0] / 60),
            "METR horizon (p80)": _pc_fmt_horizon(
                _eci_to_metr_p80_min(e50)[0] / 60),
            "Behind the US": ("—" if behind is None
                              else f"~{_pc_span(behind, 0)}"
                              if np.isfinite(behind)
                              else "—"),
        }

    def _us_date_at(score):
        """When the US line on the chart below reaches `score`: the recorded
        frontier where it covers the score, this panel's own climb beyond
        it. Read off the same line the chart draws (releases at their
        training date, internal models under `pc_internal`), so "months
        behind" and the picture agree."""
        pts = sorted([(d - timedelta(days=us_lag_d), sc) for d, sc, _n in us_fr]
                     + _pc_internal_pts())
        pts = [p for i, p in enumerate(pts) if all(p[1] > q[1] for q in pts[:i])]
        if score <= pts[-1][1]:
            return _ecg_frontier_date_at_score(pts, score)
        if tk is not None:
            # The released US frontier's median Takeoff path.
            med = np.median(tk['paths'], axis=0)
            k = int(np.argmax(med >= score))
            if med[k] >= score:
                return tk['day'] + timedelta(days=float(tk['years'][k]) * 365.25)
        return us_best[0] + timedelta(days=(score - us_best[1])
                                      / max(us_rate, 1e-6) * 365.25)

    def _behind_us(eci_s):
        _at = _us_date_at(float(np.nanmedian(eci_s)))
        return ((pause_d - _at).days / 30.44 if _at is not None
                else float('nan'))

    state_rows = [_state_row(_DC_CTY_US, level_s),
                  _state_row(_DC_CTY_CN_ACCESS, cn_pause_s,
                             _behind_us(cn_pause_s))]
    # Domestic-only China is the same sampled paths with the compute the
    # sites abroad bought subtracted — the shadow term the breakdown below
    # prices — so the two Chinese rows can never disagree with each other.
    # Before today plus the ship lag the compute channel runs back negative,
    # so the abroad part is floored at 0 rather than added back.
    if 'compute_domestic' in chan:
        dom_pause_s = _pc_at_years(
            traj0 - np.maximum(chan['compute'] - chan['compute_domestic'], 0.0),
            grid0, t_pause_s)
        state_rows.append(_state_row(_DC_CTY_CN_DOMESTIC, dom_pause_s,
                                     _behind_us(dom_pause_s)))
    if state_out is not None:
        state_out[:] = state_rows

    yr_ok = years[np.isfinite(years)]
    # Under light pacing China may never catch the US inside the window:
    # the cards and the breakdown then give way to a note, the chart stays.
    # Percentiles over every sample, a never-crossed one counting as past
    # the window, so a moving bar that some samples never catch does not
    # bias the dates early; the cards need half the samples to cross.
    share_x = len(yr_ok) / len(years)
    crossed = share_x > 0.5 and len(yr_ok) >= 100
    yr_all = np.where(np.isfinite(years), years, np.inf)

    def _pdate(q):
        y = float(np.percentile(yr_all, q))
        return anchor_d + timedelta(days=y * 365.25) if np.isfinite(y) else None
    # A pause is for good only when no window restarts the US.
    _paused = pace <= 0 and not pace_wins
    _bar = "the paused US frontier" if _paused else "the paced US frontier"
    _start = "pause" if _paused else "pacing"
    _yr_end = horizon.year if horizon is not None else _PC_HORIZON.year
    v10 = v50 = v90 = None
    s50 = None
    _mo = run_days // 30
    _clock = {
        "Data center construction":
            f"Dates are training-run starts (cluster online); a {_mo}-month "
            "run finishes that much later.",
        "Training run finished":
            "Dates are training-run finishes.",
        "Model release":
            f"Dates are model releases: the US {us_lag_d:.0f} days after a run "
            f"finishes, China {cn_lag_d:.0f}, so China's dates sit "
            f"{us_lag_d - cn_lag_d:.0f} days nearer the US's than on trained "
            "models.",
    }[timing_label] + (" The crossing compares trained models (the trained-to-"
                       "release lags are in the sidebar), and the time to "
                       "surpass is trained against trained on every setting.")
    if _cnp is not None:
        _clock += _PC_SCALE_SENS
    # How the two paths are built, on the months card's hover.
    _method = (
        ("The US follows the Takeoff tab's scenarios, one ECI path per sample, "
         "run at the paced share of its speed from the pacing date, so "
         "automated coding and RSI speed it up as they do there; the bar is "
         f"the trained model, {us_lag_d:.0f} days ahead of the released "
         "frontier. "
         if tk else
         f"The US climbs ~{us_rate:.0f} ECI/yr, from its compute growth. ")
        + ("China runs the Takeoff tab's model too, scenario by scenario beside "
           "the US's (Takeoff, section 5): its own research and compute, sped up "
           "by its own AI as it reaches the ECI where the US automated coding and "
           "research, plus distillation of US models and US software leaking or "
           "stolen, each closing on the gap and cut as set in the sidebar."
           if _cnp is not None else
           "China runs on its own innovation "
           + (f"({pure[0]:.0f}\u2013{pure[1]:.0f} ECI/yr)" if pure else
              f"({inno[0]:.0f}\u2013{inno[1]:.0f} ECI/yr)")
           + " plus compute, with diffusion and distillation fading as set in "
             "the sidebar."))
    _unpaced = pace >= 1 and not pace_wins
    _card1 = ("China reaches paused US frontier" if _paused
              else f"China catches the US ({_lever})" if _unpaced and _lever
              else "China catches the US (no pacing)" if _unpaced
              else "China catches the paced US")
    # The pacing settings ride the first card's hover, ahead of its clock.
    _setup = ((f"The US pauses in {d_pause_v:%b %Y} at ECI ~{lvl50:.0f}"
               if _paused else
               f"The US runs at {pace:.0%} of its pace from {d_pause_v:%b %Y}, "
               f"at ECI ~{lvl50:.0f} then" if not pace_wins else
               f"The US runs on {len(pace_wins)} pacing phase"
               + ("s" if len(pace_wins) > 1 else "")
               + f" from {d_pause_v:%b %Y}, at ECI ~{lvl50:.0f} then")
              + ". ")
    st.session_state.pop("_pc_surpass_mo", None)
    _ahead = 0.0
    if crossed:
        d10, d50, d90 = (_pdate(q) for q in (10, 50, 90))
        # Milestone offsets came from the top of the function; the pause is
        # naturally a run-finished date and China's ECI data are release
        # dates, so both display at the sidebar's milestone. On the release
        # clock each side adds its own lag, so the calendar gap there is
        # shorter than the trained gap the second card quotes.
        v10, v50 = d10 + off_cn, d50 + off_cn
        v90 = d90 + off_cn if d90 is not None else None
        # Months from the pause to the crossing, trained against trained
        # whatever the sidebar's clock, matched per sample so both
        # uncertainties propagate: China's release lag nets out.
        _floor = np.maximum(t_pause_s * 365.25, (today - anchor_d).days)
        _delta_mo = ((yr_all * 365.25 - _floor) - cn_lag_d) / 30.44
        # A sample already level before the pacing starts has nothing left to
        # surpass: 0, not a negative span.
        _ahead = float(np.mean(_delta_mo <= 0))
        _delta_mo = np.maximum(_delta_mo, 0.0)
        s10, s50, s90 = (float(np.percentile(_delta_mo, p))
                         for p in (10, 50, 90))
        # Unrounded, for tests: the card reads to a tenth of a year.
        st.session_state["_pc_surpass_mo"] = s50
        _past = f"past {_yr_end}"
        # Drawn under the milestone table, above *Why this US-China gap?*.
        _cards = [
            (_card1, f"{v50:%b %Y}",
             f"{v10:%b %Y} – {f'{v90:%b %Y}' if v90 else _past} (80%)",
             _setup + _clock),
            ("Time for China to surpass", f"~{_pc_span(s50)}",
             f"{_pc_span(s10)} – "
             + (_pc_span(s90) if np.isfinite(s90) else _past) + " (80%)",
             _method)]
        if _ahead >= 0.5:
            # China's trained frontier is already level with the US's when the
            # pacing starts (stolen weights, a late pause):
            # say so rather than date a catch-up that does not happen.
            _cards = [
                (_card1, f"Before the {_start}",
                 f"{_ahead:.0%} of samples level by the {_start}",
                 _setup + "China's trained frontier is already level with the US's "
                 f"by the {_start} in most samples, so there is no catch-up to date: "
                 "check China's level today under Takeoff's *China's takeoff* "
                 "settings. " + _clock),
                ("Time for China to surpass", "Already level",
                 f"{_ahead:.0%} of samples", _method)]
    else:
        # Under half the samples cross inside the window: say so in the
        # cards themselves.
        _left = max((datetime(_yr_end, 12, 31) - max(pause_d, today)).days
                    / 30.44, 0.0)
        _cards = [
            (_card1, f"After {_yr_end}", f"{share_x:.0%} of samples by {_yr_end}",
             _setup + f"Fewer than half the samples see China reach {_bar} "
             f"by the end of {_yr_end}. " + _clock),
            ("Time for China to surpass", f"> {_pc_span(_left, 0)}",
             "widen Project through" if _unpaced
             else "pace the US harder or widen Project through", _method)]
        if _left <= 0:
            # The pacing starts after the projection ends: nothing to time.
            _cards[1] = ("Time for China to surpass", f"{_start.title()} after {_yr_end}",
                         "move the date earlier or widen Project through", _method)
    _run_note = None
    if crossed and cn_run_mo != us_run_mo:
        _both = np.isfinite(years) & np.isfinite(years_base)
        _net = float(np.median((years - years_base)[_both])) * 12 \
            if _both.any() else 0.0
        _xtra = cn_run_mo - us_run_mo
        _mos = f"{_xtra} month" + ("s" if _xtra != 1 else "")
        _run_note = (
            f"<b>{cn_run_mo}-month Chinese run</b> (<i>Advanced</i>): "
            f"\u00d7{cn_run_mo / us_run_mo:.1f} the compute in one model against "
            f"{_mos} of extra training, for a net "
            f"<b>{_pc_span(abs(_net))} {'later' if _net > 0 else 'earlier'}</b> than "
            f"matching the bar's {us_run_mo} months.",
            ("the compute in one model", f"Worth +{cn_gain:.1f} ECI, or "
                                         f"{_xtra - _net:.1f} months of China's "
                                         "climb."),
            (f"{_mos} of extra training", "On the chart China's fan therefore starts "
                                          "that much after its last actual model, "
                                          "and that much higher."))

    # Each lever's state in words, for the "these settings" hover.
    _when_r = "today" if d_remote <= today else f"{d_remote:%b %Y}"
    _dom_hi = g_hi_eff if g_dom_hi is None else g_dom_hi
    _dom_lo = g_lo_eff if g_dom_hi is None else g_dom_lo
    _slow = (f"; domestic buildout slowed {dom_slow_pct}%"
             + (f" ({_supply_txt})" if _supply else "")
             if dom_slow_pct or _supply else "")
    # Median setback, for the words: each run draws its own.
    _cd_med = (None if comp_dead is None else
               (comp_dead[0], float(np.median(comp_dead[1]))))
    _dl_med = float(np.median(dlvl_oom))
    if comp_dead is not None:
        _asm_comp = (f"Compute: from {_when_r}, falls back ~{_dl_med:.1f} OOM "
                     "(median; it depends on how much of the Johor campus "
                     "China could use) to the largest domestic cluster, "
                     f"~{_cd_med[1] - _cd_med[0]:.1f} yr to regrow at "
                     f"\u00d7{10 ** _dom_hi:.1f}/yr (checkbox{_slow}).")
    elif stop_remote:
        _asm_comp = (f"Compute: domestic pace only from {_when_r}, "
                     f"\u00d7{10 ** _dom_lo:.1f}\u2013{10 ** _dom_hi:.1f}/yr "
                     f"(checkbox{_slow}).")
    else:
        _asm_comp = (f"Compute: keeps growing \u00d7{10 ** g_lo_eff:.1f}\u2013"
                     f"{10 ** g_hi_eff:.1f}/yr (export-control band{_slow}).")
    if stop_dist:
        _dcut = (f" by {dist_cut}% of harvested data, keeping "
                 f"{dist_keep:.0%} of the channel" if dist_keep else "")
        _asm_dist = (f"Distillation: cut today{_dcut} (checkbox)."
                     if d_dist <= today
                     else f"Distillation: cut {d_dist:%b %Y}{_dcut} (checkbox); "
                          "the gap-decay law until then.")
    elif withhold:
        _asm_dist = ("Distillation: release freeze from pause-run start "
                     "(checkbox): the teacher is the last pre-freeze release "
                     f"(ECI ~{teach50:.0f}), so it dries up well below the bar.")
    else:
        _asm_dist = ("Distillation: the paused frontier itself stays "
                     "queryable, fading only as China closes the gap.")
    if sec_sched:
        _sec_what = {"Distillation only": "distillation",
                     "US software only": "US software reaching China"}.get(
                         sec_on, "distillation and US software reaching "
                                 "China")
        _asm_dist += (f" Defenses tighten from "
                      + ("today" if d_sec <= today else f"{d_sec:%b %Y}")
                      + f": a six-month sprint removes {sec_sprint}% of "
                      f"{_sec_what}, then what is left halves every "
                      f"{sec_halve:g} yr (checkbox).")

    # ── The race, in ECI: US climbs to the bar and freezes; China's fan
    # catches up and crosses. The whole chart rides the sidebar milestone:
    # every date (actual points included) carries its side's lockstep
    # offset, so the diamond, the window and the metric cards agree. ──
    # The x-axis ends at the sidebar's projection range (as on every other
    # tab), falling back to just past the 90th-percentile crossing.
    x_end = (horizon if horizon is not None
             else (v90 or today + timedelta(days=5 * 365)) + timedelta(days=150))
    grid_d = [anchor_d + off_cn + timedelta(days=y * 365.25)
              for y in grid_yrs]
    keep = [i for i, d in enumerate(grid_d) if d <= x_end]
    # A dot's tooltip: name and ECI, then the release date when the dot sits
    # off it (dated at training).
    _hover = (lambda d, s, n: f"<b>{pretty(n)}</b> \u00b7 ECI {s:.0f}"
              + (f"<br>released {d:%b %Y}" if off_cn.days else ""))
    # The US bar at each sample's crossing (it moves unless paused).
    us_tr_grid = us_path(grid_yrs)[0]
    # Per sample, the years (from China's anchor; inf = never in the window)
    # each side reaches each milestone, both on trained models. The US takes
    # its Takeoff scenario's own date, run through the pacing clock, so
    # unpaced it is Takeoff's date exactly (`test_unpaced_us_milestones_match_takeoff`);
    # re-finding the level would land early wherever ECI is flat before it.
    # China first reaches the ECI that scenario had there, on its
    # release-dated path (its marks and dates come back by its lag); for
    # ultraintelligence that is the Takeoff tab's threshold (`tk_ultra_eci`).
    # {name: (level per sample, US years, China years)}.
    ms_levels = {}
    if tk is not None:
        ms_levels["automated coder"] = tk["coder"][_draw]
        ms_levels["RSI"] = tk["rsi"][_draw]
    ms_levels["ultraintelligence"] = np.full(n_s, tk["ultra"] if tk is not None
                                             else _tk_ultra_eci())
    ms_years = {}
    _g0 = grid_yrs - grid_yrs[0]
    # Years of Takeoff progress each sample's paced US has made at each grid
    # point: a Takeoff date is reached where this first passes it.
    _us_prog = (_us_clock(np.broadcast_to(grid_yrs, (n_s, len(grid_yrs)))) - _t_day
                if tk is not None else None)
    for _ms_name, _lvl in ms_levels.items():
        _l = np.nan_to_num(_lvl, nan=np.inf)
        _yc = np.nan_to_num(_pc_cross_years(traj, _g0, _l) + grid_yrs[0], nan=np.inf)
        if tk is not None:
            _w = np.nan_to_num(np.asarray(tk["when"][_ms_name], float)[_draw], nan=np.inf)
            _yu = _pc_cross_years(_us_prog, _g0, _w) + grid_yrs[0]
        else:
            _yu = _pc_cross_years(us_tr_grid, _g0, _l) + grid_yrs[0]
        ms_years[_ms_name] = (_lvl, np.nan_to_num(_yu, nan=np.inf), _yc)
    # Medians for the chart's marks (coder and RSI only).
    us_ms, cn_ms = {}, {}
    for _ms_name in _PC_MS_SYMBOL:
        if _ms_name not in ms_years:
            continue
        _lvl, _yu, _yc = ms_years[_ms_name]
        for _out, _y in ((us_ms, _yu), (cn_ms, _yc)):
            _ym = float(np.percentile(_y, 50))
            if np.isfinite(_ym):
                _out[_ms_name] = (_ym, float(np.nanmedian(_lvl)))
    us_cross_s = _pc_at_years(us_tr_grid, grid_yrs - grid_yrs[0],
                              years - grid_yrs[0] - _cn_ship)
    cross50 = (float(np.nanmedian(us_cross_s)) if crossed else lvl50)

    fig = go.Figure()
    _dc_add_projection_band(fig, today + off_cn, x_end, label=_CC_PROJECTED)
    # US: actual frontier, then the climb to the bar, flat once it pauses.
    # Releases sit at their training date (off_us_rel); internal models, dated
    # at first internal use, are trained events (off_us). Running max only.
    _us_pts = sorted(
        [(d + off_us_rel, s, _hover(d, s, n)) for d, s, n in us_fr]
        + [(d + off_us, s, f"<b>{n}</b> \u00b7 ECI {s:.0f}<br>internal use {d:%b %Y}")
           for d, s, n in _pc_internal_pts(names=True)])
    _us_act = [p for i, p in enumerate(_us_pts)
               if all(p[1] > q[1] for q in _us_pts[:i])]
    fig.add_trace(go.Scatter(
        x=[x for x, s, h in _us_act], y=[s for x, s, h in _us_act],
        mode='lines+markers', line=dict(color='#1F77B4', width=1.5),
        marker=dict(size=4, color='#1F77B4', line=dict(color='white', width=0.5)),
        text=[h for x, s, h in _us_act],
        hoverinfo='text', name='US (actual)'))
    # One dashed projection in two pieces, the climb to the pacing date and
    # the path from it, both medians of the per-sample bar China is crossed
    # against, dated as the pause is, monthly so a hover answers anywhere.
    # The no-pacing counterfactual is dotted, drawn only where pacing bites.
    # The sim's months start at China's anchor (`t0_us`); the climb is drawn
    # from the last US release to them, so it joins the actual line.
    t0_us = max(us_best[0] + off_us_rel, anchor_d + off_us)
    _us_last = _us_act[-1][:2]
    _tp50 = float(np.median(t_pause_s))

    def _date_of(t):
        return d_pause_v + timedelta(days=(t - _tp50) * 365.25)

    _ck = [i for i, t in enumerate(grid_yrs)
           if t < _tp50 and _date_of(t) > t0_us]
    if d_pause_v > t0_us:
        _cx = ([_us_last[0]] + [_date_of(grid_yrs[i]) for i in _ck]
               + [d_pause_v])
        _cy = ([_us_last[1]] + [float(np.median(us_tr_grid[:, i])) for i in _ck]
               + [lvl50])
        fig.add_trace(go.Scatter(
            x=_cx, y=_cy, mode='lines',
            line=dict(color='#1450A3', width=2.5, dash='dash'),
            name='US, projected', legendgroup='us_proj', showlegend=False,
            hoverinfo='skip'))
    # The US's own spread, 10th-90th percentile, from today on.
    _bk = [i for i, t in enumerate(grid_yrs)
           if _date_of(t) >= today + off_us and _date_of(t) <= x_end]
    if tk and len(_bk) > 1:
        _bx = [_date_of(grid_yrs[i]) for i in _bk]
        _blo = [float(np.percentile(us_tr_grid[:, i], 10)) for i in _bk]
        _bhi = [float(np.percentile(us_tr_grid[:, i], 90)) for i in _bk]
        fig.add_trace(go.Scatter(
            x=_bx + _bx[::-1], y=_bhi + _blo[::-1], mode='lines',
            fill='toself', fillcolor='rgba(31,119,180,0.10)',
            line=dict(width=0), hoverinfo='skip', name='US, 80% range'))
    if _paused:
        fig.add_trace(go.Scatter(
            x=[max(d_pause_v, t0_us), x_end], y=[lvl50, lvl50], mode='lines',
            line=dict(color='#1450A3', width=2.5, dash='dash'),
            name='US, projected', legendgroup='us_proj', hoverinfo='skip'))
    else:
        # The paced bar, monthly from the pacing date: the median of the
        # same per-sample paths China is crossed against.
        _pk = [i for i, t in enumerate(grid_yrs)
               if t >= _tp50 and d_pause_v + timedelta(
                   days=(t - _tp50) * 365.25) <= x_end]
        _px = [d_pause_v + timedelta(days=(grid_yrs[i] - _tp50) * 365.25)
               for i in _pk]
        _py = [float(np.median(us_tr_grid[:, i])) for i in _pk]
        fig.add_trace(go.Scatter(
            x=_px, y=_py, mode='lines',
            line=dict(color='#1450A3', width=2.5, dash='dash'),
            name='US, projected', legendgroup='us_proj', hoverinfo='skip'))
    # Where the US would be with no pacing, dotted like China's no-levers
    # line, from the first change in its pace.
    _chg = _pc_pace_changes(pause_d, pace, _pc_pace_windows(today))
    _lever_or = _lever and _lever.replace(" and ", " or ")
    _free_name = ('US, no pacing' if _lever is None else f'US, no {_lever_or}'
                  if not _chg else f'US, no pacing or {_lever_or}')
    if _chg or _lever:
        _d0 = min([d for d, _ in _chg[:1]] + [d for d, _ in _cut_rules]
                  + ([review[0]] if review else [])
                  + ([limit[0]] if limit else []) + ([cap[0]] if cap else [])) + off_us
        _uk = [i for i, t in enumerate(grid_yrs)
               if _d0 <= _date_of(t) <= x_end]
        if len(_uk) > 1:
            _un = np.median(_us_trained_free(np.broadcast_to(
                grid_yrs[_uk], (n_s, len(_uk)))), axis=0)
            _ux = [_date_of(grid_yrs[i]) for i in _uk]
            fig.add_trace(go.Scatter(
                x=_ux, y=[float(v) for v in _un], mode='lines',
                line=dict(color='#1F77B4', width=2, dash='dot'),
                name=_free_name, hoverinfo='skip'))
    # Every change in the US pace, a thin purple rule labelled with the
    # pace from there on at the foot of the plot; a label steps up a row
    # when it would run into an earlier one.
    _span = max((x_end - datetime(2024, 1, 1)).days, 1)
    _row_end = []
    _rules = [(_d, _pc_pace_rule_label(_p)) for _d, _p in _chg]
    _rules += _cut_rules
    for _d, _txt in sorted(_rules, key=lambda r: r[0]):
        _d = _d + off_us
        if not today + off_cn <= _d <= x_end:
            continue
        _txt = " " + _txt
        _row = next((r for r, e in enumerate(_row_end) if e < _d),
                    len(_row_end))
        _end = _d + timedelta(days=_span * (len(_txt) + 1) / 150)
        _row_end[_row:_row + 1] = [_end]
        fig.add_vline(x=_d, line=dict(color=_PC_PACE_COLOR, width=1))
        fig.add_annotation(x=_d, y=0.01 + 0.06 * _row, yref='paper',
                           yanchor='bottom', xanchor='left', showarrow=False,
                           bgcolor='rgba(255,255,255,0.8)',
                           text=_txt,
                           font=dict(size=11, color=_PC_PACE_COLOR))
    # The US's automated coder and RSI, then China's: the median date at
    # the median level, which both sides share, so a milestone's two marks
    # sit level (the median line at the median date strays a few points,
    # `test_milestone_marks_sit_at_the_shared_level`). Marks carry no
    # on-chart text, which collided wherever the two sides' milestones
    # bunch up: the hover and the table under the chart say it.
    for _ms_name, (_ms_t, _ms_e) in us_ms.items():
        _d = _date_of(_ms_t)
        if _d > x_end:
            continue
        fig.add_trace(go.Scatter(
            x=[_d], y=[_ms_e], mode='markers',
            marker=dict(symbol=_PC_MS_SYMBOL[_ms_name], size=13,
                        color='#1F77B4', line=dict(color='white', width=1)),
            showlegend=False,
            hovertemplate=(f"<b>US {_ms_name}</b><br>%{{x|%b %Y}} (median)"
                           f"<br>at ECI ~{_ms_e:.0f}, from the Takeoff tab"
                           "<extra></extra>")))
    for _ms_name, (_ms_t, _ms_e) in cn_ms.items():
        _d = anchor_d + off_cn + timedelta(days=_ms_t * 365.25)
        if _d > x_end:
            continue
        fig.add_trace(go.Scatter(
            x=[_d], y=[_ms_e], mode='markers',
            marker=dict(symbol=_PC_MS_SYMBOL[_ms_name], size=13,
                        color='#D62728', line=dict(color='white', width=1)),
            showlegend=False,
            hovertemplate=(f"<b>China {_ms_name}</b><br>%{{x|%b %Y}} (median)"
                           f"<br>at ECI ~{_ms_e:.0f}, the level the US got it at"
                           "<extra></extra>")))
    # One legend key per mark shape, in grey since colour gives the country.
    for _ms_name in [k for k in _PC_MS_SYMBOL if k in us_ms or k in cn_ms]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers', name=_ms_name,
            marker=dict(symbol=_PC_MS_SYMBOL[_ms_name], size=11,
                        color='#888888'), hoverinfo='skip'))
    # China: actual frontier, then the sim's fan.
    fig.add_trace(go.Scatter(
        x=[d + off_cn for d, s, n in cn_fr], y=[s for d, s, n in cn_fr],
        mode='lines+markers', line=dict(color='#D62728', width=1.5),
        marker=dict(size=4, color='#D62728', line=dict(color='white', width=0.5)),
        text=[_hover(d, s, n) for d, s, n in cn_fr],
        hoverinfo='text', name='China (actual)'))
    pct = _pctiles(traj, (10, 25, 50, 75, 90))
    xs = [grid_d[i] for i in keep]
    # One 80% band, as the US gets: a nested 50% band read as a second cone.
    fig.add_trace(go.Scatter(
        x=xs + xs[::-1], mode='lines',
        y=[pct[90][i] for i in keep] + [pct[10][i] for i in keep][::-1],
        fill='toself', fillcolor='rgba(214,39,40,0.18)',
        line=dict(width=0), hoverinfo='skip', name='China, 80% range'))
    _ys50 = [pct[50][i] for i in keep]
    fig.add_trace(go.Scatter(
        x=xs, y=_ys50, mode='lines',
        line=dict(color='#7F1010', width=2.5, dash='dash'),
        name='China, projected', hoverinfo='skip'))
    # China if the US kept going and nothing were done: `traj_free`, the
    # projection's own sim and draws with no pacing and no levers, dotted
    # and drawn only where the settings move China off it.
    _nl50 = np.median(traj_free, axis=0)
    _keep0 = ([i for i, y in enumerate(grid0)
               if anchor_d + off_cn + timedelta(days=y * 365.25) <= x_end]
              if not np.allclose(traj_free, traj, atol=0.05) else [])
    _nlx = [anchor_d + off_cn + timedelta(days=grid0[i] * 365.25)
            for i in _keep0]
    _nly = [float(_nl50[i]) for i in _keep0]
    if _keep0:
        fig.add_trace(go.Scatter(
            x=_nlx, y=_nly,
            mode='lines', line=dict(color='#D62728', width=2, dash='dot'),
            name='China if the US kept going', hoverinfo='skip'))
    if crossed:
        # The 80% crossing window as a neutral bracket through the diamond;
        # a red band read as part of China's own fan.
        _w_end = v90 or x_end
        fig.add_trace(go.Scatter(
            x=[v10, _w_end], y=[cross50, cross50], mode='lines+markers',
            line=dict(color='#444444', width=2),
            marker=dict(symbol='line-ns-open', size=14, color='#444444',
                        line=dict(width=2)),
            name="80% crossing window",
            hoverinfo='skip'))
        _x_hover = (
            f"<b>China catches the US: {v50:%b %Y}</b> (median)<br>"
            f"80% of samples: {v10:%b %Y} \u2013 "
            + (f"{v90:%b %Y}" if v90 else f"after {_yr_end}") + "<br>"
            f"{share_x:.0%} of samples by the end of {_yr_end}<br>"
            f"At ECI ~{cross50:.0f}, "
            + (f"the paused US frontier" if _paused else
               "where the paced US stands by then" if pace_wins else
               f"where the {pace:.0%}-paced US stands by then")
            + f"<br>~{_pc_span(s50, 0)} after the "
            + ("pause" if _paused else "pacing starts")
            + f" ({d_pause_v:%b %Y})<extra></extra>")
        fig.add_trace(go.Scatter(
            x=[v50], y=[cross50], mode='markers',
            marker=dict(symbol='diamond', size=13, color='#D62728',
                        line=dict(color='white', width=1.5)),
            name='Median crossing', hovertemplate=_x_hover))
    _xtitle = {"Data center construction": "Training runs start",
               "Training run finished": "Training runs finish",
               "Model release": "Model releases"}[timing_label]
    # A Takeoff runaway puts the bands in the hundreds, so the view stops at
    # `_PC_ECI_VIEW_PAST_ULTRA` above ultraintelligence (`_tk_ultra_eci`).
    _lows = [sc for d, sc, _n in us_fr + cn_fr if d >= datetime(2024, 1, 1)]
    _y_rng = [min(_lows or [anchor_eci]) - 5, _tk_ultra_eci() + _PC_ECI_VIEW_PAST_ULTRA]
    fig.update_layout(
        height=540, plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=55, r=20, t=20, b=40), font=dict(color='#222222'),
        # Below the plot, four to a row: US, China, then the marks.
        legend=dict(font=dict(size=12, color='#222'), orientation='h',
                    x=0, y=-0.14, xanchor='left', yanchor='top',
                    entrywidth=(0.25 if any(
                        t.name in (_free_name, 'China if the US kept going')
                        for t in fig.data) else 1 / 3),
                    entrywidthmode='fraction',
                    traceorder='normal'),
        xaxis=dict(gridcolor='rgba(0,0,0,0.12)', title_text=_xtitle,
                   range=[datetime(2024, 1, 1) + off_cn, x_end],
                   tickfont=dict(color='#222'), title_font=dict(color='#222')),
        yaxis=dict(title_text="Frontier ECI score", gridcolor='rgba(0,0,0,0.12)',
                   range=_y_rng,
                   tickfont=dict(color='#222'), title_font=dict(color='#222')))
    _rank = {'US (actual)': 1, 'US, projected': 2, _free_name: 3,
             'US, 80% range': 4, 'China (actual)': 5,
             'China, projected': 6, 'China if the US kept going': 7,
             'China, 80% range': 8, 'automated coder': 9, 'RSI': 10,
             '80% crossing window': 11, 'Median crossing': 12}
    # With one dotted line but not the other, a blank key holds the missing
    # one's slot, so each country keeps its own legend row.
    _cf = {_free_name, 'China if the US kept going'}
    _have = _cf & {t.name for t in fig.data}
    if len(_have) == 1:
        (_miss,) = _cf - _have
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='lines', name=' ', hoverinfo='skip',
            line=dict(width=0), legendrank=_rank[_miss] * 10))
    for _tr in fig.data:
        if _tr.name != ' ':
            _tr.legendrank = _rank.get(_tr.name, 99) * 10
    _gap_hover(fig, ['US (actual)', 'US, projected'],
               ['China (actual)', 'China, projected'],
               ("US ahead by {gap} ECI", "China ahead by {gap} ECI"),
               ("{gap} behind", "{gap} ahead"), names=("US", "China"))
    st.markdown("##### US and China frontier ECI")
    _fn_caption(
        "Both lines are each side's best trained model, not its best release.",
        ("best trained model",
         "The US's starts, per scenario, from the higher of Anthropic's latest internal "
         "model, its ECI projected from METR's AECI chart (with that projection's "
         "scatter) and carried to today, and its release frontier's anchor plus the "
         f"about {us_lag_d:.0f} days releases trail by. China's starts from its releases plus {cn_lag_d:.0f} "
         "days. The *actual* points are releases, shifted to the sidebar's "
           "*Date points at*."))
    st.plotly_chart(_tf(fig), width="stretch")

    # Milestone dates for both sides, on the chart's own dating (the US's
    # marks on the pacing clock, China's on its release-dated grid brought
    # back to training by `off_cn`), so both are trained models.
    def _ms_dates(yrs, to_date):
        """10th, 50th, 90th percentile dates; None past the chart's end."""
        q = [float(np.percentile(yrs, p)) for p in (10, 50, 90)]
        return [to_date(t) if np.isfinite(t) and to_date(t) <= x_end else None
                for t in q]

    def _ms_cell(d):
        if d[1] is None:
            return f"after {_yr_end}"
        return (f"{d[1]:%b %Y} ({d[0]:%b %Y} \u2013 "
                + (f"{d[2]:%b %Y}" if d[2] else f"after {_yr_end}") + ")")

    def _ms_gap(du, dc):
        """Which side gets there first, read off the two median dates the
        row shows, so the gap always matches them."""
        if du is None and dc is None:
            return f"Neither by {_yr_end}"
        if dc is None:
            return f"US only, by {_yr_end}"
        if du is None:
            return f"China only, by {_yr_end}"
        mo = round(((dc.year - du.year) * 12 + dc.month - du.month))
        if mo == 0:
            return "Same month"
        return f"China {_pc_span(abs(mo), 0)} {'later' if mo > 0 else 'earlier'}"

    _ms_rows = []
    for _ms_name, (_lvl, _yu, _yc) in ms_years.items():
        du = _ms_dates(_yu, _date_of)
        dc = _ms_dates(
            _yc, lambda t: anchor_d + off_cn + timedelta(days=t * 365.25))
        _ms_rows.append({
            "Milestone": _ms_name[0].upper() + _ms_name[1:],
            "At ECI": f"~{np.nanmedian(_lvl):.0f}",
            "US (median, 80%)": ("paused" if _paused and du[1] is None
                                 else _ms_cell(du)),
            "China (median, 80%)": _ms_cell(dc),
            "Gap": _ms_gap(du[1], dc[1]),
        })
    # Compute levels at the pause (the state-of-play reading) and the paces
    # they grow at after it, with these levers and with none, for the
    # breakdown's ratio table.
    _use_dom = stop_remote and t_cut_r <= max(float(np.median(t_pause_s)),
                                              t_today)
    # The domestic pace as the sim runs it: the catalogued domestic pace
    # capped by the export-control band, mid-band; and the same unslowed.
    _g_dom_base = None
    if chk_dom is not None:
        _hi = min(_CC_CN_COMPUTE_HI, max(chk_dom['g'], 0.05))
        _g_dom_base = 0.5 * (min(_CC_CN_COMPUTE_LO, _hi) + _hi)
    # The ratios chart grows China's runs at one pace from the pause, so it
    # takes the supply cut's average over the pause to the horizon.
    _h = horizon if horizon is not None else _PC_HORIZON
    _ts = np.linspace((pause_d - anchor_d).days / 365.25,
                      max((_h - anchor_d).days / 365.25,
                          (pause_d - anchor_d).days / 365.25 + 0.1), 24)
    _sup_avg = float(np.mean([_sup(t) for t in _ts]))
    compute_info = {
        'us': caps.get(_DC_CTY_US),
        'cn_use': caps.get(_DC_CTY_CN_DOMESTIC if _use_dom
                           else _DC_CTY_CN_ACCESS),
        'cn_dom': caps.get(_DC_CTY_CN_DOMESTIC),
        'g_use': 0.5 * (g_lo_eff + g_hi_eff) - _g_dom_ref * _sup_avg,
        'g_dom': (0.5 * (g_dom_lo + g_dom_hi) * (1.0 - _sup_avg)
                  if g_dom_hi is not None else None),
        'g_use_base': g_mid,
        'g_dom_base': _g_dom_base,
        'base_cn_use': caps.get(_DC_CTY_CN_ACCESS),
        'a_partial': a_partial,
        'levers': bool(stop_remote or duv_ban or duv_service
                       or dom_slow_user or cut_smuggling or stop_legal
                       or hbm_ctl),
        'mix': _mix,
        'now': caps_now or {},
        'today': today, 'pause_d': pause_d, 'use_dom': _use_dom,
        'horizon': horizon if horizon is not None else _PC_HORIZON,
        # The US clusters' own pace (log10/yr) and the pace slider: capacity
        # keeps growing through a pause; the run actually trained does not.
        'g_us': us_fit['g'] if us_fit else None, 'pace': pace,
        'windowed': bool(pace_wins),
        # The same schedule in years from today, for the trained run.
        'clock': (lambda t: float(_pc_paced_clock(
            t, max((pause_d - today).days / 365.25, 0.0), pace,
            [((a - today).days / 365.25, (b - today).days / 365.25, p)
             for a, b, p in _pc_pace_windows(today)]))),
        # The crossing card's date, so the table's column names it alike.
        'cross_label': v50,
    }
    # Third card: the compute gap left when China catches up (or by the end
    # of *Project through*), off the ratio table's own paths.
    _lead = _pc_compute_lead(compute_info)
    if _lead is not None:
        _r, _rd, _rx = _lead
        _fx = (lambda v: f"{v:.1f}\u00d7" if v < 10 else f"{v:,.0f}\u00d7")
        _band = _pc_compute_lead_band(compute_info)
        _cards.append((
            "US compute lead at the crossing" if _rx
            else f"US compute lead, end-{_rd:%Y}",
            _fx(_r),
            (f"{_fx(_band[0])} \u2013 {_fx(_band[1])} (80%), {_rd:%b %Y}"
             if _band else f"total installed, {_rd:%b %Y}"),
            "US over China in total installed AI compute, "
            + ("at the median crossing date" if _rx else
               f"at the end of {_rd:%Y}, since China has not caught up by then")
            + ": the US's central share of the world's compute outside "
              "China, the world being Epoch's end-2025 stock plus every chip "
              "made since (CTS's US-and-allied output, counted on arrival, "
              "and China's domestic output), so a chip kept out of China "
              "stays in the world "
              "outside it; "
              "China's compute mix under these levers (domestic, legal, "
              "smuggled, and the compute its labs reach abroad until remote "
              "access is cut), log-linear between year-ends and on at its "
              "last year's growth past the mix's end-"
              f"{max(_CN_SRC_PROJ_YEARS)}. The US keeps installing "
              "through a pause. Only the chip and remote-access levers and "
              "the date move it; the model-access levers move it only "
              "through the crossing date. The table under *Compute: total installed* gives both "
              "sides' levels, and the largest-run rows the gap in single "
              "runs. The 80% range is at that date: it draws CTS's output, "
              "the compute mix's domestic and smuggled stocks and the US's "
              "share of the compute outside China; legal sales and remote "
              "access stay central."))
    for _col, (_lab, _val, _dlt, _hlp) in zip(st.columns(len(_cards)), _cards):
        _col.metric(_lab, _val, _dlt, delta_color="off", help=_hlp)
    if _run_note:
        _fn_caption(*_run_note)
    if not theft_weights:
        st.warning("**Assumes ~SL5 secure weights - if not, China could "
                   "catch up quickly by stealing US models** (the weight-theft "
                   "lever tests it).", icon="\u26a0\ufe0f")
    st.table(_ms_rows)
    if tk is not None:
        _pc_render_time_bought(today, x_end, _date_of(_t_day), _draw)

    # ── Why this US-China gap? The same samples, decomposed by rate term. ──
    _notes = []
    if comp_shadow is not None:
        _notes.append(
            "The two compute rows split China's cluster growth into what "
            "its domestic buildout alone would have delivered and what "
            "access to clusters abroad adds on top — the same "
            "domestic-only counterfactual the remote-access checkbox "
            "applies, which is why ticking it zeroes that row.")
    if stop_leak:
        _notes.append(
            f"The methods leak is cut {leak_cut}% "
            + ("today" if d_leak <= today else f"{d_leak:%b %Y}")
            + f"; diffusion fades over ~{leak_absorb:g} yr to "
            f"{1 - leak_cut / 100:.0%} of its rate.")
    if theft_soft:
        _notes.append(
            f"China steals {theft_share}% of US software from "
            + ("today" if d_theft <= today else f"{d_theft:%b %Y}")
            + f": it closes that share of the gap compute does not explain "
            f"(today's runs differ ~{theft_gap_oom:.1f} OOM), trains on "
            f"{theft_realloc:g}× the compute, and copies that share of US "
            "software progress"
            + (", the share shrinking as defenses tighten"
               if sec_leak else "")
            + "; the US-software row counts it with the leak.")
    if theft_weights:
        _notes.append(
            "China steals the best US model "
            + ("today" if d_wt <= today else f"{d_wt:%b %Y}")
            + (" and every one after." if wt_mode == "Ongoing" else
               " and carries on from it."))
    if stop_dist:
        _notes.append(
            "Distillation is cut "
            + ("today" if d_dist <= today else f"{d_dist:%b %Y}")
            + (", so its row counts only what it closed before then."
               if dist_keep == 0 else
               f" to {dist_keep:.0%} of its rate, so its row shrinks."))
    if comp_dead is not None:
        _notes.append(
            f"Compute contributes nothing between "
            f"{anchor_d + timedelta(days=_cd_med[0] * 365.25):%b %Y} and "
            f"{anchor_d + timedelta(days=_cd_med[1] * 365.25):%b %Y} "
            f"(median) while the ~{_dl_med:.1f} OOM setback is regrown.")
    elif stop_remote:
        _notes.append("Compute runs at the domestic pace only.")
    if dom_slow_pct or _supply:
        _notes.append(
            f"China's own clusters grow {dom_slow_pct}% slower than the "
            "catalogued domestic pace"
            + (f" ({_supply_txt})" if _supply else "")
            + ", which lowers both compute rows.")
    _notes = [_asm_dist, _asm_comp] + _notes
    _notes.append(f"Every row is scaled by the pace band "
                  f"(×{pace_lo:.2f}–{pace_hi:.2f}), the reality check "
                  "against China's own observed frontier slope.")
    if 'level' in chan and _cnp is not None:
        _notes.append(
            f"Each path also carries ±{_cc_frontier_level_sd(cn_fr):.1f} ECI of "
            "release-step scatter, and starts from China's level today as Takeoff's "
            "section 5 draws it (the scored frontier carried to today), which closes no gap on average and is "
            "left out of the rows, as are the months models wait to deploy.")
    elif 'level' in chan:
        _notes.append(
            f"Each path also carries ±{_cc_frontier_level_sd(cn_fr):.1f} "
            "ECI of release-step scatter"
            + (f" and starts within ±{cn_half:.1f} of {anchor_eci:.1f}, "
               f"between {pretty(anchor_name)}'s {cn_fr[-1][1]:.1f} and the "
               "previous record carried on trend" if cn_half > 0 else "")
            + ", which closes no gap on average and is left out of the rows.")
    # The compute ratios and mix stand without a crossing: they then run to
    # *Project through* (`test_compute_ratios_show_without_a_crossing`).
    if crossed and _ahead < 0.5:
        _pc_render_why(
            chan, grid0, traj0, target0, years, years_base,
            cn_gain=cn_gain, cn_extra=cn_extra, cn_run_mo=cn_run_mo,
            us_run_mo=us_run_mo, anchor_name=anchor_name, anchor_d=anchor_d,
            anchor_eci=anchor_eci,
            horizon_year=(horizon.year if horizon is not None else _PC_HORIZON.year),
            notes=_notes, t_pause=t_pause_s, pause_label=f"{d_pause_v:%b %Y}",
            us_gain=us_cross_s - level_s, paced=not _paused,
            surpass_mo=s50, withhold=bool(withhold),
            dist_stop_t=kw.get('t_dist_stop') if dist_keep == 0 else None,
            remote_stop_t=t_cut_r if stop_remote else None,
            comp_dead=_cd_med, pause_date=d_pause_v, cn_lag_d=cn_lag_d)
    _pc_render_compute_ratios(compute_info)
    _pc_render_compute_mix(compute_info)


def render_pacing():
    _today = datetime.now()

    # ── Sidebar ──
    with st.sidebar:
        st.header("Pacing")
        # The pause panel fills these slots: its policy levers lead the
        # sidebar, and its finer settings open the Advanced expander, above
        # the compute settings drawn here.
        levers_box = st.container()
        with levers_box:
            levers_top = st.container()
            with st.expander("Advanced"):
                advanced_box = st.container()
                st.divider()
                st.markdown("**Compute settings**")
                # A bookmarked URL can carry a stale label; drop it rather than raise.
                if st.session_state.get("pc_run") not in _PC_RUN_OPTIONS:
                    st.session_state.pop("pc_run", None)
                run_label = st.radio(
                    "US training run length (sets the bar)",
                    list(_PC_RUN_OPTIONS),
                    index=list(_PC_RUN_OPTIONS).index(_PC_DEFAULTS["pc_run"]),
                    key="pc_run",
                    help="How long the US run that defines the bar occupies "
                         "its cluster; a longer run clears the bar on less "
                         "hardware. China's own catch-up run is set just "
                         "below.")
                _us_mo = max(int(round((_DAYS_6MO if _PC_RUN_OPTIONS[
                    run_label] == 'train_flop_6mo' else _DAYS_2MO) / 30)), 1)
                if not (_us_mo <= st.session_state.get("pc_cn_run", _us_mo)
                        <= _PC_CN_RUN_MAX):
                    st.session_state.pop("pc_cn_run", None)  # stale for this bar
                st.slider(
                    "China's catch-up training run (months)", _us_mo,
                    _PC_CN_RUN_MAX, value=_us_mo, step=1, key="pc_cn_run",
                    help=f"China need not match the {_us_mo}-month US run. "
                         "Running longer puts more total compute into one "
                         "model and needs proportionally less cluster to do "
                         "it, so the hardware is there sooner, while the run "
                         "itself finishes later. It can go either way; the "
                         "catch-up cards show which. The default matches the "
                         "US run, so no change.")
                if st.session_state.get("pc_timing") not in _DC_TIMING_OPTIONS:
                    st.session_state.pop("pc_timing", None)
                timing_label = st.selectbox(
                    "Date points at", list(_DC_TIMING_OPTIONS),
                    index=list(_DC_TIMING_OPTIONS).index(_PC_DEFAULTS["pc_timing"]),
                    key="pc_timing",
                    help="Same milestones as the Data Centers tab: capacity online, "
                         "+ one run (the chosen length) for training finished, "
                         "+ each side's trained-to-release lag (below) for a "
                         "release.")
                _ship_lag_inputs(st)
                if st.session_state.get("pc_pool") not in _DC_NETWORK_OPTIONS:
                    st.session_state.pop("pc_pool", None)
                net_label = st.selectbox(
                    "Data centers networked together", list(_DC_NETWORK_OPTIONS),
                    index=list(_DC_NETWORK_OPTIONS).index(_PC_DEFAULTS["pc_pool"]),
                    key="pc_pool",
                    help="Same levels as the Data Centers tab: how many sites one "
                         "entity can drive as a single training job.")
                if st.session_state.get("pc_party") not in _PC_PARTY_OPTIONS:
                    st.session_state.pop("pc_party", None)
                party_label = st.radio(
                    "Attribute each site to", list(_PC_PARTY_OPTIONS),
                    index=list(_PC_PARTY_OPTIONS).index(_PC_DEFAULTS["pc_party"]),
                    key="pc_party",
                    help="Tenant credits a site to every user Epoch lists — "
                         "Colossus 2 counts for Anthropic, Cursor and SpaceXAI "
                         "alike — falling back to the owner; operator credits the "
                         "owner alone (Colossus → SpaceXAI, Stargate → Oracle). "
                         "Country races countries instead, with China shown both "
                         "as the mainland alone and as China-accessible (mainland "
                         "+ Chinese labs' sites abroad).")
        st.toggle(
            "Anthropic internal models", key="pc_internal",
            value=_PC_DEFAULTS["pc_internal"],
            help="Draws Anthropic's internal models (Mythos Preview, Model 2-4) on "
                 "the race chart's US line, at their ECI projected from METR's AECI "
                 "and dated at first internal use, so China's gap reads against "
                 "them. The US projection starts from them either way. "
                 "China has no internal models in the data, and none are left out: "
                 "Chinese labs mostly ship open weights within weeks of a run "
                 "ending (the 21-day China lag), so US internal against China "
                 "released is close to like for like.")
        if st.session_state.get("pc_end_year") not in _PC_END_YEARS:
            st.session_state.pop("pc_end_year", None)
        pc_end_year = st.selectbox(
            "Project through", _PC_END_YEARS,
            index=_PC_END_YEARS.index(_PC_DEFAULTS["pc_end_year"]),
            key="pc_end_year",
            help="The year-end both charts and the crossing search run to.")
        if st.button("Reset to defaults", key="pc_reset"):
            for k in _PC_RESET_KEYS:
                st.session_state.pop(k, None)
            for k in _SHIP_LAG_DEFAULTS:
                st.session_state.pop(k, None)    # redrawn at the default
            st.session_state.update(_PC_DEFAULTS)
            st.rerun()

    key = _PC_RUN_OPTIONS[run_label]
    basis = _DC_NETWORK_OPTIONS[net_label]
    party = _PC_PARTY_OPTIONS[party_label]
    pc_horizon = datetime(pc_end_year, 12, 1)

    _tab_intro("Pacing", _PC_LEAD, through=[
        _dc_through(), ("Epoch ECI", _newest(m['date'] for m in datasets.eci_all()))])
    st.badge("Under construction, not final", icon=":material/construction:",
             color="orange")
    # The pacing date drives the whole tab: the capacity the US has reached
    # by then is also the bar the threshold race below runs to. Months from
    # today under the hood, so it round-trips through the URL and never goes
    # stale.
    pause_mo, cut_box, plan_box = _pc_render_plan_builder(_today)
    pc_pace, _ = _pc_pace_plan(_today)
    pc_review = _pc_ban_rule(_today)
    pc_limit = _pc_ai_rule(_today)
    pc_cap = _pc_cap_rule(_today)
    _pc_loading_start()

    # ── Series shared by both halves of the tab ──
    run_days = _DAYS_6MO if key == 'train_flop_6mo' else _DAYS_2MO
    shift_days = _dc_timing_shift(timing_label, run_days)
    dc_view = _dc_with_party(datasets.dc_all(), party)
    series_unshifted = _dc_series_for_metric(dc_view, key, cap_date=None)
    cluster_of = ({} if basis == 'none' else None if basis == 'all'
                  else _dc_network_site_clusters(basis))
    country_of = {dc['name']: _dc_site_country(dc) for dc in dc_view}
    _mode = 'site' if cluster_of == {} else 'company'
    _groups = _dc_country_groups(series_unshifted, country_of, 'abroad')
    _us_names = _groups.get(_DC_CTY_US, [])
    _cn_names = _groups.get(_DC_CTY_CN_ACCESS, [])
    _dom_names = [n for n in series_unshifted
                  if country_of.get(n) == _DC_CTY_CN]
    _us_steps_raw = _dc_country_steps(series_unshifted, _us_names, _mode,
                                      cluster_of)

    with levers_top:
        st.markdown("##### Policy levers")
    pause_d = _pc_add_months(_today, pause_mo)
    _pc_render_plan_chart(plan_box, _today, pause_d, pc_pace, pc_horizon)
    # `pause_d` is on the run-finished clock, so the capacity read at it (the
    # race's bar) comes off the series shifted by one run, as the race's rows
    # are under that *Date points at* (`test_paused_us_does_not_cross_its_own_bar_after_the_pause`).
    series_run = {n: {**v, 'pts': [(d + timedelta(days=run_days), val)
                                   for d, val in v['pts']]}
                  for n, v in series_unshifted.items()}

    def _run_steps(names):
        return _dc_country_steps(series_run, names, _mode, cluster_of)
    caps = _pc_capacity_at(
        [(_DC_CTY_US, 'country', _run_steps(_us_names), tuple(_us_names)),
         (_DC_CTY_CN_ACCESS, 'country', _run_steps(_cn_names),
          tuple(_cn_names)),
         (_DC_CTY_CN_DOMESTIC, 'country', _run_steps(_dom_names),
          tuple(_dom_names))],
        dc_view, _today, pause_d, since=_DC_DEFAULTS["dc_cty_since"],
        also=_today)
    caps, caps_now = caps
    threshold = _pc_race_threshold(caps)
    threshold_label = f"{_log_op(threshold)} log OP"

    state_rows = []
    _pc_render_us_pause(_today, pause_d, caps, run_days,
                        us_steps=_us_steps_raw, timing_label=timing_label,
                        horizon=pc_horizon, caps_now=caps_now,
                        state_out=state_rows, levers_box=levers_top,
                        advanced_box=advanced_box,
                        pace=pc_pace, cut_box=cut_box, review=pc_review,
                        limit=pc_limit, cap=pc_cap)
    _pc_loading(2)

    # ── Entities and projections ──
    series_all = series_unshifted
    def _site_shift(n):
        """A release comes each side's own trained-to-release lag after the
        run: China's for mainland sites and the ones abroad its labs use."""
        if timing_label != _PC_TIMING_RELEASE:
            return shift_days
        cn = country_of.get(n) == _DC_CTY_CN or n in _DC_CN_ACCESS_ABROAD
        return run_days + _ship_lag("cn" if cn else "us")
    if shift_days:
        series_all = {n: {**v, 'pts': [(d + timedelta(days=_site_shift(n)), val)
                                       for d, val in v['pts']]}
                      for n, v in series_all.items()}
    hidden = _dc_hidden_companies(dc_view, now=_today)
    series_shown = {n: v for n, v in series_all.items()
                    if v['company'] not in hidden}
    rows = _pc_entity_rows(series_shown, series_all, country_of, cluster_of,
                           unattributed=_dc_unattributed_companies(dc_view),
                           party=party)
    ref_steps = _dc_country_steps(series_all, _us_names, _mode, cluster_of)
    grid, traj = _pc_projection(rows, dc_view, _today,
                                since=_DC_DEFAULTS["dc_cty_since"],
                                ref_steps=ref_steps, horizon=pc_horizon)

    _pc_years = _pc_table_years(pc_end_year, _today)
    recs = []
    for label, kind, steps, names in rows:
        plan_d, plan_via = _pc_plan_crossing(steps, threshold)
        idx = _pc_crossing_idx(traj[label], threshold)
        recs.append({
            'label': label, 'kind': kind, 'plan': plan_d, 'via': plan_via,
            'crossed': plan_d is not None and plan_d <= _today,
            'med': _pc_idx_date(idx, grid, 50),
            'lo': _pc_idx_date(idx, grid, 10),
            'hi': _pc_idx_date(idx, grid, 90),
            'share': float((idx < len(grid)).mean()),
            'p_by': {yr: float((idx <= bisect.bisect_right(
                         grid, datetime(yr, 12, 31)) - 1).mean())
                     for yr in _pc_years},
        })
    recs.sort(key=lambda r: (
        (0, r['plan']) if r['crossed'] else
        (1, r['med'] or pc_horizon + timedelta(days=1)), -r['share']))

    # The state of play at the pause sits right above the race it sets the
    # bar for.
    if state_rows:
        _when = next(iter(state_rows[0]))
        st.markdown(f"##### State of play, {_when[0].lower() + _when[1:]}")
        st.table(state_rows)

    # ── Headline ──
    st.subheader("Compute Thresholds")
    us = next((r for r in recs if r['label'] == _DC_CTY_US), None)
    cn = next((r for r in recs if r['label'] == _DC_CTY_CN_ACCESS), None)
    if us is not None and cn is not None:
        head = (f"**United States {_pc_when(us, pc_horizon)}; "
                f"China-accessible {_pc_when(cn, pc_horizon)}")
        d_us = us['plan'] if us['crossed'] else us['med']
        d_cn = cn['plan'] if cn['crossed'] else cn['med']
        if d_us is not None and d_cn is not None:
            gap = (d_cn - d_us).days / 30.44
            head += (f" \u2014 {_pc_span(abs(gap), 0)} "
                     f"{'later' if gap >= 0 else 'earlier'}.**")
        else:
            head += ".**"
        st.markdown(head)

    # ── Timeline chart ──
    fig = go.Figure()
    order = [r['label'] for r in recs]
    for i, r in enumerate(recs):
        if r['kind'] == 'country':
            color = _DC_CTY_COLORS.get(
                r['label'], _DC_CTY_OTHER_COLORS[i % len(_DC_CTY_OTHER_COLORS)])
        else:
            color = _dc_color(r['label'], i)
        y = [r['label']]
        if r['crossed']:
            fig.add_trace(go.Scatter(
                x=[r['plan']], y=y, mode='markers',
                marker=dict(color=color, size=10, symbol='circle'),
                showlegend=False, hoverinfo='text',
                hovertext=[f"<b>{r['label']}</b><br>crossed "
                           f"{r['plan']:%b %Y}"
                           + (f" with {r['via']}" if r['via'] else "")]))
            continue
        lo, hi = r['lo'], r['hi']
        if lo is not None:
            fig.add_trace(go.Scatter(
                x=[lo, hi or grid[-1]], y=y * 2, mode='lines',
                line=dict(color=color, width=5), opacity=0.35,
                showlegend=False, hoverinfo='skip'))
        if r['med'] is not None:
            rng = (f"{lo:%b %Y} – " + (f"{hi:%b %Y}" if hi else
                                       f">{pc_horizon.year}")) if lo else "—"
            fig.add_trace(go.Scatter(
                x=[r['med']], y=y, mode='markers',
                marker=dict(color=color, size=11, symbol='diamond'),
                showlegend=False, hoverinfo='text',
                hovertext=[f"<b>{r['label']}</b><br>median {r['med']:%b %Y} · "
                           f"80%: {rng}<br>P(cross by {pc_horizon.year}) = "
                           f"{r['share']:.0%}"]))
        else:
            fig.add_trace(go.Scatter(
                x=[grid[-1]], y=y, mode='markers',
                marker=dict(color=color, size=10, symbol='triangle-right-open'),
                showlegend=False, hoverinfo='text',
                hovertext=[f"<b>{r['label']}</b><br>median beyond "
                           f"{pc_horizon.year} · P(cross by "
                           f"{pc_horizon.year}) = {r['share']:.0%}"]))
        if r['plan'] is not None:
            fig.add_trace(go.Scatter(
                x=[r['plan']], y=y, mode='markers',
                marker=dict(color=color, size=9, symbol='circle-open'),
                showlegend=False, hoverinfo='text',
                hovertext=[f"<b>{r['label']}</b><br>plan first "
                           f"clears the bar {r['plan']:%b %Y}"
                           + (f" with {r['via']}" if r['via'] else "")]))
    fig.add_shape(type='line', x0=_today, x1=_today, yref='paper', y0=0, y1=1,
                  line=dict(color='gray', dash='dot', width=1))
    fig.add_annotation(x=_today, yref='paper', y=1.04, text="today",
                       showarrow=False, font=dict(size=11, color='gray'))
    x_lo = min([_today] + [r['plan'] for r in recs if r['crossed']])
    # Ends at the sidebar's projection range, like every other tab's chart —
    # so both graphs here span the same window and a "not crossed" marker
    # sits at the year the P(cross) column is quoted for.
    x_hi = grid[-1] + timedelta(days=120)
    fig.update_yaxes(categoryorder='array',
                     categoryarray=list(reversed(order)))
    fig.update_xaxes(range=[x_lo - timedelta(days=90), x_hi])
    fig.update_layout(height=max(340, 60 + 30 * len(recs)),
                      margin=dict(l=10, r=10, t=30, b=10),
                      title=dict(text=f"First ≥{threshold_label} run, by "
                                      "entity", font=dict(size=15)))
    st.plotly_chart(_tf(fig), width="stretch")
    _fn_caption(
        "Filled dot = already crossed \u00b7 open dot = the plan's crossing "
        "\u00b7 diamond + band = projected median and 80% range"
        + (" \u00b7 each country is its largest networkable group"
           if party == 'country' else " \u00b7 \u2020 = no recorded tenant"),
        ("diamond + band", "Plan slip plus a fitted trend past ~18 months "
                           "\u2014 the Data Centers tab's model. China's "
                           "rows run on its own evidence band; other non-US "
                           "entities borrow the US pace, widened by any "
                           "disagreement with their own."),
        *([("its largest networkable group",
            "Unfiltered by host. *China-accessible* adds Chinese labs' sites "
            "abroad (DayOne Nusajaya, Bridge MY06 in Johor); *domestic only* is the mainland alone.")]
          if party == 'country' else []))

    # ── Table ──
    def _fmt(d, alt="—"):
        return f"{d:%b %Y}" if d is not None else alt

    table = []
    for r in recs:
        if r['crossed']:
            med = (f"crossed {_fmt(r['plan'])}"
                   + (f" with {r['via']}" if r['via'] else ""))
            rng = "—"
        else:
            med = _fmt(r['med'], f">{pc_horizon.year}")
            rng = (f"{_fmt(r['lo'])} – "
                   f"{_fmt(r['hi'], f'>{pc_horizon.year}')}"
                   if r['lo'] is not None else "—")
        table.append({
            "Entity": r['label'],
            "Plan crosses": _fmt(r['plan']),
            "Projected (median)": med,
            "80% range": rng,
            **{f"P(EOY {yr})": f"{r['p_by'][yr]:.0%}"
               for yr in _pc_years},
        })
    st.table(table)
    if timing_label == "Data center construction":
        _when = ("Dates are when the capacity is online; one run finishes "
                 f"{run_days // 30} months later.")
    elif timing_label == "Training run finished":
        _when = (f"Dates include the {run_days // 30}-month run: when a "
                 "model of this scale first finishes training.")
    else:
        _when = (f"Dates include the {run_days // 30}-month run plus the "
                 f"trained-to-release lag: {_ship_lag('us'):.0f} days for US "
                 f"and other sites, {_ship_lag('cn'):.0f} for China's.")
    _fn_caption(
        "<i>Plan crosses</i> reads the catalogue at face value; the projection "
        f"adds slip and a trend. {_when} Source: [Epoch AI, Frontier Data "
        "Centers](https://epoch.ai/data/data-centers) (CC-BY).",
        ("adds slip and a trend", "Timing slip on catalogued plans, then a "
                                  "fitted trend beyond them."))
