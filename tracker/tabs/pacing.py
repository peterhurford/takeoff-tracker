"""The Pacing tab (`render_pacing`): the plan builder, the US pause and why it plays out as it does."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas
import plotly.graph_objects as go
import streamlit as st


from tracker import datasets
from tracker.config import N_SAMPLES
from tracker.dates import _pc_add_months, _today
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
    _cc_cn_band, _dc_add_projection_band, _dc_color, _dc_country_groups, _dc_country_steps,
    _DC_CTY_CN, _DC_CTY_CN_ACCESS, _DC_CTY_CN_DOMESTIC, _DC_CTY_COLORS, _DC_CTY_OTHER_COLORS, _DC_CTY_US, _DC_DEFAULTS,
    _dc_hidden_companies, _DC_NETWORK_OPTIONS, _dc_network_site_clusters, _dc_series_for_metric,
    _dc_site_country, _dc_through, _DC_TIMING_OPTIONS, _dc_timing_shift,
    _dc_unattributed_companies, _dc_with_party, _PC_HORIZON, _pc_projection,
)
from tracker.models.china_sources import (
    _CN_SOURCES, _cn_src_channel_cut, _CN_SRC_CHIP_PERF_GROWTH, _cn_src_growth_kw, _CN_SRC_IN_CHINA, _CN_SRC_LEGAL_COUNT_GROWTH, _cn_src_mtime,
    _CN_SRC_PROJ_YEARS, _CN_SRC_SMUGGLED_COUNT_GROWTH, _CN_SRC_SOURCE_IFP, _cn_src_with_policy, _DUV_CN_OUTPUT_GROWTH_RANGE, _duv_cut_path, _duv_policy_cut,
    _DUV_SERVICE_DECAY_MAX, _DUV_SOURCE_URL, _DUV_WAFER_BY, _DUV_WAFER_FROM,
    _DUV_WAFER_SHARE_NOW, load_china_compute_sources,
)
from tracker.models.china import (
    _cc_cn_level_offset, _cc_cn_pace_band,
    _cc_country_frontier, _cc_decomp, _cc_frontier_anchor,
    _cc_frontier_level_sd, _cc_innovation_algo_band,
    _cc_logop_yaxis, _CC_PROJECTED, _cc_pure_innovation_band,
    _CC_SOURCES_HEAD, _pc_cn_installed, _pc_us_installed,
)
from tracker.models.rsi_evidence import _RSI_DEFAULTS
from tracker.models.takeoff import (
    _TK_DEFAULTS, _tk_seed, _tk_ultra_eci,
)
from tracker.models.pacing import (
    _pc_add_phase, _pc_buildup_clock, _pc_clamp_end, _pc_warp_traj, _PC_AI_OPTIONS, _pc_ai_rule, _pc_lag_rule, _PC_LAG_OPTIONS, _pc_apply_preset, _pc_at_years, _PC_BAN_OPTIONS,
    _pc_ban_rule, _PC_CAP_OPTIONS, _pc_cap_rule, _pc_capacity_at, _PC_CHANNEL_LABELS,
    _PC_CN_RUN_MAX, _pc_compute_lead, _pc_compute_lead_band, _pc_compute_payoff,
    _pc_compute_total, _PC_CUT_OPTIONS, _PC_SHARE_RANGE,
    _PC_DEFAULTS, _pc_dist_cut_label, _PC_DIST_CUT_OPTIONS,
    _pc_dist_keep, _PC_DIST_PER_OOM, _PC_DOM_SLOW_MAX, _PC_ECI_VIEW_PAST_ULTRA, _PC_END_YEARS,
    _pc_entity_rows, _pc_eta_dates, _pc_even_odds_start, _pc_first_phase_mo, _pc_fmt_horizon,
    _PC_HBM_CUT, _PC_IFP_MO_PER_OOM, _pc_internal_pts, _PC_LEAD, _PC_LIFT_OPTIONS,
    _pc_loading, _pc_loading_start, _PC_MS_SYMBOL, _pc_pace_changes, _PC_PACE_COLOR,
    _pc_pace_label, _PC_PACE_OPTIONS, _pc_pace_plan, _pc_pace_rule_label, _pc_pace_windows,
    _PC_PARTY_OPTIONS, _PC_PAUSE_MO_MAX, _pc_payoff_fit, _PC_PAYOFF_OPTIONS,
    _pc_phase_effect, _PC_PHASE_HELP, _pc_phase_kind, _PC_PHASE_GROUPS, _PC_PHASE_KINDS, _pc_plan_phases, _pc_plan_presets, _PC_PLAN_LANE_COLORS, _PC_PRESET_HELP, _pc_race_threshold,
    _pc_ratio_paths, _pc_remove_phase, _PC_RESET_KEYS, _pc_rsi_atc_samples,
    _pc_rsi_projection_samples, _PC_RSI_W_KEY, _PC_RSI_WEIGHTS, _PC_RUN_OPTIONS, _PC_SCALE_SENS,
    _pc_sec_keep, _PC_SEC_ON_OPTIONS, _pc_vendor_keep, _pc_table_years, _PC_TB_COLORS,
    _pc_tb_layout, _PC_TB_SHIFTS, _PC_TB_VIEWS, _pc_time_bought, _PC_USE_OPTIONS, _PC_USES, _pc_when, _pc_when_date,
    _pc_when_options, _PC_WHY_OTHER, _PC_WIN_MAX, _PC_WT_MODES,
    _pc_china_compute, _pc_china_rates, _pc_compute_info, _pc_crossing_stats, _pc_diff_flow,
    _pc_milestone_years, _pc_pause_clocks, _pc_plan_levers, _pc_run_length_paths,
    _pc_supply_cuts, _pc_theft_terms, _pc_us_climb, _PcUsPath, _pc_race_records,
    _pc_series_on_clock, _pc_series_shift, _pc_why_rates, _pc_yrs_after,
)
from tracker.models.takeoff_china import _cn_tk_calibration, _cn_tk_leak, _cn_tk_rows
from tracker.models.takeoff_runs import _tk_hist_compute
from tracker.models.pacing_plan import (
    _pc_china_paths, _pc_plan_when, _pc_takeoff_us, _pc_us_takeoff_runs,
)
from tracker.export_law import _EXPORT_LAW_KEY
from tracker.tabs.shared import _export_law_input, _ship_lag_inputs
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
        st.caption("Pause one thing for two years:")
        with st.container(horizontal=True):
            for j, (name, phases) in enumerate(_pc_plan_presets(today).items()):
                st.button(name, key=f"pc_preset_{j}", type="tertiary" if not phases else "secondary",
                          help=_PC_PRESET_HELP.get(name),
                          disabled=win_n + len(phases) > _PC_WIN_MAX,
                          on_click=_pc_apply_preset, args=(phases,))
        st.caption("Or add phases one at a time, each with its own dates:")
        for col, (group, kinds) in zip(st.columns(len(_PC_PHASE_GROUPS)),
                                       _PC_PHASE_GROUPS.items()):
            col.markdown(f"**{group}**")
            for kind in kinds:
                col.button(_PC_PHASE_KINDS[kind], key=f"pc_add_{kind}", icon=":material/add:",
                           disabled=win_n >= _PC_WIN_MAX, help=_PC_PHASE_HELP[kind],
                           on_click=_pc_add_phase, args=(kind,), width="stretch")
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
            "strictest level, and deployment lags at the longest lag. The earliest phase's start is the pacing date, which sets "
            "the snapshot, the *Compute Thresholds* race's bar and the date "
            "the model-access lever bites."))
        st.caption(f"Pacing starts {month(pause_mo)}, the earliest phase's start.")
        values = {
            "pace": (("pace", "US pace", _PC_PACE_OPTIONS, _pc_pace_label),),
            "cut": (("cut", "Compute for research", _PC_CUT_OPTIONS, lambda k: f"÷{k}"),),
            # No options: a number input, as a cap is any share.
            "share": (("share", "R&D cap, % of compute", None, None),
                      ("rdshare", "R&D share today", None, None)),
            "realloc": tuple((u, f"Compute for {name}", _PC_USE_OPTIONS, lambda p: f"{p}%")
                             for u, name in _PC_USES.items()),
            "ban": (("ban", "Review per gain", _PC_BAN_OPTIONS,
                     _pc_review_label),),
            "lag": (("lag", "Lag", _PC_LAG_OPTIONS, lambda m: f"{m:g} months"),),
            "noai": (("ai", "Banned", _PC_AI_OPTIONS,
                      lambda e: f"AI above ECI {e}" if e else "All AI"),),
            "hold": (), "freeze": (), "research": (),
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
                if f == "end" and key in st.session_state:
                    st.session_state[key] = _pc_clamp_end(st.session_state[key])
                if options is None:
                    lo, hi = _PC_SHARE_RANGE
                    v = st.session_state.get(key)
                    if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo <= v <= hi:
                        st.session_state[key] = _PC_DEFAULTS[key]
                    st.session_state[key] = float(st.session_state[key])
                    col.number_input(label, lo, hi, step=1.0, format="%g", key=key,
                                     help=None if f == "share" else _PC_PHASE_HELP["share"])
                    continue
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
            elif kind == "share":
                st.caption(f"Every R&D use keeps {uses[0]:.0%} of its compute"
                           + (" (the cap is at or above today's share, so nothing "
                              "changes)." if uses[0] >= 1 else
                              f", R&D compute ÷{1 / uses[0]:.1f}."))
        return pause_mo, st.container(), st.container()


def _pc_review_label(m):
    """A review option's text: "2 weeks" for half a month, else whole months."""
    return "2 weeks" if m == 0.5 else f"{m:g} month" + ("s" if m > 1 else "")


def _pc_render_plan_chart(box, today, horizon):
    """The plan's lanes, into the builder's `box`, once the plan does anything."""
    if not _pc_plan_phases(today):
        return
    with box:
        st.plotly_chart(_pc_plan_fig(today, horizon), width="stretch")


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
    """Cumulative probability that the blend has landed by each date, sampled daily so
    the hover tracks continuously.

    The axis stops at `horizon` (the tab's *Project through* year end), else the 98th
    percentile; a median past it goes unannotated. `raw_days` (the unconditioned blend)
    draws as a dotted ghost and `model_days` (before the subjective penalty) dashed; the
    grid starts at the earliest 0.5th percentile, so the ghost's value at today, the mass
    the reality check removed, shows.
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
    # guide from the axis.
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
    today = _today()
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
         "(Epoch to 2025, CTS's path for 2026\u201330, under the "
         "export-control law when it is switched on, our "
         "extension after). "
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

    def _cn_run_line(name, color, args, dash='solid'):
        lv = [_path(*args, t) for t in ts]
        _line(fig1, name, color,
              [10 ** v if v is not None else None for v in lv], dash=dash,
              ratio=[10 ** (_us(t) - v) if v is not None else None
                     for t, v in zip(ts, lv)], log_op=True)
    for name, color, cur, base in series[::-1]:
        _cn_run_line(short[name], color, cur)
    if levers:
        name, color, _cur, base = series[0]
        _cn_run_line(short[name] + ", no compute levers", color, base, dash='dash')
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

    bu = rp['buildup']
    us_tot = _pc_us_installed(today, bu(ts), mix) / 1e6
    cn_tot = _cn_inst(ts, mix)
    fig2 = go.Figure()
    _unit = "M H100e"
    _line(fig2, "US (keeps installing whatever it trains)" if ci.get('buildup') is None
          else "US (buildup frozen as planned)", '#1F77B4',
          list(us_tot), unit=" " + _unit)
    _line(fig2, "China, incl. remote access abroad", '#D62728', list(cn_tot),
          unit=" " + _unit, ratio=list(us_tot / cn_tot))
    cn_base = _cn_inst(ts, mix_base)
    if levers and not np.allclose(cn_base, cn_tot):
        us_base = _pc_us_installed(today, bu(ts), mix_base) / 1e6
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
        us_v = float(_pc_us_installed(today, bu(t), m)) / 1e6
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
    _pc_drop_stale(("pc_tb_date",), labels)   # a bookmarked month now past
    _pc_drop_stale(("pc_tb_view",), _PC_TB_VIEWS)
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
    if _pc_ai_rule(today) is not None:
        _fn_caption(
            "The RSI date marks when a model could improve itself, used or not. "
            "A ban on AI in AI R&D mostly slows what comes after, so read its "
            "effect in the Ultraintelligence row.",
            ("used or not", "Milestones are capability tests. The ban keeps the "
             "model out of research, including running it on its own after RSI, "
             "so it slows progress past RSI more than it delays RSI itself."))
    elif _pc_lag_rule(today) is not None:
        _fn_caption(
            "Milestones are read on the newest model, in use or not. A "
            "deployment lag mostly slows what comes after RSI, so read its "
            "effect in the Ultraintelligence row.",
            ("in use or not", "The lag withholds each new model from AI R&D, "
             "not from training: labs keep their cadence, and the newest "
             "model reaches each capability level a little later because "
             "research ran on older help."))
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


def _pc_phase_label(i):
    """Phase `i`'s kind and setting in a few words, for the plan's lanes."""
    kind = _pc_phase_kind(i)

    def get(f):
        return st.session_state.get(f"pc_win{i}_{f}", _PC_DEFAULTS[f"pc_win{i}_{f}"])
    return {
        "pace": lambda: f"{get('pace')}% speed" if get("pace") else "Full stop",
        "cut": lambda: f"R&D compute ÷{get('cut')}",
        "share": lambda: f"R&D ≤{get('share'):g}% of compute",
        "realloc": lambda: ", ".join(f"{n} {get(u)}%" for u, n in _PC_USES.items()
                                     if get(u) != 100) or "Reallocate: no change",
        "noai": lambda: (f"No AI above ECI {get('ai')}" if get("ai") else "No AI in AI R&D"),
        "ban": lambda: f"Review {get('ban')} mo per gain",
        "lag": lambda: f"Use models {get('lag'):g} mo late",
        "cap": lambda: f"Cap at ECI {get('capeci')}" if get("capeci") else "Cap at today's frontier",
    }.get(kind, lambda: _PC_PHASE_KINDS[kind])()


def _pc_plan_fig(today, horizon):
    """The plan as lanes on one time axis, one per `_PC_PHASE_GROUPS` entry:
    each phase a bar from its start to its end in its kind's lane, so which
    of compute buildup, research and internal AI use a plan stops, and when,
    reads at a glance."""
    lanes = list(_PC_PHASE_GROUPS)
    lane_of = {k: g for g, kinds in _PC_PHASE_GROUPS.items() for k in kinds}
    fig = go.Figure()
    for i in range(1, int(st.session_state.get("pc_win_n", 0) or 0) + 1):
        a, b = _pc_phase_effect(i)[:2]
        if b <= a:
            continue
        a, b = _pc_add_months(today, a), _pc_add_months(today, b)
        lane = lane_of[_pc_phase_kind(i)]
        label = _pc_phase_label(i)
        end = min(b, horizon)
        fig.add_trace(go.Scatter(
            x=[a, end], y=[lane, lane], mode='lines', name=f"{i}. {label}",
            line=dict(color=_PC_PLAN_LANE_COLORS[lanes.index(lane)], width=18),
            opacity=0.75, showlegend=False,
            hovertemplate=f"{i}. {label}<br>{a:%b %Y} – "
                          + ("no end" if b > horizon else f"{b:%b %Y}") + "<extra></extra>"))
        fig.add_annotation(x=a, y=lane, text=f" {i}. {label}", showarrow=False,
                           xanchor='left', font=dict(size=11, color='white'))
    fig.update_yaxes(categoryorder='array', categoryarray=lanes[::-1], range=[-0.6, 3.6],
                     type='category', tickvals=lanes, fixedrange=True)
    fig.update_xaxes(range=[today, horizon])
    fig.update_layout(height=210, margin=dict(l=10, r=10, t=10, b=10), hovermode='closest')
    return fig


def _pc_why_source_rows(after, rates, *, cols, span, split, cn_run_mo, us_run_mo,
                        comp_dead, remote_stop_t, dist_stop_t, t_pause, t_cross):
    """One breakdown row per source, largest first: its rate at the pause, average to the
    crossing and rate at the crossing, a cell reading "Stopped" from a lever's date, "Dried
    up" once the channel runs out, or "Regrowing" inside the remote-access setback. Returns
    (rows, sum of the averages)."""
    c0, c1, c2 = cols

    def _fmt(v):
        return "—" if v is None else f"{v:.1f}"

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
                _cut = _pc_setting("pc_leak_cut")
                _stolen = _pc_setting("pc_theft_share")
                _leak = f"cut {_cut}%" if _cut else "not cut"
                label += (f" ({_stolen}% stolen, leak of the rest {_leak})"
                          if _stolen else f" (leak {_leak})")
            r = rates.get(k, (None, None))
            if split and k in ('compute_domestic', 'compute_abroad'):
                # The measured compute rate shows once, on the first compute row.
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
    return rows, row_sum


def _pc_render_why_table(rows, cols):
    """The breakdown table: the average column, which sets the months, lifted; the endpoint
    rates muted; each tag shaded; the last three rows bold."""
    c0, c1, c2 = cols

    def _shade(v):
        return {"Stopped": "background-color: #F4CCCC; color: #7F1010",
                "Dried up": "background-color: #FCE8D5; color: #8A4B00",
                "Regrowing": "background-color: #E3EAF5; color: #2B4C7E"
                }.get(v, "")

    df = pandas.DataFrame(rows)
    st.table(df.style
             .map(lambda v: "background-color: rgba(31,119,180,0.14); "
                            "font-weight: 600", subset=[c1])
             .map(lambda v: "color: rgba(128,128,128,0.95)", subset=[c0, c2])
             .map(_shade)
             .apply(lambda r: ["font-weight: bold" if r.name >= len(df) - 3
                               else ""] * len(r), axis=1)
             .hide(axis="index"))


def _pc_render_why_legend(rows, other, notes, *, withhold, dist_stop_t, remote_stop_t,
                          comp_dead, anchor_d):
    """The breakdown's fine print: what *Other* and each tag in the table mean, with the
    settings' notes on its hover."""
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
        legend.append("<b>Regrowing</b>: rebuilding to the run size it "
                      "had abroad before the cut, which adds no capability, "
                      f"until {anchor_d + timedelta(days=comp_dead[1] * 365.25):%b %Y}.")
    if "Dried up" in tags:
        dry = {row["Source"].split(",")[0] for row in rows
               if "Dried up" in row.values()}
        why = []
        if "US software" in dry:
            why.append("US software, China has absorbed the US methods that "
                       "leaked before the " + ("cut" if _pc_setting("pc_leak_cut")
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


def _pc_render_why(chan, grid0, traj0, target0, years, years_base, *,
                   cn_gain, cn_extra, cn_run_mo, us_run_mo, anchor_name,
                   anchor_d, anchor_eci, horizon_year, notes=(),
                   t_pause=None, pause_label=None, surpass_mo=None,
                   withhold=False, dist_stop_t=None, remote_stop_t=None,
                   comp_dead=None, pause_date=None,
                   us_gain=None, paced=False, cn_lag_d=_SHIP_LAG_DEFAULTS["cn_ship_lag"]):
    """Bottom-of-panel breakdown: why China's catch-up takes the months it does.

    The table gives each source's rate at the pause, its average from the pause to the
    crossing (what it closes over that span) and its rate at the crossing, then the months
    the gap would take at each total rate: the average's is the actual catch-up. `years` is
    the final crossing (run-length shift included), `target0`/`traj0`/`grid0` the organic
    bar and paths the channels accumulated against, `t_pause` years from China's anchor per
    sample. `us_gain` is, per sample, how far a paced US climbs from the pacing date to the
    crossing: China must close that too, so the months use the rate net of the US's average
    climb, and net of China's release lag `cn_lag_d`, as the card does. A distillation cell
    reads "Stopped" from `dist_stop_t`, the abroad compute row from `remote_stop_t`, and
    compute "Regrowing" inside the setback window `comp_dead`.
    """
    ok = np.isfinite(years)
    if ok.sum() < 100 or t_pause is None:
        return
    t_cross = np.where(ok, np.maximum(years - cn_extra - 1e-6, 0.0), np.nan)
    cum, rates, after = _pc_why_rates(chan, grid0, t_pause, t_cross, cn_run_mo,
                                      us_run_mo, cn_gain)
    # Unrounded, for tests: a small row can display as 0.0.
    st.session_state["_pc_why_after"] = dict(after)
    # Years from the pause to the crossing (median over paths): each source's average rate
    # is what it closes over that span.
    span = float(np.nanmedian((t_cross - t_pause)[ok]))
    at_pause = _pc_at_years(traj0, grid0, t_pause)
    cn_at = float(np.nanmedian(at_pause))
    gap = float(np.nanmedian(np.asarray(target0) - at_pause))
    us_up = (float(np.nanmedian(np.asarray(us_gain)[ok]))
             if us_gain is not None else 0.0)
    us_avg = us_up / span if span > 0 else 0.0
    # The monthly sim sets each month's distillation from the gap at its start, leaving a
    # sliver in the crossing month: under a tenth of its pace at the pause, it reads as 0.
    d0, d1 = rates['distillation']
    if d1 < max(0.05, 0.1 * d0):
        rates['distillation'] = (d0, 0.0)
    cols = c0, c1, c2 = ("China ECI/yr at US pacing start" if paced
                         else "China ECI/yr at US pause", "Overall China ECI/yr",
                         "China ECI/yr at US/China cross")

    def _fmt(v):
        return "—" if v is None else f"{v:.1f}"

    # The total average is the gap over the span; the medians of the parts fall short of the
    # median of the whole, and that difference is its own row, so the rows add up.
    ravg = (gap + us_up) / span if span > 0 else None
    rows, row_sum = _pc_why_source_rows(
        after, rates, cols=cols, span=span, split='compute_domestic' in cum,
        cn_run_mo=cn_run_mo, us_run_mo=us_run_mo, comp_dead=comp_dead,
        remote_stop_t=remote_stop_t, dist_stop_t=dist_stop_t, t_pause=t_pause,
        t_cross=t_cross)
    other = ravg - row_sum if ravg is not None else 0.0
    if abs(other) >= 0.05:
        rows.append({"Source": _PC_WHY_OTHER, c0: "", c1: _fmt(other),
                     c2: ""})
    r0 = sum(r[0] for r in rates.values())
    r1 = sum(r[1] for r in rates.values())
    rows.append({"Source": "Total", c0: _fmt(r0), c1: _fmt(ravg),
                 c2: _fmt(r1)})
    lag_mo = cn_lag_d / 30.44

    def _months(rate):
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
            return "never" if pause_date is not None else "—"
        return f"{pause_date + timedelta(days=m * 30.44):%b %Y}"

    # The crossing's own rate is the rate at the end, not one China holds from the pause,
    # so its date cell is blank.
    rows.append({"Source": "Crossover date", c0: _date(r0), c1: _date(ravg),
                 c2: ""})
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
          if _pc_setting("pc_leak_cut")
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
    _pc_render_why_table(rows, cols)
    _pc_render_why_legend(rows, other, notes, withhold=withhold, dist_stop_t=dist_stop_t,
                          remote_stop_t=remote_stop_t, comp_dead=comp_dead,
                          anchor_d=anchor_d)


def _pc_setting(key):
    """A Pacing setting's session value, else its default."""
    return st.session_state.get(key, _PC_DEFAULTS[key])


def _pc_since(d, today):
    """"today" for a date not after `today`, else its month."""
    return "today" if d <= today else f"{d:%b %Y}"


def _pc_drop_stale(keys, options):
    """Drop each of `keys` whose session value (a bookmarked URL's) is not in `options`, so
    its widget redraws at the default rather than raising."""
    for k in keys:
        if st.session_state.get(k) not in options:
            st.session_state.pop(k, None)


def _pc_render_access_levers(lv, no_pace):
    """The model-access levers: the US release freeze and the cut to Chinese distillation."""
    lv.withhold = st.checkbox(
        "US does not give access to strongest models from pacing start",
        key="pc_withhold",
        value=_PC_DEFAULTS["pc_withhold"], disabled=no_pace,
        help="A release freeze: once the run that ends at the pacing date "
             "starts, the US ships nothing new to the public, so the best "
             "queryable teacher is the last generation released before "
             "then: one run's climb (plus the ship lag) below the bar. Off: "
             "the US keeps serving its frontier, paced or paused. Greyed "
             "out, and off, with no pacing.") and not no_pace
    _lvl = _cc_cn_level_offset(load_eci_compute(mtime=_eci_mtime()))
    lv.stop_dist = st.checkbox(
        "Cut Chinese distillation as of today", key="pc_stop_dist",
        help="API-level controls and labs coordinating against "
             "harvesting US model outputs, beyond the defenses Takeoff "
             "already assumes (its *Distillation* setting, "
             f"{float(st.session_state.get('tk_cn_distill', _TK_DEFAULTS['tk_cn_distill'])):.0f}% "
             "of the measured rate): the distillation channel is cut "
             "from today onward, by the share set below, instead of "
             "decaying only as the gap closes. The cut slows the forward "
             "rate only — measured distillation is mostly a level "
             + (f"(~{_lvl[0]:+.0f} ECI at matched compute and date vs US "
                "models, iso-compute rates indistinguishable), "
                if _lvl else "advantage, ")
             + "and points already banked stay banked.")
    _pc_drop_stale(("pc_dist_cut",), _PC_DIST_CUT_OPTIONS)
    lv.dist_cut = st.select_slider(
        "Share of harvested data stopped", options=_PC_DIST_CUT_OPTIONS,
        value=_PC_DEFAULTS["pc_dist_cut"], key="pc_dist_cut",
        disabled=not lv.stop_dist,
        format_func=_pc_dist_cut_label,
        help="Distilled capability falls about "
             f"{_PC_DIST_PER_OOM:.0%} per 10× less harvested data "
             f"([IFP]({_CN_SRC_SOURCE_IFP}), 20–35%, the range in "
             "brackets), so a 90% cut keeps ~75% of the channel and only "
             "a total cut stops it. "
             "Anthropic reports its defences cut harvested data 90–99%; "
             "IFP's antitrust safe harbour aims at 95%. Needs the checkbox "
             "above.")
    lv.dist_keep = _pc_dist_keep(lv.dist_cut) if lv.stop_dist else 1.0


def _pc_render_chip_levers(lv, today, end):
    """The chip-supply levers: remote access, the DUVi bans, legal sales, HBM and
    smuggling, each help quoting its cut to China's domestic compute growth to `end`.
    Settings drawn below their help text (under *Advanced*) are read from session state, a
    rerun early."""
    law = _export_law_input(st)
    lv.cut_remote = st.slider(
        "Cut Chinese remote access to compute abroad by", 0, 100,
        value=_PC_DEFAULTS["pc_cut_remote"], step=5, format="%d%%",
        key="pc_cut_remote",
        help="The share of the Johor sites and rented clusters abroad that "
             "Chinese labs lose. Their largest run falls to the larger of "
             "what is left abroad and the biggest domestic cluster, a level "
             "setback that must be regrown before compute adds capability "
             "again. At 100% the run falls to the domestic cluster and grows "
             "at the domestic catalogued pace thereafter. The effect on the "
             "crossing levels off well before 100%: once the cut takes the "
             "run abroad below the domestic cluster, a deeper cut costs "
             "China no more in its largest run, only in total compute. "
             "From today unless dated later under *Advanced*.")
    _law_has = ("Greyed out: the export-control law above already includes it. "
                if law else "")
    _imp_cut = _duv_policy_cut(today, end, growth=_pc_setting("pc_duv_growth")) or 0.0
    lv.duv_ban = st.checkbox(
        "Ban DUV immersion lithography exports to China from 2027",
        key="pc_duv_ban", disabled=law,
        help=_law_has + "The China-wide DUVi import ban CTS proposes (Brown & Khan, "
             f"[report]({_DUV_SOURCE_URL})). It lowers the report's ceiling "
             "on China's AI chip output, but China's real output today sits "
             "far below even the banned ceiling, so the ban bites only once "
             f"output grows into it: **{_imp_cut:.0%}** less growth to "
             f"{end.year}. That cut comes off China's domestic compute "
             "growth, compounding with the other chip levers. See the "
             "China tab's lithography chart.") and not law
    _svc_path = _duv_cut_path(
        (2028,), False,
        _pc_setting("pc_duv_decay") / 100.0, _pc_setting("pc_duv_growth"),
        _pc_setting("pc_duv_wafer") / 100.0)
    lv.duv_service = st.checkbox(
        "Ban servicing of DUVi at China's advanced fabs from 2027",
        key="pc_duv_service", disabled=law,
        help=_law_has + "No foreign servicing, spare parts or field upgrades for the "
             "scanners making China's AI chips, so that fleet erodes at the "
             "rate set under *Advanced*. The output bound by 7nm wafer "
             "capacity shrinks with it at once; the HBM-limited rest only "
             "once the fleet falls below what HBM supply allows. At these "
             f"settings: **{_svc_path['2028']:.0%}** less chip-output "
             "growth in 2028.") and not law
    lv.legal_growth = st.slider(
        "Legal US chip sales grow, chips a year past 2027", 0, 100,
        value=_PC_DEFAULTS["pc_legal_growth"], step=5, format="%d%%",
        key="pc_legal_growth",
        help="How fast the number of chips sold legally to China grows "
             "after 2027, with no new controls. The default is CTS's path: "
             "the last licensed H200s arrive in 2027, then uncontrolled "
             "workstation cards double yearly in compute. Each chip "
             f"also gets ×{_CN_SRC_CHIP_PERF_GROWTH:g} more powerful "
             "a year (Epoch's hardware trend). Sets China's compute mix "
             "with or without levers, so it sizes what stopping legal "
             "sales removes; China's experiment compute follows it.")
    _grow = dict(legal_growth=lv.legal_growth / 100.0,
                 smug_growth=_pc_setting("pc_smug_growth") / 100.0)
    _legal_cut = _cn_src_channel_cut(
        _pc_when_date(st.session_state.get("pc_legal_when"), today),
        end, {"legal": 1.0}, **_grow)
    _f26 = load_china_compute_sources(_cn_src_mtime())["flow"]["2026"]
    _legal_share = _f26["legal"][0] / sum(_f26[k][0] for k in _CN_SRC_IN_CHINA)
    lv.cut_legal = st.slider(
        "Cut legal US chip sales to China by", 0, 100,
        value=_PC_DEFAULTS["pc_cut_legal"], step=5, format="%d%%",
        key="pc_cut_legal",
        help="The share of legal sales stopped. 100% is no more H200 "
             "licences or RTX gaming and workstation cards, IFP's [package]"
             f"({_CN_SRC_SOURCE_IFP}); less is a rule that stops one and "
             f"not the other. Legal sales are ~{_legal_share:.0%} of what China "
             "adds at home in 2026 (China tab, *Where China's compute "
             f"comes from*). Stopping them all is **{_legal_cut:.0%}** less "
             f"domestic compute growth to {end.year}, compounding with "
             "the other chip levers. "
             "From today unless dated later under *Advanced*.")
    _hbm_g = _cn_src_channel_cut(
        _pc_when_date(st.session_state.get("pc_hbm_when"), today),
        end, {"domestic": _PC_HBM_CUT}, **_grow)
    lv.hbm_ctl = st.checkbox(
        "Control smuggled foreign HBM", key="pc_hbm",
        help="Close the co-packaging loophole, red-flag guidance and "
             "investigations, from IFP's [package]"
             f"({_CN_SRC_SOURCE_IFP}). China cannot make HBM at scale, so "
             "memory, not lithography, binds its chip output; IFP sizes "
             f"these controls at {_PC_HBM_CUT:.0%} of domestic output. "
             f"**{_hbm_g:.0%}** less domestic compute growth to "
             f"{end.year}. From today unless dated later under "
             "*Advanced*.")
    lv.smug_growth = st.slider(
        "Smuggled chips grow, chips a year past 2027", 0, 100,
        value=_PC_DEFAULTS["pc_smug_growth"], step=5, format="%d%%",
        key="pc_smug_growth",
        help="How fast the number of chips smuggled into China grows "
             "after 2027, with no new enforcement. The default is CTS's "
             "path: smuggling is 1.4% of US-designed chips sold in 2027, "
             "rising half a point a year to 2.9% in 2030, an assumption "
             "CTS gives no source for. Each "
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
    lv.cut_smuggling = st.slider(
        "Cut smuggling to China by", 0, 100,
        value=_PC_DEFAULTS["pc_cut_smuggling"], step=5, format="%d%%",
        key="pc_cut_smuggling",
        help="Due diligence and enforcement against diversion; IFP models "
             "its package as halving smuggling. Smuggled chips are "
             f"~{_smug_share:.0%} "
             "of what China adds at home in 2026–27. The cut comes "
             "off China's domestic compute growth with the other supply "
             "levers, from today unless dated later under *Advanced*.")


def _pc_render_software_levers(lv):
    """The levers on US software and weights reaching China: theft, the open leak, defenses
    that tighten on a schedule, and weight theft. The leak's share of US software progress
    (`_pc_leak_share`) and the absorption time are read a rerun early."""
    _absorb = float(_pc_setting("pc_leak_absorb"))
    st.markdown("**US software reaching China**")
    _s0 = st.session_state.get("_pc_leak_share")
    lv.theft_share = st.slider(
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
    lv.theft_soft = lv.theft_share > 0
    lv.leak_cut = st.slider(
        "Open leak stopped", 0, 100,
        value=_PC_DEFAULTS["pc_leak_cut"], step=5, format="%d%%",
        key="pc_leak_cut", disabled=lv.theft_share >= 100,
        help="Papers, talent moving, conferences: the open ways US "
             "methods reach Chinese labs"
             + (f", about {_s0:.0%} of US software progress today"
                if _s0 else "")
             + ". It runs on the share not stolen, so at 100% stolen "
             "there is nothing left to stop. From today (or the date "
             "under *Advanced*) this share of it stops; China absorbs "
             f"what already leaked over ~{_absorb:g} yr (set under "
             "*Advanced*). 0%: the leak runs at full rate.")
    lv.stop_leak = lv.leak_cut > 0
    lv.vendor_cut = st.checkbox(
        "Stop US data vendors selling to Chinese labs", key="pc_vendor_cut",
        disabled=lv.theft_share >= 100 or lv.leak_cut >= 100,
        help="Expert post-training data, rubrics and RL environments bought "
             "from the US vendors that sell them to US labs. Nothing measures "
             "what they add to China, so it is a judged share of the leak, "
             f"{_pc_setting('pc_vendor_share')}% (set under *Advanced*, with "
             "when it starts and how long China's own vendors take to replace "
             f"them, {_pc_setting('pc_vendor_replace'):g} yr). Data China "
             "already bought keeps its value.")
    lv.sec_sched = st.checkbox(
        "Defenses tighten over time", key="pc_sec_sched",
        help="Security against distillation and US software reaching "
             "China (the leak and theft alike) improves "
             "on a schedule rather than in one cut: from today (or the "
             "date under *Advanced*) a six-month sprint removes "
             f"{_pc_setting('pc_sec_sprint')}% "
             "of each channel, then what is left halves every "
             f"{_pc_setting('pc_sec_halve'):g} "
             "yr. It stacks on the cuts above. The schedule is the same "
             "whatever the US does, so it flatters pacing if faster AI "
             "would speed up security work. Set under *Advanced*.")
    lv.theft_weights = st.checkbox(
        "China steals US model weights", key="pc_theft_weights",
        help="China lifts its frontier to the best model the US has "
             "trained, once or every month after (set under *Advanced*), "
             "then keeps progressing from there. Off, the model assumes "
             "~SL5-secure weights (SL5: RAND's top security level, weights "
             "protected against the most capable state attackers).")


def _pc_render_lever_dates(lv, today, no_pace):
    """*Advanced*: when each control bites, the theft settings and the defenses' schedule."""
    st.markdown("**When the controls bite**")
    _opts = _pc_when_options(today)
    _pc_drop_stale(("pc_dist_when", "pc_leak_when", "pc_remote_when", "pc_smug_when",
                    "pc_legal_when", "pc_hbm_when", "pc_sec_when", "pc_vendor_when"), _opts)
    lv.dist_when = st.select_slider(
        "Distillation cut off", options=_opts,
        value=_PC_DEFAULTS["pc_dist_when"], key="pc_dist_when",
        disabled=not lv.stop_dist,
        help="Enforcement takes time. Until this date China keeps "
             "distilling under the gap-decay law; after it the channel "
             "runs at the share *Share of harvested data stopped* leaves. "
             "Needs the checkbox above.")
    lv.leak_when = st.select_slider(
        "Methods leak cut off", options=_opts,
        value=_PC_DEFAULTS["pc_leak_when"], key="pc_leak_when",
        disabled=not lv.stop_leak,
        help="Until this date the leak runs at full rate; after it "
             "the leaked stock is absorbed over the time set below. "
             "Needs the leak slider above.")
    lv.leak_absorb = st.slider(
        "Years to absorb what already leaked", 0.0, 3.0,
        value=float(_PC_DEFAULTS["pc_leak_absorb"]), step=0.25,
        format="%.2g yr", key="pc_leak_absorb",
        disabled=not lv.stop_leak and no_pace,
        help="After the leak is cut, or once the US slows, diffusion "
             "fades linearly over this long to the share left, as "
             "China works through the methods it already has; a "
             "paced US leaks new ones at its pace. 0 stops it at "
             "once.")
    lv.remote_when = st.select_slider(
        "Remote access cut off", options=_opts,
        value=_PC_DEFAULTS["pc_remote_when"], key="pc_remote_when",
        disabled=not lv.cut_remote,
        help="China's compute grows on the export-control band until "
             "this date, then takes the setback. The setback is the gap "
             "to the domestic cluster on that date, so a later cut costs "
             "more to regrow only while clusters abroad outgrow domestic "
             "ones. Needs the remote-access slider above.")
    lv.smug_when = st.select_slider(
        "Smuggling cut starts", options=_opts,
        value=_PC_DEFAULTS["pc_smug_when"], key="pc_smug_when",
        disabled=not lv.cut_smuggling,
        help="Due diligence and enforcement take time to stand up. "
             "Needs the smuggling slider above.")
    lv.legal_when = st.select_slider(
        "Legal sales stop", options=_opts,
        value=_PC_DEFAULTS["pc_legal_when"], key="pc_legal_when",
        disabled=not lv.cut_legal,
        help="The date licences stop being granted. Needs the "
             "legal-sales slider above.")
    lv.hbm_when = st.select_slider(
        "HBM controls start", options=_opts,
        value=_PC_DEFAULTS["pc_hbm_when"], key="pc_hbm_when",
        disabled=not lv.hbm_ctl,
        help="Needs the HBM checkbox above.")
    st.caption("All default to *Now*, which is what the levers on "
               "their own mean. Moving a slider right buys China more "
               "time on that channel before it closes.")
    st.divider()
    st.markdown("**Theft**")
    _pc_drop_stale(("pc_theft_when", "pc_wt_when"), _opts)
    lv.theft_when = st.select_slider(
        "Software theft starts", options=_opts,
        value=_PC_DEFAULTS["pc_theft_when"], key="pc_theft_when",
        disabled=not lv.theft_soft,
        help="Needs the theft slider above.")
    lv.theft_realloc = st.slider(
        "Training compute after moving research compute", 1.0, 10.0,
        value=float(_PC_DEFAULTS["pc_theft_realloc"]), step=0.5,
        format="%.2gx", key="pc_theft_realloc",
        disabled=not lv.theft_soft,
        help="With the US's methods in hand China needs fewer of its "
             "own experiments, so it trains on more of its compute, "
             "on the stolen share. 2.5× moves all of Takeoff's "
             "experiment and agent compute into training; 10×"
             "assumes training is a tenth of R&D compute today.")
    lv.wt_when = st.select_slider(
        "Weight theft", options=_opts,
        value=_PC_DEFAULTS["pc_wt_when"], key="pc_wt_when",
        disabled=not lv.theft_weights,
        help="Needs the weight-theft checkbox above.")
    _pc_drop_stale(("pc_wt_mode",), _PC_WT_MODES)
    lv.wt_mode = st.selectbox(
        "Weights stolen", _PC_WT_MODES,
        index=_PC_WT_MODES.index(_PC_DEFAULTS["pc_wt_mode"]),
        key="pc_wt_mode", disabled=not lv.theft_weights,
        help="Once: China gets that month's best US model and "
             "carries on from it. Ongoing: it gets every new one.")
    st.divider()
    st.markdown("**US data vendors**")
    lv.vendor_when = st.select_slider(
        "Vendor sales stop", options=_opts,
        value=_PC_DEFAULTS["pc_vendor_when"], key="pc_vendor_when",
        disabled=not lv.vendor_cut,
        help="Until this date Chinese labs keep buying US expert data "
             "and RL environments. Needs the checkbox above.")
    lv.vendor_share = st.slider(
        "Vendors' share of US software reaching China", 5, 60,
        value=_PC_DEFAULTS["pc_vendor_share"], step=5, format="%d%%",
        key="pc_vendor_share", disabled=not lv.vendor_cut,
        help="The share of the leak that is bought data rather than "
             "papers and people. Unmeasured: 10-50% is the plausible "
             "range, 25% the middle.")
    lv.vendor_replace = st.slider(
        "Years for China's own vendors to replace them", 0.5, 5.0,
        value=float(_PC_DEFAULTS["pc_vendor_replace"]), step=0.5,
        format="%.2g yr", key="pc_vendor_replace", disabled=not lv.vendor_cut,
        help="The lost share returns linearly over this long as Chinese "
             "vendors catch up. 1.5 yr is the 12-18 months a data "
             "vendor's brief assumes; 5 yr is close to a lasting cut.")
    st.divider()
    st.markdown("**Defenses that tighten over time**")
    lv.sec_when = st.select_slider(
        "Defenses start", options=_opts,
        value=_PC_DEFAULTS["pc_sec_when"], key="pc_sec_when",
        disabled=not lv.sec_sched,
        help="When the sprint begins. Needs the checkbox above.")
    lv.sec_sprint = st.slider(
        "Removed by the six-month sprint", 0, 90,
        value=_PC_DEFAULTS["pc_sec_sprint"], step=5, format="%d%%",
        key="pc_sec_sprint", disabled=not lv.sec_sched,
        help="Share of each channel the first six months of work "
             "remove. 50% is the ambitious case: half gone six "
             "months in.")
    lv.sec_halve = st.slider(
        "Then what is left halves every", 0.5, 5.0,
        value=float(_PC_DEFAULTS["pc_sec_halve"]), step=0.5,
        format="%.2g yr", key="pc_sec_halve", disabled=not lv.sec_sched,
        help="After the sprint, the channel halves this often. 1 yr "
             "is the ambitious case; slower security work is a "
             "longer halving time.")
    _pc_drop_stale(("pc_sec_on",), _PC_SEC_ON_OPTIONS)
    lv.sec_on = st.selectbox(
        "Defenses apply to", _PC_SEC_ON_OPTIONS,
        index=_PC_SEC_ON_OPTIONS.index(_PC_DEFAULTS["pc_sec_on"]),
        key="pc_sec_on", disabled=not lv.sec_sched,
        help="Distillation defenses (API controls, output monitoring) "
             "can't reach ideas that diffuse through papers and "
             "vendors, so the two can be set apart. On US software "
             "they shrink the leak and the share stolen alike; "
             "weight theft is untouched.")


def _pc_render_buildout_settings(lv):
    """*Advanced*: any other slowdown of China's buildout, the DUVi fleet without servicing,
    and what 10x more training compute buys."""
    st.divider()
    st.markdown("**Any other slowdown of China's buildout**")
    lv.dom_slow_user = st.slider(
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
    lv.duv_decay = st.slider(
        "Advanced-fab DUVi capacity lost per year", 0,
        _DUV_SERVICE_DECAY_MAX, value=_PC_DEFAULTS["pc_duv_decay"],
        step=1, format="%d%%", key="pc_duv_decay",
        disabled=not lv.duv_service,
        help="A judgment, not the report's: CTS says a servicing ban "
             "would degrade the fleet but gives no rate. Low values "
             "assume China self-services and cannibalizes its legacy "
             "fleet for parts; high ones that lasers and stages go down "
             "without foreign consumables. Needs the checkbox above.")
    lv.duv_wafer = st.slider(
        "Share of China's AI chip output limited by 7nm wafers, "
        f"{int(_DUV_WAFER_BY)}", 0,
        100, value=_PC_DEFAULTS["pc_duv_wafer"], step=5,
        format="%d%%", key="pc_duv_wafer", disabled=not lv.duv_service,
        help="The rest is limited by HBM supply. This share is bound "
             "by advanced-fab wafer capacity (CTS names the non-HBM "
             "Ascend 950PR), so every scanner those fabs lose costs it "
             "output at once; the HBM-limited rest loses output only "
             "once the shrunken fleet falls below it. It runs from "
             f"{_DUV_WAFER_SHARE_NOW:.0%} in mid-"
             f"{int(_DUV_WAFER_FROM)} to this share in mid-"
             f"{int(_DUV_WAFER_BY)}, held after. The default is CTS's "
             "compute paper: chips that cannot get HBM ship with other "
             "memory, so HBM never limits chip count and all output is "
             "wafer-bound. Today's share is a judgment: no source splits "
             "China's output this way. Needs the checkbox above.")
    lv.duv_growth = st.slider(
        "Growth of China's AI chip output (×/yr, median)",
        *_DUV_CN_OUTPUT_GROWTH_RANGE,
        value=_PC_DEFAULTS["pc_duv_growth"], step=0.1, format="×%.1f",
        key="pc_duv_growth", disabled=not (lv.duv_ban or lv.duv_service),
        help="How fast China's real output, in H100e, grows toward the "
             "lithography ceiling. The import ban bites only once output "
             "reaches the banned ceiling, so this rate decides how soon "
             "it matters. The default is the rate of CTS's "
             "no-new-controls path to 2030. Epoch and SemiAnalysis put "
             "Ascend unit growth at ×1.3–2.7/yr for 2026–27, with per-chip "
             "performance rising on top. Needs a DUVi checkbox above.")
    st.divider()
    st.markdown("**What compute buys**")
    _pc_drop_stale(("pc_payoff",), _PC_PAYOFF_OPTIONS)
    _pf, _, _pr = _pc_payoff_fit(load_eci_compute(mtime=_eci_mtime()))
    _pi = _pc_compute_payoff(_pf, _pr, "ifp")
    lv.payoff_label = st.radio(
        "Capability from 10× more training compute",
        list(_PC_PAYOFF_OPTIONS),
        index=list(_PC_PAYOFF_OPTIONS).index(
            _PC_DEFAULTS["pc_payoff"]),
        key="pc_payoff",
        help=f"Our fit on frontier-grade models gives ~{_pf:.1f} ECI "
             f"(~{_pf / _pr * 12:.0f} months of US progress at "
             f"{_pr:.1f} ECI a year) per 10×; IFP's lead model "
             f"gives {_PC_IFP_MO_PER_OOM:g} months (~{_pi:.0f} ECI) before "
             "distillation. Neither is settled, so the default is "
             "their average. China's total pace still matches its "
             "observed slope, so this changes what the chip levers "
             f"buy (about {_pi / _pf:.1f}× as much at IFP's value "
             "as at ours), not the catch-up without them.")


def _pc_render_china_levers(today, horizon, levers_box, advanced_box, no_pace):
    """Every policy lever on China, into `levers_box`, their finer settings into
    `advanced_box` (its own expander when None); returns their values as one namespace."""
    lv = SimpleNamespace()
    end = horizon if horizon is not None else _PC_HORIZON
    with levers_box:
        _pc_render_access_levers(lv, no_pace)
        _pc_render_chip_levers(lv, today, end)
        _pc_render_software_levers(lv)
        with (advanced_box if advanced_box is not None
              else st.expander("Advanced")):
            _pc_render_lever_dates(lv, today, no_pace)
            _pc_render_buildout_settings(lv)
    return lv


def _pc_render_cut_note(box, tk, tk_free, eq, moved, banned):
    """Under the plan: the pacing plan its compute changes and bans come nearest, or why
    there is none."""
    _m1 = np.median(tk['paths'], axis=0)
    with box if box is not None else st.container():
        if float(np.sum(_m1 - np.median(tk_free['paths'], axis=0)[:len(_m1)])) >= 0:
            st.caption("These changes do not slow the US, so no "
                       "pacing plan matches them.")
        elif eq is None:
            st.caption("Too little of the run is left after the date to "
                       "fit a pacing plan to it.")
        else:
            _pc_cut_plan_note(eq, moved, banned)


def _pc_store_leak_share(today, payoff_label, pure, inno, soft, us_rate_s):
    """The leak's share of US software progress, for the leak slider's help (drawn above, so
    it reads this a rerun late)."""
    _cal = _cn_tk_calibration(_eci_mtime(), _cn_src_mtime(law=False), payoff_label)
    _hist = _tk_hist_compute(today)
    st.session_state["_pc_leak_share"] = (
        _cn_tk_leak(_cal, _hist)[0] if _cal is not None and _hist is not None
        else float((0.5 * (inno[0] + inno[1]) - 0.5 * (pure[0] + pure[1]))
                   / max(float(np.median(soft * us_rate_s)), 1e-9)))


def _pc_state_rows(*, header, caps, level_s, traj0, grid0, t_pause_s, chan, us_fr,
                   us_lag_d, tk, us_best, us_rate, pause_d):
    """The state-of-play table at the pacing date: compute from the race's own projection
    (`caps`), capability from the chart's sampled ECI paths, the METR horizon from the
    ECI->METR bridge. Domestic-only China is the same paths less the compute the sites
    abroad bought (floored at 0), so the two Chinese rows agree."""
    def _state_row(label, eci_s, behind=None):
        e10, e50, e90 = (float(np.nanpercentile(eci_s, q))
                         for q in (10, 50, 90))
        c = caps.get(label)
        return {
            header: label,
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
        """When the chart's US line reaches `score`: the recorded frontier (releases at
        their training date, internal models under `pc_internal`) where it covers it, the
        median Takeoff path or the panel's own climb beyond."""
        pts = sorted([(d - timedelta(days=us_lag_d), sc) for d, sc, _n in us_fr]
                     + _pc_internal_pts())
        pts = [p for i, p in enumerate(pts) if all(p[1] > q[1] for q in pts[:i])]
        if score <= pts[-1][1]:
            return _ecg_frontier_date_at_score(pts, score)
        if tk is not None:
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

    cn_pause_s = _pc_at_years(traj0, grid0, t_pause_s)
    rows = [_state_row(_DC_CTY_US, level_s),
            _state_row(_DC_CTY_CN_ACCESS, cn_pause_s, _behind_us(cn_pause_s))]
    if 'compute_domestic' in chan:
        dom_pause_s = _pc_at_years(
            traj0 - np.maximum(chan['compute'] - chan['compute_domestic'], 0.0),
            grid0, t_pause_s)
        rows.append(_state_row(_DC_CTY_CN_DOMESTIC, dom_pause_s,
                               _behind_us(dom_pause_s)))
    return rows


def _pc_card_texts(*, paused, unpaced, lever, d_pause_v, lvl50, pace, pace_wins, run_days,
                   timing_label, us_lag_d, cn_lag_d, cnp_used, tk, us_rate, pure, inno):
    """The first card's label, the plan and clock on its hover, and how the two paths are
    built, on the months card's hover."""
    _mo = run_days // 30
    clock = {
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
    if cnp_used:
        clock += _PC_SCALE_SENS
    method = (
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
           if cnp_used else
           "China runs on its own innovation "
           + (f"({pure[0]:.0f}–{pure[1]:.0f} ECI/yr)" if pure else
              f"({inno[0]:.0f}–{inno[1]:.0f} ECI/yr)")
           + " plus compute, with diffusion and distillation fading as set in "
             "the sidebar."))
    card1 = ("China reaches paused US frontier" if paused
             else f"China catches the US (with the {lever})" if lever == "plan" and unpaced
             else f"China catches the US ({lever})" if unpaced and lever
             else "China catches the US (no pacing)" if unpaced
             else "China catches the paced US")
    setup = ((f"The US pauses in {d_pause_v:%b %Y} at ECI ~{lvl50:.0f}"
              if paused else
              f"The US runs at {pace:.0%} of its pace from {d_pause_v:%b %Y}, "
              f"at ECI ~{lvl50:.0f} then" if not pace_wins else
              f"The US runs on {len(pace_wins)} pacing phase"
              + ("s" if len(pace_wins) > 1 else "")
              + f" from {d_pause_v:%b %Y}, at ECI ~{lvl50:.0f} then")
             + ". ")
    return card1, setup, clock, method


def _pc_crossing_cards(*, crossed, share_x, yr_all, anchor_d, off_cn, t_pause_s, today,
                       cn_lag_d, yr_end, paused, unpaced, pause_d, card1, setup, clock,
                       method):
    """The crossing date, chance of crossing by *Project through* and time-to-surpass cards,
    (label, value, delta, help) each; and
    the 10th/50th/90th-percentile crossing dates on the sidebar's clock, the median months
    to surpass and the share of samples already level by the pacing date. Months are
    trained against trained whatever the clock, matched per sample, so China's release lag
    nets out; a sample level before the pacing starts counts 0."""
    _bar = "the paused US frontier" if paused else "the paced US frontier"
    _start = "pause" if paused else "pacing"
    v10 = v50 = v90 = None
    s50 = None
    st.session_state.pop("_pc_surpass_mo", None)
    ahead = 0.0
    if crossed:
        def _pdate(q):
            y = float(np.percentile(yr_all, q))
            return anchor_d + timedelta(days=y * 365.25) if np.isfinite(y) else None
        d10, d50, d90 = (_pdate(q) for q in (10, 50, 90))
        v10, v50 = d10 + off_cn, d50 + off_cn
        v90 = d90 + off_cn if d90 is not None else None
        _floor = np.maximum(t_pause_s * 365.25, (today - anchor_d).days)
        _delta_mo = ((yr_all * 365.25 - _floor) - cn_lag_d) / 30.44
        ahead = float(np.mean(_delta_mo <= 0))
        _delta_mo = np.maximum(_delta_mo, 0.0)
        s10, s50, s90 = (float(np.percentile(_delta_mo, p))
                         for p in (10, 50, 90))
        # Unrounded, for tests: the card reads to a tenth of a year.
        st.session_state["_pc_surpass_mo"] = s50
        _past = f"past {yr_end}"
        cards = [
            (card1, f"{v50:%b %Y}",
             f"{v10:%b %Y} – {f'{v90:%b %Y}' if v90 else _past} (80%)",
             setup + clock),
            ("Time for China to surpass", f"~{_pc_span(s50)}",
             f"{_pc_span(s10)} – "
             + (_pc_span(s90) if np.isfinite(s90) else _past) + " (80%)",
             method)]
        if ahead >= 0.5:
            # China is level by the pacing start (stolen weights, a late pause): no
            # catch-up to date.
            cards = [
                (card1, f"Before the {_start}",
                 f"{ahead:.0%} of samples level by the {_start}",
                 setup + "China's trained frontier is already level with the US's "
                 f"by the {_start} in most samples, so there is no catch-up to date: "
                 "check China's level today under Takeoff's *China's takeoff* "
                 "settings. " + clock),
                ("Time for China to surpass", "Already level",
                 f"{ahead:.0%} of samples", method)]
    else:
        _left = max((datetime(yr_end, 12, 31) - max(pause_d, today)).days
                    / 30.44, 0.0)
        cards = [
            (card1, f"After {yr_end}", f"{share_x:.0%} of samples by {yr_end}",
             setup + f"Fewer than half the samples see China reach {_bar} "
             f"by the end of {yr_end}. " + clock),
            ("Time for China to surpass", f"> {_pc_span(_left, 0)}",
             "widen Project through" if unpaced
             else "pace the US harder or widen Project through", method)]
        if _left <= 0:
            cards[1] = ("Time for China to surpass", f"{_start.title()} after {yr_end}",
                        "move the date earlier or widen Project through", method)
    _pct = ("<1%" if 0 < share_x < 0.005 else ">99%" if 0.995 <= share_x < 1
            else f"{share_x:.0%}")
    cards.insert(1, (
        f"Chance China surpasses by {yr_end}EOY", _pct, "of samples",
        f"Share of samples in which China's trained frontier reaches {_bar} by the "
        f"end of {yr_end} (*Project through*), a sample already level by the "
        f"{_start} counted. " + clock))
    return cards, v10, v50, v90, s50, ahead


def _pc_run_note(years, years_base, cn_run_mo, us_run_mo, cn_gain):
    """The footnoted line on a longer Chinese run: what it buys and its net effect on the
    crossing."""
    _both = np.isfinite(years) & np.isfinite(years_base)
    _net = float(np.median((years - years_base)[_both])) * 12 \
        if _both.any() else 0.0
    _xtra = cn_run_mo - us_run_mo
    _mos = f"{_xtra} month" + ("s" if _xtra != 1 else "")
    return (
        f"<b>{cn_run_mo}-month Chinese run</b> (<i>Advanced</i>): "
        f"×{cn_run_mo / us_run_mo:.1f} the compute in one model against "
        f"{_mos} of extra training, for a net "
        f"<b>{_pc_span(abs(_net))} {'later' if _net > 0 else 'earlier'}</b> than "
        f"matching the bar's {us_run_mo} months.",
        ("the compute in one model", f"Worth +{cn_gain:.1f} ECI, or "
                                     f"{_xtra - _net:.1f} months of China's "
                                     "climb."),
        (f"{_mos} of extra training", "On the chart China's fan therefore starts "
                                      "that much after its last actual model, "
                                      "and that much higher."))


def _pc_assumption_lines(today, lv, cuts, cc, teach50):
    """Each compute and distillation lever's state in words, for the breakdown's "these
    settings" hover: (compute line, distillation line, median setback window, median
    setback OOM). Each run draws its own setback; the words quote the median."""
    _when_r = _pc_since(cuts.d_remote, today)
    _dom_hi = cc.g_hi if cc.g_dom_hi is None else cc.g_dom_hi
    _dom_lo = cc.g_lo if cc.g_dom_hi is None else cc.g_dom_lo
    _slow = (f"; domestic buildout slowed {cuts.dom_slow_pct}%"
             + (f" ({cuts.supply_txt})" if cuts.supply else "")
             if cuts.dom_slow_pct or cuts.supply else "")
    cd_med = (None if cc.comp_dead is None else
              (cc.comp_dead[0], float(np.median(cc.comp_dead[1]))))
    dl_med = float(np.median(cc.dlvl_oom))
    if cc.comp_dead is not None and lv.cut_remote < 100:
        asm_comp = (f"Compute: from {_when_r}, a {lv.cut_remote}% cut to "
                    f"remote access sets the largest run back ~{dl_med:.2f} "
                    "OOM (median: the smaller of the cut and the gap to the "
                    "largest domestic cluster), "
                    f"~{cd_med[1] - cd_med[0]:.1f} yr to regrow "
                    f"(remote-access slider{_slow}).")
    elif cc.comp_dead is not None:
        asm_comp = (f"Compute: from {_when_r}, falls back ~{dl_med:.1f} OOM "
                    "(median; it depends on how much of the Johor campus "
                    "China could use) to the largest domestic cluster, "
                    f"~{cd_med[1] - cd_med[0]:.1f} yr to regrow at the "
                    f"domestic buildout's ×{10 ** cc.g_regrow:.1f}/yr "
                    f"(remote-access slider{_slow}).")
    elif lv.cut_remote >= 100:
        asm_comp = (f"Compute: domestic pace only from {_when_r}, "
                    f"×{10 ** _dom_lo:.1f}–{10 ** _dom_hi:.1f}/yr "
                    f"(remote-access slider{_slow}).")
    else:
        asm_comp = (f"Compute: keeps growing ×{10 ** cc.g_lo:.1f}–"
                    f"{10 ** cc.g_hi:.1f}/yr (export-control band{_slow}).")
    if lv.stop_dist:
        _dcut = (f" by {lv.dist_cut}% of harvested data, keeping "
                 f"{lv.dist_keep:.0%} of the channel" if lv.dist_keep else "")
        asm_dist = (f"Distillation: cut today{_dcut} (checkbox)."
                    if cuts.d_dist <= today
                    else f"Distillation: cut {cuts.d_dist:%b %Y}{_dcut} (checkbox); "
                         "the gap-decay law until then.")
    elif lv.withhold:
        asm_dist = ("Distillation: release freeze from pause-run start "
                    "(checkbox): the teacher is the last pre-freeze release "
                    f"(ECI ~{teach50:.0f}), so it dries up well below the bar.")
    else:
        asm_dist = ("Distillation: the paused frontier itself stays "
                    "queryable, fading only as China closes the gap.")
    if lv.sec_sched:
        _sec_what = {"Distillation only": "distillation",
                     "US software only": "US software reaching China"}.get(
                         lv.sec_on, "distillation and US software reaching "
                                    "China")
        asm_dist += (" Defenses tighten from "
                     + _pc_since(cuts.d_sec, today)
                     + f": a six-month sprint removes {lv.sec_sprint}% of "
                     f"{_sec_what}, then what is left halves every "
                     f"{lv.sec_halve:g} yr (checkbox).")
    return asm_comp, asm_dist, cd_med, dl_med


def _pc_eci_hover(off_cn):
    """A frontier dot's tooltip: name and ECI, then the release date when the chart's clock
    puts the dot off it."""
    return (lambda d, s, n: f"<b>{pretty(n)}</b> · ECI {s:.0f}"
            + (f"<br>released {d:%b %Y}" if off_cn.days else ""))


_PC_US_PROJ_LINE = dict(color='#1450A3', width=2.5, dash='dash')


def _pc_add_us_lines(fig, *, today, x_end, clk, us_fr, us_best, anchor_d, grid_yrs,
                     us_tr_grid, lvl50, paused, tk, date_of, tp50):
    """The US on the race chart: the actual frontier (releases at their training date,
    internal models at first internal use, running max only), then the median of the
    per-sample bar China is crossed against, monthly from the climb to the pacing date on,
    and its 80% range from today."""
    _hover = _pc_eci_hover(clk.off_cn)
    _us_pts = sorted(
        [(d + clk.off_us_rel, s, _hover(d, s, n)) for d, s, n in us_fr]
        + [(d + clk.off_us, s, f"<b>{n}</b> · ECI {s:.0f}<br>internal use {d:%b %Y}")
           for d, s, n in _pc_internal_pts(names=True)])
    _us_act = [p for i, p in enumerate(_us_pts)
               if all(p[1] > q[1] for q in _us_pts[:i])]
    fig.add_trace(go.Scatter(
        x=[x for x, s, h in _us_act], y=[s for x, s, h in _us_act],
        mode='lines+markers', line=dict(color='#1F77B4', width=1.5),
        marker=dict(size=4, color='#1F77B4', line=dict(color='white', width=0.5)),
        text=[h for x, s, h in _us_act],
        hoverinfo='text', name='US (actual)'))
    # The sim's months start at China's anchor; the climb is drawn from the last
    # actual point (a release or an internal model) to the months after it, so it
    # joins the actual line and never runs back in time.
    t0_us = max(us_best[0] + clk.off_us_rel, anchor_d + clk.off_us)
    _us_last = _us_act[-1][:2]
    d_pause_v = clk.d_pause_v
    _ck = [i for i, t in enumerate(grid_yrs)
           if t < tp50 and date_of(t) > max(t0_us, _us_last[0])]
    if d_pause_v > t0_us:
        _cx = ([_us_last[0]] + [date_of(grid_yrs[i]) for i in _ck]
               + [d_pause_v])
        _cy = ([_us_last[1]] + [float(np.median(us_tr_grid[:, i])) for i in _ck]
               + [lvl50])
        fig.add_trace(go.Scatter(
            x=_cx, y=_cy, mode='lines',
            line=_PC_US_PROJ_LINE, name='US, projected', legendgroup='us_proj',
            showlegend=False, hoverinfo='skip'))
    _bk = [i for i, t in enumerate(grid_yrs)
           if date_of(t) >= today + clk.off_us and date_of(t) <= x_end]
    if tk and len(_bk) > 1:
        _bx = [date_of(grid_yrs[i]) for i in _bk]
        _blo = [float(np.percentile(us_tr_grid[:, i], 10)) for i in _bk]
        _bhi = [float(np.percentile(us_tr_grid[:, i], 90)) for i in _bk]
        fig.add_trace(go.Scatter(
            x=_bx + _bx[::-1], y=_bhi + _blo[::-1], mode='lines',
            fill='toself', fillcolor='rgba(31,119,180,0.10)',
            line=dict(width=0), hoverinfo='skip', name='US, 80% range'))
    if paused:
        fig.add_trace(go.Scatter(
            x=[max(d_pause_v, t0_us), x_end], y=[lvl50, lvl50], mode='lines',
            line=_PC_US_PROJ_LINE, name='US, projected', legendgroup='us_proj', hoverinfo='skip'))
    else:
        _pk = [i for i, t in enumerate(grid_yrs)
               if t >= tp50 and d_pause_v + timedelta(
                   days=(t - tp50) * 365.25) <= x_end]
        _px = [d_pause_v + timedelta(days=(grid_yrs[i] - tp50) * 365.25)
               for i in _pk]
        _py = [float(np.median(us_tr_grid[:, i])) for i in _pk]
        fig.add_trace(go.Scatter(
            x=_px, y=_py, mode='lines',
            line=_PC_US_PROJ_LINE, name='US, projected', legendgroup='us_proj', hoverinfo='skip'))


def _pc_add_us_free_line(fig, *, us, chg, lever, plan_rules, review, limit, cap, off_us,
                         grid_yrs, x_end, date_of, lag=None):
    """Where the US would be with no pacing and no lever, dotted, from the first change in
    its pace; returns its legend name."""
    free_name = ('US, no pacing' if lever is None else f'US, no {lever}'
                 if not chg else 'US, no plan')
    if chg or lever:
        _d0 = min([d for d, _ in chg[:1]] + [d for d, _ in plan_rules]
                  + ([review[0]] if review else [])
                  + ([limit[0]] if limit else []) + ([cap[0]] if cap else [])
                  + ([lag[0]] if lag else [])) + off_us
        _uk = [i for i, t in enumerate(grid_yrs)
               if _d0 <= date_of(t) <= x_end]
        if len(_uk) > 1:
            _un = np.median(us.trained_free(np.broadcast_to(
                grid_yrs[_uk], (us.n_s, len(_uk)))), axis=0)
            _ux = [date_of(grid_yrs[i]) for i in _uk]
            fig.add_trace(go.Scatter(
                x=_ux, y=[float(v) for v in _un], mode='lines',
                line=dict(color='#1F77B4', width=2, dash='dot'),
                name=free_name, hoverinfo='skip'))
    return free_name


def _pc_add_pace_rules(fig, rules, off_us, off_cn, today, x_end):
    """Every change in the US pace or compute, a thin purple rule labelled at the foot of
    the plot; a label steps up a row when it would run into an earlier one."""
    _span = max((x_end - datetime(2024, 1, 1)).days, 1)
    _row_end = []
    for _d, _txt in sorted(rules, key=lambda r: r[0]):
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


def _pc_add_milestone_marks(fig, us_ms, cn_ms, date_of, cn_date, x_end):
    """Each side's automated coder and RSI: the median date at the median level, which both
    sides share, so a milestone's two marks sit level
    (`test_milestone_marks_sit_at_the_shared_level`); no on-chart text, the hover and the
    table say it. One grey legend key per shape."""
    for side, marks, to_date, color, at in (
            ("US", us_ms, date_of, '#1F77B4', "from the Takeoff tab"),
            ("China", cn_ms, cn_date, '#D62728', "the level the US got it at")):
        for _ms_name, (_ms_t, _ms_e) in marks.items():
            _d = to_date(_ms_t)
            if _d > x_end:
                continue
            fig.add_trace(go.Scatter(
                x=[_d], y=[_ms_e], mode='markers',
                marker=dict(symbol=_PC_MS_SYMBOL[_ms_name], size=13,
                            color=color, line=dict(color='white', width=1)),
                showlegend=False,
                hovertemplate=(f"<b>{side} {_ms_name}</b><br>%{{x|%b %Y}} (median)"
                               f"<br>at ECI ~{_ms_e:.0f}, {at}"
                               "<extra></extra>")))
    for _ms_name in [k for k in _PC_MS_SYMBOL if k in us_ms or k in cn_ms]:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers', name=_ms_name,
            marker=dict(symbol=_PC_MS_SYMBOL[_ms_name], size=11,
                        color='#888888'), hoverinfo='skip'))


def _pc_add_china_lines(fig, *, cn_fr, off_cn, traj, traj_free, grid_d, grid0, keep,
                        cn_date, x_end):
    """China on the race chart: the actual frontier, the sim's median and one 80% band, and,
    dotted where the settings move China off it, China if the US kept going and nothing
    were done (`traj_free`)."""
    _hover = _pc_eci_hover(off_cn)
    fig.add_trace(go.Scatter(
        x=[d + off_cn for d, s, n in cn_fr], y=[s for d, s, n in cn_fr],
        mode='lines+markers', line=dict(color='#D62728', width=1.5),
        marker=dict(size=4, color='#D62728', line=dict(color='white', width=0.5)),
        text=[_hover(d, s, n) for d, s, n in cn_fr],
        hoverinfo='text', name='China (actual)'))
    pct = _pctiles(traj, (10, 25, 50, 75, 90))
    xs = [grid_d[i] for i in keep]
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
    _nl50 = np.median(traj_free, axis=0)
    _keep0 = ([i for i, y in enumerate(grid0) if cn_date(y) <= x_end]
              if not np.allclose(traj_free, traj, atol=0.05) else [])
    _nlx = [cn_date(grid0[i]) for i in _keep0]
    _nly = [float(_nl50[i]) for i in _keep0]
    if _keep0:
        fig.add_trace(go.Scatter(
            x=_nlx, y=_nly,
            mode='lines', line=dict(color='#D62728', width=2, dash='dot'),
            name='China if the US kept going', hoverinfo='skip'))


def _pc_add_crossing(fig, *, v10, v50, v90, x_end, cross50, share_x, yr_end, paused,
                     pace, pace_wins, s50, d_pause_v):
    """The 80% crossing window as a neutral bracket through the median crossing's diamond."""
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
        f"80% of samples: {v10:%b %Y} – "
        + (f"{v90:%b %Y}" if v90 else f"after {yr_end}") + "<br>"
        f"{share_x:.0%} of samples by the end of {yr_end}<br>"
        f"At ECI ~{cross50:.0f}, "
        + ("the paused US frontier" if paused else
           "where the paced US stands by then" if pace_wins else
           f"where the {pace:.0%}-paced US stands by then")
        + f"<br>~{_pc_span(s50, 0)} after the "
        + ("pause" if paused else "pacing starts")
        + f" ({d_pause_v:%b %Y})<extra></extra>")
    fig.add_trace(go.Scatter(
        x=[v50], y=[cross50], mode='markers',
        marker=dict(symbol='diamond', size=13, color='#D62728',
                    line=dict(color='white', width=1.5)),
        name='Median crossing', hovertemplate=_x_hover))


def _pc_pause_layout(fig, *, free_name, timing_label, us_fr, cn_fr, anchor_eci, off_cn,
                     x_end):
    """The race chart's axes, legend order and gap hover. The y-axis stops
    `_PC_ECI_VIEW_PAST_ULTRA` above ultraintelligence, as a Takeoff runaway puts the bands
    in the hundreds; with one dotted line but not the other, a blank key holds the missing
    one's slot, so each country keeps its own legend row."""
    _xtitle = {"Data center construction": "Training runs start",
               "Training run finished": "Training runs finish",
               "Model release": "Model releases"}[timing_label]
    _lows = [sc for d, sc, _n in us_fr + cn_fr if d >= datetime(2024, 1, 1)]
    _y_rng = [min(_lows or [anchor_eci]) - 5, _tk_ultra_eci() + _PC_ECI_VIEW_PAST_ULTRA]
    fig.update_layout(
        height=540, plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=55, r=20, t=20, b=40), font=dict(color='#222222'),
        # Below the plot, four to a row: US, China, then the marks.
        legend=dict(font=dict(size=12, color='#222'), orientation='h',
                    x=0, y=-0.14, xanchor='left', yanchor='top',
                    entrywidth=(0.25 if any(
                        t.name in (free_name, 'China if the US kept going')
                        for t in fig.data) else 1 / 3),
                    entrywidthmode='fraction',
                    traceorder='normal'),
        xaxis=dict(gridcolor='rgba(0,0,0,0.12)', title_text=_xtitle,
                   range=[datetime(2024, 1, 1) + off_cn, x_end],
                   tickfont=dict(color='#222'), title_font=dict(color='#222')),
        yaxis=dict(title_text="Frontier ECI score", gridcolor='rgba(0,0,0,0.12)',
                   range=_y_rng,
                   tickfont=dict(color='#222'), title_font=dict(color='#222')))
    _rank = {'US (actual)': 1, 'US, projected': 2, free_name: 3,
             'US, 80% range': 4, 'China (actual)': 5,
             'China, projected': 6, 'China if the US kept going': 7,
             'China, 80% range': 8, 'automated coder': 9, 'RSI': 10,
             '80% crossing window': 11, 'Median crossing': 12}
    _cf = {free_name, 'China if the US kept going'}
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


def _pc_milestone_rows(ms_years, date_of, cn_date, x_end, yr_end, paused):
    """The milestone table under the chart, on its own dating (the US's marks on the pacing
    clock, China's on its release-dated grid brought back to training), so both are trained
    models; the gap is read off the two median dates the row shows."""
    def _ms_dates(yrs, to_date):
        """10th, 50th, 90th percentile dates; None past the chart's end."""
        q = [float(np.percentile(yrs, p)) for p in (10, 50, 90)]
        return [to_date(t) if np.isfinite(t) and to_date(t) <= x_end else None
                for t in q]

    def _ms_cell(d):
        if d[1] is None:
            return f"after {yr_end}"
        return (f"{d[1]:%b %Y} ({d[0]:%b %Y} – "
                + (f"{d[2]:%b %Y}" if d[2] else f"after {yr_end}") + ")")

    def _ms_gap(du, dc):
        if du is None and dc is None:
            return f"Neither by {yr_end}"
        if dc is None:
            return f"US only, by {yr_end}"
        if du is None:
            return f"China only, by {yr_end}"
        mo = round(((dc.year - du.year) * 12 + dc.month - du.month))
        if mo == 0:
            return "Same month"
        return f"China {_pc_span(abs(mo), 0)} {'later' if mo > 0 else 'earlier'}"

    rows = []
    for _ms_name, (_lvl, _yu, _yc) in ms_years.items():
        du = _ms_dates(_yu, date_of)
        dc = _ms_dates(_yc, cn_date)
        rows.append({
            "Milestone": _ms_name[0].upper() + _ms_name[1:],
            "At ECI": f"~{np.nanmedian(_lvl):.0f}",
            "US (median, 80%)": ("paused" if paused and du[1] is None
                                 else _ms_cell(du)),
            "China (median, 80%)": _ms_cell(dc),
            "Gap": _ms_gap(du[1], dc[1]),
        })
    return rows


def _pc_lead_card(compute_info):
    """The third card: the US compute lead when China catches up, or at the end of *Project
    through*, off the ratio table's own paths; None without one."""
    _lead = _pc_compute_lead(compute_info)
    if _lead is None:
        return None
    _r, _rd, _rx = _lead
    _fx = (lambda v: f"{v:.1f}×" if v < 10 else f"{v:,.0f}×")
    _band = _pc_compute_lead_band(compute_info)
    return (
        "US compute lead at the crossing" if _rx
        else f"US compute lead, end-{_rd:%Y}",
        _fx(_r),
        (f"{_fx(_band[0])} – {_fx(_band[1])} (80%), {_rd:%b %Y}"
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
          "access is cut), log-linear between year-ends; past CTS's last "
          f"year, {max(_CN_SRC_PROJ_YEARS)}, domestic output grows with "
          "the lithography ceiling and the US-chip channels with "
          "US-and-allied output. The US keeps installing "
          "through a pause. Only the chip and remote-access levers and "
          "the date move it; the model-access levers move it only "
          "through the crossing date. The table under *Compute: total installed* gives both "
          "sides' levels, and the largest-run rows the gap in single "
          "runs. The 80% range is at that date: it draws CTS's output, "
          "the compute mix's domestic and smuggled stocks and the US's "
          "share of the compute outside China; legal sales and remote "
          "access stay central.")


def _pc_why_notes(*, today, lv, cuts, cc, anchor_d, cd_med, dl_med, theft_gap_oom,
                  asm_dist, asm_comp, pace_lo, pace_hi, chan, cnp_used, cn_fr, cn_half,
                  anchor_eci, anchor_name):
    """The breakdown's "these settings" notes: each lever that is on, in words."""
    _notes = []
    if cc.comp_shadow is not None:
        _notes.append(
            "The two compute rows split China's cluster growth into what "
            "its domestic buildout alone would have delivered and what "
            "access to clusters abroad adds on top — the same "
            "domestic-only counterfactual the remote-access slider "
            "applies at 100%, which is why that setting zeroes the row.")
    if lv.stop_leak:
        _notes.append(
            f"The methods leak is cut {lv.leak_cut}% "
            + _pc_since(cuts.d_leak, today)
            + f"; diffusion fades over ~{lv.leak_absorb:g} yr to "
            f"{1 - lv.leak_cut / 100:.0%} of its rate.")
    if lv.vendor_cut and lv.theft_share < 100 and lv.leak_cut < 100:
        _notes.append(
            "US data vendors stop selling to Chinese labs "
            + _pc_since(cuts.d_vendor, today)
            + f": the {lv.vendor_share}% of the leak judged to be bought data "
            f"stops, returning over {lv.vendor_replace:g} yr as China's own "
            "vendors replace it.")
    if lv.theft_soft:
        _notes.append(
            f"China steals {lv.theft_share}% of US software from "
            + _pc_since(cuts.d_theft, today)
            + f": it closes that share of the gap compute does not explain "
            f"(today's runs differ ~{theft_gap_oom:.1f} OOM), trains on "
            f"{lv.theft_realloc:g}× the compute, and copies that share of US "
            "software progress"
            + (", the share shrinking as defenses tighten"
               if cuts.sec_leak else "")
            + "; the US-software row counts it with the leak.")
    if lv.theft_weights:
        _notes.append(
            "China steals the best US model "
            + _pc_since(cuts.d_wt, today)
            + (" and every one after." if lv.wt_mode == "Ongoing" else
               " and carries on from it."))
    if lv.stop_dist:
        _notes.append(
            "Distillation is cut "
            + _pc_since(cuts.d_dist, today)
            + (", so its row counts only what it closed before then."
               if lv.dist_keep == 0 else
               f" to {lv.dist_keep:.0%} of its rate, so its row shrinks."))
    if cc.comp_dead is not None:
        _notes.append(
            f"Compute contributes nothing between "
            f"{anchor_d + timedelta(days=cd_med[0] * 365.25):%b %Y} and "
            f"{anchor_d + timedelta(days=cd_med[1] * 365.25):%b %Y} "
            f"(median) while the ~{dl_med:.1f} OOM setback is regrown.")
    elif lv.cut_remote >= 100:
        _notes.append("Compute runs at the domestic pace only.")
    if cuts.dom_slow_pct or cuts.supply:
        _notes.append(
            f"China's own clusters grow {cuts.dom_slow_pct}% slower than the "
            "catalogued domestic pace"
            + (f" ({cuts.supply_txt})" if cuts.supply else "")
            + ", which lowers both compute rows.")
    _notes = [asm_dist, asm_comp] + _notes
    _notes.append(f"Every row is scaled by the pace band "
                  f"(×{pace_lo:.2f}–{pace_hi:.2f}), the reality check "
                  "against China's own observed frontier slope.")
    if 'level' in chan and cnp_used:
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
    return _notes


def _pc_render_pause_chart(*, today, x_end, clk, us, us_fr, cn_fr, us_best, anchor_d,
                           anchor_eci, grid_yrs, grid0, grid_d, keep, traj, traj_free,
                           us_tr_grid, lvl50, paused, pace, pace_wins, pause_d, plan, review,
                           limit, cap, us_ms, lag=None, cn_ms, crossed, v10, v50, v90, cross50, share_x,
                           s50, yr_end, timing_label, date_of, cn_date, tp50):
    """*US and China frontier ECI*: the US climbing to the bar and on at its pace, China's
    fan catching up, the plan's rules, both sides' milestones and the crossing."""
    tk = us.tk
    fig = go.Figure()
    _dc_add_projection_band(fig, today + clk.off_cn, x_end, label=_CC_PROJECTED)
    _pc_add_us_lines(fig, today=today, x_end=x_end, clk=clk, us_fr=us_fr, us_best=us_best,
                     anchor_d=anchor_d, grid_yrs=grid_yrs, us_tr_grid=us_tr_grid,
                     lvl50=lvl50, paused=paused, tk=tk, date_of=date_of, tp50=tp50)
    chg = _pc_pace_changes(pause_d, pace, _pc_pace_windows(today))
    free_name = _pc_add_us_free_line(
        fig, us=us, chg=chg, lever=plan.lever, plan_rules=plan.rules, review=review, lag=lag,
        limit=limit, cap=cap, off_us=clk.off_us, grid_yrs=grid_yrs, x_end=x_end,
        date_of=date_of)
    _pc_add_pace_rules(fig, [(_d, _pc_pace_rule_label(_p)) for _d, _p in chg] + plan.rules,
                       clk.off_us, clk.off_cn, today, x_end)
    _pc_add_milestone_marks(fig, us_ms, cn_ms, date_of, cn_date, x_end)
    _pc_add_china_lines(fig, cn_fr=cn_fr, off_cn=clk.off_cn, traj=traj,
                        traj_free=traj_free, grid_d=grid_d, grid0=grid0, keep=keep,
                        cn_date=cn_date, x_end=x_end)
    if crossed:
        _pc_add_crossing(fig, v10=v10, v50=v50, v90=v90, x_end=x_end, cross50=cross50,
                         share_x=share_x, yr_end=yr_end, paused=paused, pace=pace,
                         pace_wins=pace_wins, s50=s50, d_pause_v=clk.d_pause_v)
    _pc_pause_layout(fig, free_name=free_name, timing_label=timing_label, us_fr=us_fr,
                     cn_fr=cn_fr, anchor_eci=anchor_eci, off_cn=clk.off_cn, x_end=x_end)
    st.markdown("##### US and China frontier ECI")
    _fn_caption(
        "Both lines are each side's best trained model, not its best release.",
        ("best trained model",
         "The US's starts, per scenario, from the higher of Anthropic's latest internal "
         "model, its ECI projected from METR's AECI chart (with that projection's "
         "scatter) and carried to today, and its release frontier's anchor plus the "
         f"about {clk.us_lag_d:.0f} days releases trail by. China's starts from its releases plus {clk.cn_lag_d:.0f} "
         "days. The *actual* points are releases, shifted to the sidebar's "
           "*Date points at*."))
    st.plotly_chart(_tf(fig), width="stretch")


def _pc_render_us_pause(today, pause_d, caps, run_days=_DAYS_2MO,
                        us_steps=None, timing_label=_DC_TIMING_OPTIONS[0],
                        horizon=None, caps_now=None, state_out=None,
                        levers_box=None, pace=0.0, advanced_box=None,
                        cut_box=None, review=None, limit=None, cap=None, lag=None):
    """If the US paused or paced: China's catch-up to the US frontier, in ECI.

    The pause is the plan's first phase's start (`_pc_first_phase_mo`, read by
    `render_pacing`), not a compute threshold: the compute scale the US reaches by then is
    an output, and the *Compute Thresholds* race below uses it as its bar. `pause_d` is on
    the run-finished clock and `caps` the `_pc_capacity_at()` reading of each country
    there. `us_steps` is the sidebar-pooled US country series, so the climb follows the
    networking selector.

    `pace` (0-1, `_pc_pace_plan`) is the share of its ECI growth the US keeps from
    `pause_d` (`_pc_paced_clock`): 0 is the pause, 1 no pacing. The bar China must cross is
    the best model the US has trained; the released frontier the distillation gap reads
    trails it by the ship lag. The plan's compute changes (`_pc_cut_schedule`), `review`
    (its ban on runaway RSI, `_pc_ban_rule`), `limit` (its ban on AI in AI R&D,
    `_pc_ai_rule`), `cap` (`_pc_cap_rule`) and `lag` (`_pc_lag_rule`) rerun the US and China's takeoff, and
    `cut_box` takes their equivalent pacing plan.

    Dates follow `timing_label` with both countries' events in lockstep
    (`_pc_pause_clocks`), so the US-China gap never depends on it; no release-queue wait is
    added, as one would delay both alike. `horizon` bounds the sim's search and the chart
    alike; a crossing past it reads "not by <year>". The state-of-play rows go into
    `state_out`, the levers into `levers_box` (the sidebar's top) and their finer settings
    into `advanced_box`.
    """
    clk = _pc_pause_clocks(timing_label, run_days, pause_d)
    if levers_box is None:
        levers_box = st.sidebar.container()
    plan = _pc_plan_levers(today, pace, review, limit, cap, lag)
    lv = _pc_render_china_levers(today, horizon, levers_box, advanced_box, plan.no_pace)
    # China's catch-up run is drawn beside the US run length.
    us_run_mo = max(int(round(run_days / 30)), 1)
    cn_run_mo = int(st.session_state.get("pc_cn_run", us_run_mo))
    if not us_run_mo <= cn_run_mo <= _PC_CN_RUN_MAX:
        cn_run_mo = us_run_mo
    cuts = _pc_supply_cuts(today, lv, horizon if horizon is not None else _PC_HORIZON)
    cc_rows = load_eci_compute(mtime=_eci_mtime())
    eci_all = load_eci_frontier(mtime=_eci_mtime())
    us_fr = _cc_country_frontier(eci_all, 'United States of America')
    cn_fr = _cc_country_frontier(eci_all, 'China')
    dec = _cc_decomp(cc_rows)
    inno = _cc_innovation_algo_band(cc_rows)
    if len(us_fr) < 2 or len(cn_fr) < 2 or dec is None or inno is None:
        st.info("Not enough ECI data for the pause scenario.")
        return
    # Both sides start from `_cc_frontier_anchor`'s blend, each path drawn across its spread.
    _ud, _ue, us_half, _un = _cc_frontier_anchor(us_fr)
    us_best = (_ud, _ue, _un)
    anchor_d, anchor_eci, cn_half, anchor_name = _cc_frontier_anchor(cn_fr)
    if anchor_eci >= us_best[1]:
        st.success(f"{pretty(anchor_name)} is already at the US frontier.")
        return

    cr = _pc_china_rates(cc_rows, cn_fr, inno, lv.payoff_label, cn_run_mo, us_run_mo)
    n_s = N_SAMPLES
    chk_pace, us_fit, g_s, us_rate, us_rate_s = _pc_us_climb(
        today, run_days, us_steps, us_fr, cr.b_algo, cr.a_partial, n_s)
    g_mid = 0.5 * sum(_cc_cn_band())
    cr.pace_lo, cr.pace_hi, _ = _cc_cn_pace_band(
        cn_fr, cr.ch['obs'] if cr.ch else cr.a_mid + cr.a_partial * g_mid)
    # Every sample pauses on the plan's date; the bar carries the pace spread, the date not.
    t_today = _pc_yrs_after(today, anchor_d)
    t_pause_s = np.full(n_s, _pc_yrs_after(pause_d, anchor_d))
    t_pause_s = np.maximum(t_pause_s, t_today)
    pace_wins = [(max((a - anchor_d).days / 365.25, t_today),
                  max((b - anchor_d).days / 365.25, t_today), p)
                 for a, b, p in _pc_pace_windows(today)]
    tk, tk_free, eq, slowed = _pc_us_takeoff_runs(today, review, limit, horizon, cap, lag)
    if slowed:
        _pc_render_cut_note(cut_box, tk, tk_free, eq, bool(plan.spans),
                            any(r is not None for r in (review, limit, cap, lag)))
    t_day = ((tk['day'] if tk else today) - anchor_d).days / 365.25
    # Each sample follows one Takeoff scenario, cycling through those China's takeoff pairs
    # with (`_cn_tk_rows`), so every sample has a Chinese twin.
    cn_rows = _cn_tk_rows(len(tk['paths'])) if tk else None
    draw = cn_rows[np.arange(n_s) % len(cn_rows)] if tk else None
    us = _PcUsPath(tk=tk, tk_free=tk_free, draw=draw, t_day=t_day, us_best=us_best,
                   us_half=us_half, us_rate_s=us_rate_s,
                   us_dt=((anchor_d - us_best[0]).days + clk.us_lag_d) / 365.25,
                   ship=clk.us_lag_d / 365.25, cn_ship=clk.cn_lag_d / 365.25,
                   t_pause_s=t_pause_s, pace=pace, pace_wins=pace_wins, n_s=n_s)
    level_s = us.trained_unpaced(us.clock(t_pause_s[:, None]))[:, 0]
    lvl50 = float(np.median(level_s))
    # The best queryable model under the release freeze: the released frontier as of the
    # pause run's start, one run's climb (plus the ship lag) below the bar.
    teacher_s = us.trained_unpaced(us.clock(
        np.maximum(t_pause_s - run_days / 365.25, 0.0)[:, None] - us.ship))[:, 0]
    teach50 = float(np.median(teacher_s))
    t_leak = _pc_yrs_after(cuts.d_leak, anchor_d) if lv.stop_leak else np.inf
    leak_keep = 1.0 - lv.leak_cut / 100.0
    t_sec = _pc_yrs_after(cuts.d_sec, anchor_d)

    def sec(t):
        return _pc_sec_keep(t, t_sec, lv.sec_sprint / 100.0, lv.sec_halve)
    vend = None
    if lv.vendor_cut and lv.theft_share < 100 and lv.leak_cut < 100:
        t_vend = _pc_yrs_after(cuts.d_vendor, anchor_d)

        def vend(t):
            return _pc_vendor_keep(t, t_vend, lv.vendor_share / 100.0, lv.vendor_replace)
    diff_flow = _pc_diff_flow(us, lv.leak_absorb, t_leak, leak_keep, sec, cuts.sec_leak,
                              vend)
    theft_gap_oom, soft, theft_soft, theft_wt = _pc_theft_terms(
        caps_now or caps, cr.b_algo, cr.a_partial, g_s, us_rate, lv, cuts, anchor_d, sec)
    cc = _pc_china_compute(today, anchor_d, lv, cuts, chk_pace, cr.a_partial, n_s,
                           t_today, g_mid)
    pure = cr.ch['pure'] if cr.ch else _cc_pure_innovation_band(cc_rows)
    if pure:
        _pc_store_leak_share(today, lv.payoff_label, pure, cr.inno, soft, us_rate_s)
    # The US level the distillation gap sees is the trend's value at China's anchor date.
    us_anchor_cn = us_best[1] - us_rate * (us_best[0] - anchor_d).days / 365.25
    # ECI/yr of domestic compute growth the supply cut applies to.
    g_dom_ref = (0.5 * (cc.g_dom_lo + cc.g_dom_hi) if cc.g_dom_hi is not None
                 else 0.5 * (cc.g_lo + cc.g_hi))
    years, grid_yrs, traj, traj_free, chan, kw, cnp_used = _pc_china_paths(
        today, horizon, us=us, level_s=level_s, teacher_s=teacher_s, anchor_d=anchor_d,
        anchor_eci=anchor_eci, cn_half=cn_half, cn_fr=cn_fr, cr=cr, cc=cc, lv=lv,
        cuts=cuts, theft_soft=theft_soft, theft_wt=theft_wt, diff_flow=diff_flow,
        sec=sec, leak=(t_leak, leak_keep), us_anchor_cn=us_anchor_cn,
        g_dom_ref=g_dom_ref, pure=pure, vend=vend,
        cn_draw=np.arange(n_s) % len(cn_rows) if tk is not None else None)
    # The organic paths stay for the breakdown, whose channels accumulated on them.
    years_base, traj0, grid0 = years, traj, grid_yrs
    years, traj, grid_yrs, target0 = _pc_run_length_paths(
        years, traj, grid_yrs, level_s, us.path_cn, cr.cn_gain, cr.cn_extra,
        cn_run_mo != us_run_mo)

    header = ("At pause start" if pace <= 0 and not pace_wins
              else "Today" if plan.no_pace
              else f"At the {plan.lever}" if pace >= 1 and not pace_wins
              else "At pacing start")
    state_rows = _pc_state_rows(
        header=header, caps=caps, level_s=level_s, traj0=traj0, grid0=grid0,
        t_pause_s=t_pause_s, chan=chan, us_fr=us_fr, us_lag_d=clk.us_lag_d, tk=tk,
        us_best=us_best, us_rate=us_rate, pause_d=pause_d)
    if state_out is not None:
        state_out[:] = state_rows

    # Under light pacing China may never catch the US inside the window: the cards and the
    # breakdown then give way to a note, the chart stays.
    share_x, crossed, yr_all = _pc_crossing_stats(years)
    # A pause is for good only when no window restarts the US.
    paused = pace <= 0 and not pace_wins
    unpaced = pace >= 1 and not pace_wins
    yr_end = horizon.year if horizon is not None else _PC_HORIZON.year
    card1, setup, clock_txt, method = _pc_card_texts(
        paused=paused, unpaced=unpaced, lever=plan.lever, d_pause_v=clk.d_pause_v,
        lvl50=lvl50, pace=pace, pace_wins=pace_wins, run_days=run_days,
        timing_label=timing_label, us_lag_d=clk.us_lag_d, cn_lag_d=clk.cn_lag_d,
        cnp_used=cnp_used, tk=tk, us_rate=us_rate, pure=pure, inno=cr.inno)
    cards, v10, v50, v90, s50, ahead = _pc_crossing_cards(
        crossed=crossed, share_x=share_x, yr_all=yr_all, anchor_d=anchor_d,
        off_cn=clk.off_cn, t_pause_s=t_pause_s, today=today, cn_lag_d=clk.cn_lag_d,
        yr_end=yr_end, paused=paused, unpaced=unpaced, pause_d=pause_d, card1=card1,
        setup=setup, clock=clock_txt, method=method)
    run_note = (_pc_run_note(years, years_base, cn_run_mo, us_run_mo, cr.cn_gain)
                if crossed and cn_run_mo != us_run_mo else None)
    asm_comp, asm_dist, cd_med, dl_med = _pc_assumption_lines(today, lv, cuts, cc, teach50)

    # The race in ECI: every date carries its side's lockstep offset, so the diamond, the
    # window and the cards agree; the x-axis ends at *Project through*.
    x_end = (horizon if horizon is not None
             else (v90 or today + timedelta(days=5 * 365)) + timedelta(days=150))

    def cn_date(t):
        return anchor_d + clk.off_cn + timedelta(days=t * 365.25)
    grid_d = [cn_date(y) for y in grid_yrs]
    keep = [i for i, d in enumerate(grid_d) if d <= x_end]
    # The US bar at each sample's crossing (it moves unless paused).
    us_tr_grid = us.path(grid_yrs)[0]
    ms_years, us_ms, cn_ms = _pc_milestone_years(us, traj, grid_yrs, us_tr_grid)
    us_cross_s = _pc_at_years(us_tr_grid, grid_yrs - grid_yrs[0],
                              years - grid_yrs[0] - us.cn_ship)
    cross50 = (float(np.nanmedian(us_cross_s)) if crossed else lvl50)
    tp50 = float(np.median(t_pause_s))

    def date_of(t):
        return clk.d_pause_v + timedelta(days=(t - tp50) * 365.25)

    _pc_render_pause_chart(
        today=today, x_end=x_end, clk=clk, us=us, us_fr=us_fr, cn_fr=cn_fr,
        us_best=us_best, anchor_d=anchor_d, anchor_eci=anchor_eci, grid_yrs=grid_yrs,
        grid0=grid0, grid_d=grid_d, keep=keep, traj=traj, traj_free=traj_free,
        us_tr_grid=us_tr_grid, lvl50=lvl50, paused=paused, pace=pace, pace_wins=pace_wins,
        pause_d=pause_d, plan=plan, review=review, limit=limit, cap=cap, lag=lag,
        us_ms=us_ms,
        cn_ms=cn_ms, crossed=crossed, v10=v10, v50=v50, v90=v90, cross50=cross50,
        share_x=share_x, s50=s50, yr_end=yr_end, timing_label=timing_label,
        date_of=date_of, cn_date=cn_date, tp50=tp50)

    ms_rows = _pc_milestone_rows(ms_years, date_of, cn_date, x_end, yr_end, paused)
    compute_info = _pc_compute_info(
        today=today, pause_d=pause_d, horizon=horizon, caps=caps, caps_now=caps_now,
        cc=cc, cr=cr, lv=lv, us_fit=us_fit, pace=pace, pace_wins=pace_wins,
        anchor_d=anchor_d, t_pause_s=t_pause_s, t_today=t_today, g_mid=g_mid,
        g_dom_ref=g_dom_ref, cross_label=v50)
    lead = _pc_lead_card(compute_info)
    if lead is not None:
        cards.append(lead)
    for _col, (_lab, _val, _dlt, _hlp) in zip(st.columns(len(cards)), cards):
        _col.metric(_lab, _val, _dlt, delta_color="off", help=_hlp)
    if run_note:
        _fn_caption(*run_note)
    if not lv.theft_weights:
        st.warning("**Assumes ~SL5 secure weights - if not, China could "
                   "catch up quickly by stealing US models** (the weight-theft "
                   "lever tests it).", icon="⚠️")
    st.table(ms_rows)
    if tk is not None:
        _pc_render_time_bought(today, x_end, date_of(t_day), draw)

    notes = _pc_why_notes(
        today=today, lv=lv, cuts=cuts, cc=cc, anchor_d=anchor_d, cd_med=cd_med,
        dl_med=dl_med, theft_gap_oom=theft_gap_oom, asm_dist=asm_dist, asm_comp=asm_comp,
        pace_lo=cr.pace_lo, pace_hi=cr.pace_hi, chan=chan, cnp_used=cnp_used, cn_fr=cn_fr,
        cn_half=cn_half, anchor_eci=anchor_eci, anchor_name=anchor_name)
    # The compute ratios and mix stand without a crossing, running to *Project through*
    # (`test_compute_ratios_show_without_a_crossing`).
    if crossed and ahead < 0.5:
        with st.expander("Why this US-China gap?", key="pc_ex_why"):
            _pc_render_why(
                chan, grid0, traj0, target0, years, years_base,
                cn_gain=cr.cn_gain, cn_extra=cr.cn_extra, cn_run_mo=cn_run_mo,
                us_run_mo=us_run_mo, anchor_name=anchor_name, anchor_d=anchor_d,
                anchor_eci=anchor_eci, horizon_year=yr_end,
                notes=notes, t_pause=t_pause_s, pause_label=f"{clk.d_pause_v:%b %Y}",
                us_gain=us_cross_s - level_s, paced=not paused,
                surpass_mo=s50, withhold=bool(lv.withhold),
                dist_stop_t=kw.get('t_dist_stop') if lv.dist_keep == 0 else None,
                remote_stop_t=cc.t_cut_r if lv.cut_remote >= 100 else None,
                comp_dead=cd_med, pause_date=clk.d_pause_v, cn_lag_d=clk.cn_lag_d)
    with st.expander("Compute: how far ahead the US is", key="pc_ex_compute"):
        _pc_render_compute_ratios(compute_info)
        _pc_render_compute_mix(compute_info)


def _pc_render_sidebar():
    """The tab's sidebar: a slot for the pause panel's levers (`levers_top`) above an
    *Advanced* expander whose top slot (`advanced_box`) takes their finer settings, then the
    compute settings, *Project through* and the reset. Returns (levers_top, advanced_box,
    run label, *Date points at*, networking label, attribution label, end year)."""
    with st.sidebar:
        st.header("Pacing")
        levers_box = st.container()
        with levers_box:
            levers_top = st.container()
            with st.expander("Advanced"):
                advanced_box = st.container()
                st.divider()
                st.markdown("**Compute settings**")
                _pc_drop_stale(("pc_run",), _PC_RUN_OPTIONS)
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
                _pc_drop_stale(("pc_timing",), _DC_TIMING_OPTIONS)
                timing_label = st.selectbox(
                    "Date points at", list(_DC_TIMING_OPTIONS),
                    index=list(_DC_TIMING_OPTIONS).index(_PC_DEFAULTS["pc_timing"]),
                    key="pc_timing",
                    help="Same milestones as the Data Centers tab: capacity online, "
                         "+ one run (the chosen length) for training finished, "
                         "+ each side's trained-to-release lag (below) for a "
                         "release.")
                _ship_lag_inputs(st)
                _pc_drop_stale(("pc_pool",), _DC_NETWORK_OPTIONS)
                net_label = st.selectbox(
                    "Data centers networked together", list(_DC_NETWORK_OPTIONS),
                    index=list(_DC_NETWORK_OPTIONS).index(_PC_DEFAULTS["pc_pool"]),
                    key="pc_pool",
                    help="Same levels as the Data Centers tab: how many sites one "
                         "entity can drive as a single training job.")
                _pc_drop_stale(("pc_party",), _PC_PARTY_OPTIONS)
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
            "Known internal models", key="pc_internal",
            value=_PC_DEFAULTS["pc_internal"],
            help="Draws Anthropic's internal models (Mythos Preview to Model 7) and "
                 "OpenAI's (Altair to Gacrux) on the race chart's US line, at their ECI "
                 "projected from each lab's own index and dated at first internal use, so China's gap reads against "
                 "them. The US projection starts from them either way. "
                 "China has no internal models in the data, and none are left out: "
                 "Chinese labs mostly ship open weights within weeks of a run "
                 "ending (the 21-day China lag), so US internal against China "
                 "released is close to like for like.")
        _pc_drop_stale(("pc_end_year",), _PC_END_YEARS)
        pc_end_year = st.selectbox(
            "Project through", _PC_END_YEARS,
            index=_PC_END_YEARS.index(_PC_DEFAULTS["pc_end_year"]),
            key="pc_end_year",
            help="The year-end both charts and the crossing search run to.")
        if st.button("Reset to defaults", key="pc_reset"):
            for k in _PC_RESET_KEYS:
                st.session_state.pop(k, None)
            for k in (*_SHIP_LAG_DEFAULTS, _EXPORT_LAW_KEY):
                st.session_state.pop(k, None)    # redrawn at the default
            st.session_state.update(_PC_DEFAULTS)
            st.rerun()
    return (levers_top, advanced_box, run_label, timing_label, net_label, party_label,
            pc_end_year)


def _pc_render_race_headline(recs, horizon):
    """*Compute Thresholds*' headline: when the US and China-accessible first clear the bar,
    and the gap between them."""
    us = next((r for r in recs if r['label'] == _DC_CTY_US), None)
    cn = next((r for r in recs if r['label'] == _DC_CTY_CN_ACCESS), None)
    if us is None or cn is None:
        return
    head = (f"**United States {_pc_when(us, horizon)}; "
            f"China-accessible {_pc_when(cn, horizon)}")
    d_us = us['plan'] if us['crossed'] else us['med']
    d_cn = cn['plan'] if cn['crossed'] else cn['med']
    if d_us is not None and d_cn is not None:
        gap = (d_cn - d_us).days / 30.44
        head += (f" — {_pc_span(abs(gap), 0)} "
                 f"{'later' if gap >= 0 else 'earlier'}.**")
    else:
        head += ".**"
    st.markdown(head)


def _pc_race_fig(recs, grid, today, horizon, threshold_label):
    """The race timeline, one row per entity: a filled dot once crossed, else the projected
    median and 80% range (or a marker past the horizon), and an open dot at the plan's own
    crossing. It ends at *Project through*, where a "not crossed" marker sits at the year
    the P(cross) column is quoted for."""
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
                                       f">{horizon.year}")) if lo else "—"
            fig.add_trace(go.Scatter(
                x=[r['med']], y=y, mode='markers',
                marker=dict(color=color, size=11, symbol='diamond'),
                showlegend=False, hoverinfo='text',
                hovertext=[f"<b>{r['label']}</b><br>median {r['med']:%b %Y} · "
                           f"80%: {rng}<br>P(cross by {horizon.year}) = "
                           f"{r['share']:.0%}"]))
        else:
            fig.add_trace(go.Scatter(
                x=[grid[-1]], y=y, mode='markers',
                marker=dict(color=color, size=10, symbol='triangle-right-open'),
                showlegend=False, hoverinfo='text',
                hovertext=[f"<b>{r['label']}</b><br>median beyond "
                           f"{horizon.year} · P(cross by "
                           f"{horizon.year}) = {r['share']:.0%}"]))
        if r['plan'] is not None:
            fig.add_trace(go.Scatter(
                x=[r['plan']], y=y, mode='markers',
                marker=dict(color=color, size=9, symbol='circle-open'),
                showlegend=False, hoverinfo='text',
                hovertext=[f"<b>{r['label']}</b><br>plan first "
                           f"clears the bar {r['plan']:%b %Y}"
                           + (f" with {r['via']}" if r['via'] else "")]))
    fig.add_shape(type='line', x0=today, x1=today, yref='paper', y0=0, y1=1,
                  line=dict(color='gray', dash='dot', width=1))
    fig.add_annotation(x=today, yref='paper', y=1.04, text="today",
                       showarrow=False, font=dict(size=11, color='gray'))
    x_lo = min([today] + [r['plan'] for r in recs if r['crossed']])
    x_hi = grid[-1] + timedelta(days=120)
    fig.update_yaxes(categoryorder='array',
                     categoryarray=list(reversed(order)))
    fig.update_xaxes(range=[x_lo - timedelta(days=90), x_hi])
    fig.update_layout(height=max(340, 60 + 30 * len(recs)),
                      margin=dict(l=10, r=10, t=30, b=10),
                      title=dict(text=f"First ≥{threshold_label} run, by "
                                      "entity", font=dict(size=15)))
    return fig


def _pc_render_race_table(recs, years, horizon, timing_label, run_days):
    """The race table, one row per entity, and its fine print on what the dates mean."""
    def _fmt(d, alt="—"):
        return f"{d:%b %Y}" if d is not None else alt

    table = []
    for r in recs:
        if r['crossed']:
            med = (f"crossed {_fmt(r['plan'])}"
                   + (f" with {r['via']}" if r['via'] else ""))
            rng = "—"
        else:
            med = _fmt(r['med'], f">{horizon.year}")
            rng = (f"{_fmt(r['lo'])} – "
                   f"{_fmt(r['hi'], f'>{horizon.year}')}"
                   if r['lo'] is not None else "—")
        table.append({
            "Entity": r['label'],
            "Plan crosses": _fmt(r['plan']),
            "Projected (median)": med,
            "80% range": rng,
            **{f"P(EOY {yr})": f"{r['p_by'][yr]:.0%}"
               for yr in years},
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


def render_pacing():
    """The Pacing tab: the plan builder, the pause counterfactual (`_pc_render_us_pause`),
    the state of play at the pacing date and the *Compute Thresholds* race to the US's own
    largest run then."""
    _today = datetime.now()
    (levers_top, advanced_box, run_label, timing_label, net_label, party_label,
     pc_end_year) = _pc_render_sidebar()
    key = _PC_RUN_OPTIONS[run_label]
    basis = _DC_NETWORK_OPTIONS[net_label]
    party = _PC_PARTY_OPTIONS[party_label]
    pc_horizon = datetime(pc_end_year, 12, 1)

    _tab_intro("Pacing", _PC_LEAD, through=[
        _dc_through(), ("Epoch ECI", _newest(m['date'] for m in datasets.eci_all()))])
    st.badge("Under construction, not final", icon=":material/construction:",
             color="orange")
    # The pacing date is months from today, so it round-trips through the URL.
    pause_mo, cut_box, plan_box = _pc_render_plan_builder(_today)
    pc_pace, _ = _pc_pace_plan(_today)
    pc_review = _pc_ban_rule(_today)
    pc_limit = _pc_ai_rule(_today)
    pc_cap = _pc_cap_rule(_today)
    pc_lag = _pc_lag_rule(_today)
    _pc_loading_start()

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
        st.markdown("##### Levers on China")
    pause_d = _pc_add_months(_today, pause_mo)
    _pc_render_plan_chart(plan_box, _today, pc_horizon)
    # `pause_d` is on the run-finished clock, so the capacity read at it (the race's bar)
    # comes off the series shifted by one run, as the race's rows are under that *Date
    # points at* (`test_paused_us_does_not_cross_its_own_bar_after_the_pause`).
    series_run = _pc_series_shift(series_unshifted, lambda n: run_days)
    caps, caps_now = _pc_capacity_at(
        [(lab, 'country', _dc_country_steps(series_run, names, _mode, cluster_of),
          tuple(names))
         for lab, names in ((_DC_CTY_US, _us_names), (_DC_CTY_CN_ACCESS, _cn_names),
                            (_DC_CTY_CN_DOMESTIC, _dom_names))],
        dc_view, _today, pause_d, since=_DC_DEFAULTS["dc_cty_since"],
        also=_today)
    threshold = _pc_race_threshold(caps)
    threshold_label = f"{_log_op(threshold)} log OP"

    state_rows = []
    _pc_render_us_pause(_today, pause_d, caps, run_days,
                        us_steps=_us_steps_raw, timing_label=timing_label,
                        horizon=pc_horizon, caps_now=caps_now,
                        state_out=state_rows, levers_box=levers_top,
                        advanced_box=advanced_box,
                        pace=pc_pace, cut_box=cut_box, review=pc_review,
                        limit=pc_limit, cap=pc_cap, lag=pc_lag)
    _pc_loading(2)

    series_all = _pc_series_on_clock(series_unshifted, shift_days, timing_label, run_days,
                                     country_of)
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
    # A frozen buildup holds every US entity's projected capacity, a year behind per year.
    _bu = _pc_buildup_clock(_today)
    if _bu is not None:
        for label, kind, _s, names in rows:
            us_sites = sum(country_of.get(n) == _DC_CTY_US for n in names)
            if label == _DC_CTY_US or (kind != 'country' and 2 * us_sites > len(names)):
                traj[label] = _pc_warp_traj(traj[label], grid, _today, _bu)
    _pc_years = _pc_table_years(pc_end_year, _today)
    recs = _pc_race_records(rows, grid, traj, threshold, _today, _pc_years, pc_horizon)

    with st.expander("State of play and the compute race", key="pc_ex_race"):
        # The state of play at the pause sits right above the race it sets the bar for.
        if state_rows:
            _when = next(iter(state_rows[0]))
            st.markdown(f"##### State of play, {_when[0].lower() + _when[1:]}")
            st.table(state_rows)

        st.markdown("##### Compute Thresholds")
        _pc_render_race_headline(recs, pc_horizon)
        st.plotly_chart(_tf(_pc_race_fig(recs, grid, _today, pc_horizon, threshold_label)),
                        width="stretch")
        _fn_caption(
            "Filled dot = already crossed · open dot = the plan's crossing "
            "· diamond + band = projected median and 80% range"
            + (" · each country is its largest networkable group"
               if party == 'country' else " · † = no recorded tenant"),
            ("diamond + band", "Plan slip plus a fitted trend past ~18 months "
                               "— the Data Centers tab's model. China's "
                               "rows run on its own evidence band; other non-US "
                               "entities borrow the US pace, widened by any "
                               "disagreement with their own."),
            *([("its largest networkable group",
                "Unfiltered by host. *China-accessible* adds Chinese labs' sites "
                "abroad (DayOne Nusajaya, Bridge MY06 in Johor); *domestic only* is the mainland alone.")]
              if party == 'country' else []))
        _pc_render_race_table(recs, _pc_years, pc_horizon, timing_label, run_days)
