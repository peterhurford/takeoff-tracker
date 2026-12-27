"""The Takeoff tab's evidence half (`render_rsi`): every series behind the model's inputs."""

from contextlib import contextmanager
from datetime import datetime, timedelta

import numpy as np
import pandas
import plotly.graph_objects as go
import streamlit as st

from tracker import datasets, run_state
from tracker.dates import _today
from tracker.config import N_SAMPLES
from tracker.fmt import _pc_span, pretty
from tracker.stats import (
    _dt_ci_t_widened, _fan_days, _fan_pctiles, _inv_logit, _logit, _lognormal_around,
    _lognormal_from_ci, _normal_from_ci, fit_line,
)
from tracker.captions import _fn_caption, _fn_line
from tracker.widgets import _ss_number_input
from tracker.today_forward import _add_today_diamond, _add_today_vline
from tracker.projection import _init_tab_state
from tracker.fig_memo import _fig_memo
from tracker.data.eci import _eci_rows_by_version
from tracker.data.rsi import (
    _fan_start_on_trend, _rsi_al5_lag, _RSI_AL5_TARGET, _rsi_al5_tau_draws,
    _RSI_AL5_TAU_HI_MIN_DAYS, _RSI_AL5_TAU_HI_MULT, _rsi_auto_dt_ci, _rsi_auto_fit,
    _RSI_AUTO_FLOOR, _RSI_AUTO_LABELS, _rsi_auto_ladder, _RSI_AUTO_LADDER_REF,
    _rsi_auto_lag_spread, _rsi_auto_points, _RSI_AUTO_REF_SWEEP, _RSI_AUTO_SOURCE_URL,
    _rsi_auto_start, _RSI_AUTO_TARGET, _RSI_AUTO_VERSION, _RSI_CODE_CHART_FROM, _rsi_code_hover,
    _RSI_CODE_POS_FACTOR, _RSI_CODE_SOURCE_URL, _RSI_CODE_TARGET, _rsi_date_label,
    _RSI_DIR_SOURCE_URL, _RSI_DIR_TARGET, _RSI_EXPERIMENT_SOURCE_URL, _RSI_EXPERIMENT_TARGET,
    _rsi_horizon_draws, _rsi_horizon_fit, _rsi_horizon_recent, _RSI_HORIZON_RECENT_FROM,
    _RSI_HORIZON_TARGET_HRS, _RSI_MULTIPLE_VIEW,
    _rsi_openai_code_shown, _RSI_OPENAI_CODE_SOURCE_URL, _RSI_SOURCE_URL, _RSI_SUBSTITUTION_BAR,
    _RSI_SURVEY_LABEL_AT, _RSI_SURVEY_POS_FACTOR, _RSI_SYSCARD_URL, _TASTEVAL_BREAK,
    _tasteval_eci_estimate, _tasteval_fit, _TASTEVAL_PREDICT_BASELINE, _TASTEVAL_PREDICT_DATES,
    _tasteval_predict_fan, _TASTEVAL_PREDICT_FLOOR, _TASTEVAL_PREDICT_HELDOUT,
    _tasteval_predict_mase, _TASTEVAL_PREDICT_MID, _TASTEVAL_PREDICT_RATE,
    _TASTEVAL_PREDICT_TARGET, _TASTEVAL_BOARD_URL, _TASTEVAL_SOURCE_URL, load_rsi_automation,
    load_rsi_code, load_rsi_completion, load_rsi_experiments, load_rsi_horizon, load_rsi_openai_code_quarters, load_rsi_survey,
    load_rsi_task_success, load_tasteval,
)
from tracker.data.aeci import load_anthropic_aeci, load_metr_aeci
from tracker.models.eci import (
    _AECI_FINISH_LEAD, _METR_BREAK, _METR_GAP_FROM, _metr_gap_trend, _metr_offsets, _metr_on_eci,
)
from tracker.models.datacenters import _DC_TIMING_OPTIONS
from tracker.models.rsi_evidence import (
    _METR_ACCEL_SOURCE_URL, _metr_hinge, _PC_RSI_SURVEY_TARGET_X, _ppl_eci_rate,
    _PPL_SOURCE_URL, _loss_piecewise, _PPL_TREND_FROM, _PPL_WINDOW, _ppl_window_dates,
    _RSI_AUTO_COLORS, _rsi_code_dt_ci, _rsi_code_fit, _RSI_DEFAULTS, _rsi_dir_dt_ci,
    _rsi_dir_fit, _rsi_dir_label_positions, _rsi_dir_start, _rsi_dt_ci, _rsi_evidence_summary,
    _rsi_experiment_draws, _rsi_experiment_fit, _rsi_fit, _RSI_HORIZON_TICKS, _rsi_log_gain,
    _RSI_MAX_END_YEAR, _RSI_RESET_KEYS, _rsi_survey_dt_ci, _rsi_survey_fit,
    _ANTH_LOSS_SOURCE_URL, load_anthropic_loss, _loss_eci_at, _race_frontiers, _race_leads,
    _race_merge, _RACE_FROM, _loss_eci_predict, _loss_eci_fit,
    load_openai_perplexity, _rsibench_eci_at, _rsibench_eci_fit, _rsibench_eta,
)
from tracker.data.rsi import (
    load_rsibench, _RSIBENCH_BOARD_URL, _RSIBENCH_SOURCE_URL, _RSIBENCH_TARGET,
)
from tracker.models.takeoff import (
    _TK_ECI_TODAY, _TK_NUMBER_WORDS, _tk_staff_al5_note, _tk_trained_now,
)
from tracker.models.index_map import (
    _IDX_NAMES, _IDX_PAIRS, _idx_best, _idx_fit, _idx_models, _idx_predict, _idx_routes,
)
from tracker.models.pacing import (
    _pc_blend_parts, _pc_card_rows, _pc_condition_setting, _pc_eta_dates, _pc_passed,
    _pc_rsi_components,
)
from tracker.tabs.pacing import _pc_render_rsi_blend


# Every evidence chart's axis styling.
_RSI_AXIS = dict(gridcolor='rgba(0,0,0,0.1)', zeroline=False, tickfont=dict(color='#1a1a2e'),
                 title_font=dict(color='#1a1a2e'))


@contextmanager
def _evidence_section(title, key):
    """An evidence section as a heading over one collapsed line: the heading
    stays visible so `?to=` and the jump bar can reach it, the body opens on
    click (`test_evidence_sections_fold_under_their_headings`)."""
    with st.container(key=f"ev_head_{key}"):
        st.subheader(title)
    with st.expander(_rsi_evidence_summary(key) + " · *chart and details*",
                     key=f"ev_{key}"):
        yield


def _rsi_fan_bands(fig, dates, pct, rgb='52,152,219'):
    """A fan's 90%, 80% and 50% bands, `pct` its percentiles by `dates`."""
    for lo, hi, color, label in [(5, 95, f'rgba({rgb},0.10)', '90% CI'),
                                 (10, 90, f'rgba({rgb},0.18)', '80% CI'),
                                 (25, 75, f'rgba({rgb},0.28)', '50% CI')]:
        fig.add_trace(go.Scatter(
            x=dates + dates[::-1],
            y=list(pct[hi]) + list(pct[lo][::-1]),
            fill='toself', fillcolor=color, line=dict(width=0),
            name=label, hoverinfo='skip', showlegend=True))


def _rsi_median_line(fig, dates, med, fmt, color='#2c3e50'):
    """A fan's dashed median, hovered as `fmt` (a format string for one value)."""
    fig.add_trace(go.Scatter(
        x=dates, y=med.tolist(), mode='lines',
        line=dict(color=color, width=2.5, dash='dash'),
        name='Median projection',
        hovertext=[f"{d.strftime('%b %d, %Y')}<br>Median: {fmt.format(y)}"
                   for d, y in zip(dates, med)],
        hoverinfo='text'))


def render_rsi(end_year):
    """The RSI evidence and projection: the first half of the Takeoff tab, its
    charts projected through `end_year` (capped at `_RSI_MAX_END_YEAR`)."""
    _init_tab_state("_reset_rsi", _RSI_RESET_KEYS, _RSI_DEFAULTS)

    _base, _intercept, _slope = _rsi_fit(datasets.rsi_frontier_all())
    _fit_dt = round(np.log(2) / _slope) if _slope > 0 else 200
    current = datasets.rsi_frontier_all()[-1]

    rsi_end_year = min(int(end_year), _RSI_MAX_END_YEAR)
    with st.sidebar:
        st.subheader("RSI evidence")
        if st.session_state.get("rsi_timing") not in _DC_TIMING_OPTIONS:
            st.session_state["rsi_timing"] = _RSI_DEFAULTS["rsi_timing"]
        rsi_timing = st.selectbox(
            "Milestone dates point at", list(_DC_TIMING_OPTIONS), key="rsi_timing",
            help="Which moment the Capabilities Milestone dates mean. Benchmark "
                 "milestones are dated off released models, so anything earlier "
                 "than release pulls them back — see the note under the cards.")
        with st.expander("Advanced options"):
            st.button("Reset evidence settings", key="reset_rsi",
                      on_click=lambda: st.session_state.update(_reset_rsi=True))
            _default_dt_lo, _default_dt_hi = _rsi_dt_ci(datasets.rsi_frontier_all(), _fit_dt)
            _dt_lo_col, _dt_hi_col = st.columns(2)
            rsi_dt_lo = _ss_number_input(
                _dt_lo_col, "Odds 2× time CI low (days)", "rsi_custom_dt_lo",
                _default_dt_lo, min_value=5.0, max_value=2000.0,
                step=5.0, help="Fast scenario: days for the odds p/(1-p) to double.")
            rsi_dt_hi = _ss_number_input(
                _dt_hi_col, "Odds 2× time CI high (days)", "rsi_custom_dt_hi",
                _default_dt_hi, min_value=5.0, max_value=5000.0, step=5.0,
                help="Slow scenario. The default 80% CI is the fitted rate halved "
                     "and doubled, widened to span the consecutive-segment rates.")
            rsi_dt_dist = st.selectbox("Rate distribution", ["Lognormal", "Normal"],
                                       key="rsi_custom_dt_dist")
            _pos_lo_col, _pos_hi_col = st.columns(2)
            rsi_pos_lo = _ss_number_input(
                _pos_lo_col, "Start CI low (%)", "rsi_custom_pos_lo",
                float(round(max(1.0, current['cobench'] - 10), 1)),
                min_value=0.5, max_value=99.0, step=1.0,
                help="80% CI on where the frontier actually stands today.")
            rsi_pos_hi = _ss_number_input(
                _pos_hi_col, "Start CI high (%)", "rsi_custom_pos_hi",
                float(round(min(99.0, current['cobench'] + 10), 1)),
                min_value=0.5, max_value=99.5, step=1.0)

    st.header("The evidence")
    with _evidence_section("R&D automation index", "automation"):
        _render_rsi_automation(rsi_end_year)
    with _evidence_section("CoBench", "cobench"):
        _render_rsi_cobench(rsi_end_year, current, (_base, _intercept, _slope), _fit_dt,
                            (rsi_dt_lo, rsi_dt_hi, rsi_dt_dist), (rsi_pos_lo, rsi_pos_hi))

    with _evidence_section("Anthropic internal staff survey on speedup", "survey"):
        _render_rsi_survey(rsi_end_year)
    with _evidence_section("Code merged per Anthropic engineer", "code"):
        _render_rsi_code(rsi_end_year)
    with _evidence_section("Experiment velocity at OpenAI", "experiments"):
        _render_rsi_experiments(rsi_end_year)
    with _evidence_section("OpenAI internal task horizon", "horizon"):
        _render_rsi_horizon(rsi_end_year)
    with _evidence_section("Autonomous work by task length, Anthropic vs OpenAI", "completion"):
        _render_rsi_completion()
    with _evidence_section("Research direction", "direction"):
        _render_rsi_direction(rsi_end_year)
    with _evidence_section("Research taste (TasteVal)", "tasteval"):
        _render_rsi_tasteval(rsi_end_year)
    with _evidence_section("AI R&D tasks (Scale's RSI Bench)", "rsibench"):
        _render_rsi_rsibench()
    with _evidence_section("Base-model perplexity (OpenAI, Anthropic)", "perplexity"):
        _render_rsi_perplexity(rsi_end_year)
    with _evidence_section("Anthropic vs OpenAI on ECI", "labrace"):
        _render_lab_race()

    st.markdown("---")
    # The conditioning controls render inside the blend's weights expander,
    # below their consumers — read via session state, like the weights.
    _pc_render_milestones(rsi_timing, datetime.now(),
                          condition=_pc_condition_setting(),
                          ramp_days=st.session_state.get(
                              "rsi_notyet_ramp",
                              _RSI_DEFAULTS["rsi_notyet_ramp"]),
                          end_year=rsi_end_year)
    # METR's assessment closes the evidence, unfolded, just above the takeoff
    # model that reads its pace.
    st.subheader("METR's acceleration assessment")
    _render_rsi_metr()


def _render_rsi_cobench(rsi_end_year, current, fit, _fit_dt, dt_ci, pos_ci):
    """CoBench: the scores, their logit fit (`fit`: base, intercept, slope) and the
    fan from the sidebar's doubling-time (`dt_ci`) and start (`pos_ci`) CIs."""
    _base, _intercept, _slope = fit
    rsi_dt_lo, rsi_dt_hi, rsi_dt_dist = dt_ci
    rsi_pos_lo, rsi_pos_hi = pos_ci
    _fn_line(
        "Recursive self-improvement runs through a lab automating its own "
        "research. **CoBench** is Anthropic's internal measure of that.",
        ("internal measure of that", "A model is dropped into a historical "
                                     "snapshot of Anthropic's codebase, logs, "
                                     "internal messaging and docs, and asked to "
                                     "diagnose the root cause of an issue "
                                     "Anthropic engineers actually solved. 449 "
                                     "problems, model-graded against the root "
                                     "cause found in practice."))

    if rsi_dt_lo > rsi_dt_hi:
        rsi_dt_lo, rsi_dt_hi = rsi_dt_hi, rsi_dt_lo
    if rsi_pos_lo > rsi_pos_hi:
        rsi_pos_lo, rsi_pos_hi = rsi_pos_hi, rsi_pos_lo

    n = N_SAMPLES
    proj_dt = (_lognormal_from_ci(rsi_dt_lo, rsi_dt_hi, n) if rsi_dt_dist == "Lognormal"
               else _normal_from_ci(rsi_dt_lo, rsi_dt_hi, n))
    proj_dt = np.maximum(proj_dt, 1.0)
    proj_slope = np.log(2) / proj_dt

    _pos_sigma = (_logit(rsi_pos_hi / 100) - _logit(rsi_pos_lo / 100)) / (2 * 1.282)
    # The fan starts at the measured score, as the milestone card does.
    proj_start_logit = np.random.normal(_logit(current['cobench'] / 100),
                                        max(_pos_sigma, 0), n)

    proj_end_date = datetime(rsi_end_year, 12, 31)
    proj_days = _fan_days((proj_end_date - current['date']).days)
    proj_dates = [current['date'] + timedelta(days=int(d)) for d in proj_days]
    pct = _fan_pctiles(proj_start_logit, proj_slope, proj_days,
                       (5, 10, 25, 50, 75, 90, 95), logit=True)

    rsi_pts = datasets.rsi_all()   # outside `_build`: the memo keys on data it closes over

    def _build():
        fig = go.Figure()
        _rsi_fan_bands(fig, proj_dates, pct)

        # Fitted trend through the recorded frontier, then the median projection.
        _hist_days = np.arange(0, (current['date'] - _base).days + 1, dtype=float)
        _hist_y = _inv_logit(_intercept + _slope * _hist_days) * 100
        _hist_dates = [_base + timedelta(days=int(d)) for d in _hist_days]
        fig.add_trace(go.Scatter(
            x=_hist_dates, y=_hist_y.tolist(), mode='lines',
            line=dict(color='#2c3e50', width=2.5),
            name=f"Fitted trend (2× odds:{_fit_dt:.0f}d)",
            hovertext=[f"{d.strftime('%b %d, %Y')}<br>Trend: {y:.1f}%"
                       for d, y in zip(_hist_dates, _hist_y)],
            hoverinfo='text'))
        _rsi_median_line(fig, proj_dates, pct[50], "{:.1f}%")

        for m in rsi_pts:
            _is_fr = m['is_frontier']
            fig.add_trace(go.Scatter(
                x=[m['date']], y=[m['cobench']],
                mode='markers+text',
                marker=dict(color='#4F8DFD' if _is_fr else '#aaaaaa', size=12,
                            symbol='circle' if _is_fr else 'circle-open',
                            line=dict(color='white' if _is_fr else '#777777', width=2)),
                text=[m['name']],
                textposition='top center',
                textfont=dict(size=10, color='#1a1a2e' if _is_fr else '#999999'),
                hovertext=f"{m['name']}<br>{_rsi_date_label(m)}<br>"
                          f"CoBench: {m['cobench']:.1f}%"
                          + (f"<br>{m['note']}" if m['note'] else ""),
                hoverinfo='text', showlegend=False))

        fig.add_hline(
            y=_RSI_SUBSTITUTION_BAR, line=dict(color='#e74c3c', width=1.5, dash='dash'),
            annotation_text=f"{_RSI_SUBSTITUTION_BAR:.0f}% — full substitution for "
                            "Anthropic research staff",
            annotation_position="top left",
            annotation_font=dict(size=11, color='#e74c3c'))
        _add_today_diamond(fig, 'Median projection', lambda v: f"{v:.0f}%", label="trend")
        _add_today_vline(fig)

        fig.update_layout(
            height=600,
            margin=dict(l=50, r=60, t=50, b=40),
            font=dict(color='#1a1a2e'),
            xaxis=dict(title="Release date",
                       range=[rsi_pts[0]['date'] - timedelta(days=25), proj_end_date],
                       **_RSI_AXIS),
            yaxis=dict(title="CoBench score (%)", range=[0, 100],
                       ticksuffix='%', **_RSI_AXIS),
            hovermode='closest',
            legend=dict(yanchor='bottom', y=0.02, xanchor='right', x=0.98,
                        bgcolor='rgba(255,255,255,0.95)', font=dict(color='#1a1a2e')),
            plot_bgcolor='white', paper_bgcolor='white')
        return fig
    st.plotly_chart(_fig_memo(_build), width="stretch")

    _fn_caption(
        "Source: "
        f"[Anthropic, Redacted Risk Report, August 2026, §3.4.3]({_RSI_SOURCE_URL}); "
        "scores read off Figure 3.4.3.A. Opus 5 and Mythos 5.1 are from the "
        f"[Fable 5.1 system card]({_RSI_SYSCARD_URL}), Figure 2.3.4.1.A, rescaled "
        "onto the Risk Report's problem set.",
        ("Opus 5 and Mythos 5.1",
         "“Mythos 5.1 scores slightly worse than Claude Opus 5 in this "
         "evaluation… The lower performance relative to Opus 5 may be an "
         "artifact of this particular evaluation, as our qualitative sense is "
         "that Mythos 5.1 is somewhat more useful for performing this kind of "
         "work internally than Opus 5 (though not dramatically so); one possible "
         "explanation for this result is that Mythos 5.1 tends to run somewhat "
         "shorter investigations for the same token budget on these evaluation "
         "transcripts.” — Fable 5.1 & Mythos 5.1 system card, p. 37"))


def _render_rsi_automation(end_year):
    """The automation ladder, and AL5 projected off it — one chart.

    Charts the cumulative share at AL2+, AL3+ and AL4+ (the rungs the figure
    resolves), projects AL4, and carries AL5 as the AL4 rung shifted by the
    ladder's own step. Each measured rung is fitted on the log-odds like
    CoBench; AL5 is not fitted at all, because it is never observed.
    """
    _fn_line(
        "The other sections measure how well models score or how much "
        "they produce. This one rates the work itself: the share of "
        "Anthropic's AI R&D work at each rung of Epoch's automation "
        "scale, from **AI assists** up to **no human in the loop**.",
        ("rates the work itself",
         "Anthropic sorts its AI R&D into 542 workstreams from the records "
         "people and agents leave in internal channels and documents, weights "
         "each by the staff time it took in July 2026, and has a Claude judge "
         "rate each against Epoch's automation levels. Anthropic's figure "
         "has a bar a week, each covering the previous 30 days; this chart "
         "averages each month's bars."),
        ("no human in the loop",
         "AL5. The rung below it, AL4, is the model “completing most of "
         "the task end-to-end from a high-level prompt, while the human "
         "supervises” — so AL4 is not a measure of unsupervised "
         "research, and AL5 is."))

    rows = load_rsi_automation()
    fitted_rows = [r for r in rows if r['fitted']]
    base, icpt, slope = _rsi_auto_fit(rows)
    cur = fitted_rows[-1]
    lag = _rsi_al5_lag(rows)

    _fn_line(
        "⚠️ **AL5 has no measurements at all** — it is zero in "
        "every rated month. Its curve below is the AL4 rung shifted by the "
        "spacing of the rungs beneath it, which is an assumption about the "
        "step that removes the human, not a reading of it.",
        ("the spacing of the rungs beneath it",
         "Each level's curve is close to the one below it shifted right in "
         "time — the rungs are near-parallel in log-odds, within 50% of "
         "each other's rate, which is what makes the shift meaningful. "
         "AL2+→AL3+ and AL3+→AL4+ are the two steps the figure "
         "resolves; AL4+→AL5 is this section's extrapolation of them."),
        ("the step that removes the human",
         "Every measured step is the model doing more of a task while a "
         "person still supervises. AL5 is the person leaving. Nothing in the "
         "data says a boundary of that kind is spaced like the ones inside "
         "supervised work — trust, verification and accountability "
         "plausibly gate it — and the band below does not contain that "
         "possibility."))

    lag_days = _render_rsi_auto_steps(rows, lag)
    _render_rsi_auto_chart(rows, fitted_rows, (base, icpt, slope), cur, lag,
                           lag_days, end_year)
    _render_rsi_auto_caption()


def _render_rsi_auto_steps(rows, lag):
    """The ladder's steps as cards, the AL4 and AL5 milestone cards, and the AL4 to
    AL5 lag input; returns the lag in days (None when the ladder has no lag)."""
    if lag is None:
        return None
    steps = _rsi_auto_ladder(rows)
    cols = st.columns(len(steps) + 3)
    for col, (lo, hi, days) in zip(cols, steps):
        spread = _rsi_auto_lag_spread(rows, lo, hi)
        with col:
            st.metric(f"{lo.upper()}+ → {hi.upper()}+",
                      _pc_span(days / 30.44),
                      help="Measured: how far the upper rung's fitted "
                           "curve trails the lower one at "
                           f"{_RSI_AUTO_LADDER_REF:.0f}%. The rungs are "
                           "near-parallel but the higher ones climb "
                           "slightly faster, so the gap depends a little "
                           "on where it is read: over "
                           f"{_RSI_AUTO_REF_SWEEP[0]:.0f}–"
                           f"{_RSI_AUTO_REF_SWEEP[-1]:.0f}% it runs "
                           f"{spread[0] / 30.44:.1f}–"
                           f"{spread[1] / 30.44:.1f} months.")
    with cols[-3]:
        st.metric("AL4+ → AL5 (assumed)",
                  _pc_span(lag['ladder'] / 30.44),
                  help="Not measured. The measured steps continue by "
                       f"about {(steps[-1][2] - steps[-2][2]) / 30.44:+.1f} "
                       "months each, and this extends that increment one "
                       "rung past the data.")
    # When each rung reaches the milestone bar: the cards in the
    # Capabilities Milestones row below, read off the same cached draws.
    comps, *_ = _pc_rsi_components(
        _today(),
        st.session_state.get("rsi_timing", _RSI_DEFAULTS["rsi_timing"]),
        _pc_condition_setting(),
        st.session_state.get("rsi_notyet_ramp", _RSI_DEFAULTS["rsi_notyet_ramp"]))
    by_slug = {c[0]: c for c in comps}
    for col, slug, label, help in (
            (cols[-2], f"rdauto_{_RSI_AUTO_TARGET:.0f}",
             f"AL4 reaches {_RSI_AUTO_TARGET:.0f}%",
             "Claude leading this share of Anthropic's model R&D, a person "
             "supervising: the fitted AL4 rung."),
            (cols[-1], f"al5_{_RSI_AL5_TARGET:.0f}",
             f"AL5 reaches {_RSI_AL5_TARGET:.0f}% (trend alone)",
             "Fully autonomous model R&D: the AL4 date shifted by the assumed "
             "AL4 \u2192 AL5 lag, raised so AL5 would still be invisible in the "
             "latest month, as it is. At a constant pace; the milestone card "
             "below follows the takeoff simulation instead.")):
        if slug in by_slug:
            early, med, late = _pc_eta_dates(by_slug[slug][2], by_slug[slug][3])
            with col:
                st.metric(label, f"{med:%b %Y}", help=help)
                st.caption(f"80% CI: {early:%b %Y} \u2013 {late:%b %Y}")

    with st.expander("Assumption: the AL4 → AL5 lag"):
        lag_mo = _ss_number_input(
            st, "Months AL5 trails AL4", "rsi_al5_lag_mo",
            float(round(lag['lag'] / 30.44, 1)),
            min_value=0.0, max_value=120.0, step=0.5,
            help="Moves this chart's AL5 fan only: the takeoff model, and the AL5 "
                 "milestone card read from it, keep the ladder's own gap. "
                 "The band's median; the default is the censored ladder "
                 "extrapolation. Raise it to price in that removing the "
                 "supervisor is a harder step than any rung measured "
                 "inside supervised work; the band already has a long "
                 "tail, its 90th percentile at "
                 f"{_RSI_AL5_TAU_HI_MULT:g}× whatever is set here and "
                 f"never below {max(lag['slow'] * _RSI_AL5_TAU_HI_MULT, _RSI_AL5_TAU_HI_MIN_DAYS) / 30.44:.0f} "
                 "months: the larger of twice the lag read off the last four AL4 "
                 "months alone and 4 years, a judgment rather than a fit. No draw is shorter than "
                 f"{lag['floor'] / 30.44:.1f} months, the shortest step "
                 "measured between rungs.")
    lag_days = max(float(lag_mo) * 30.44, 1.0)
    return lag_days


def _render_rsi_auto_chart(rows, fitted_rows, fit, cur, lag, lag_days, end_year):
    """The automation ladder chart: the AL4 fan and AL5 shifted off the same draws,
    the measured rungs, and the bar."""
    base, icpt, slope = fit

    def _build():
        fig = go.Figure()
        x_end = cur['date']

        if slope > 0:
            dt = np.log(2) / slope
            n = N_SAMPLES
            proj_slope = np.log(2) / np.maximum(
                _lognormal_around(dt, *_rsi_auto_dt_ci(rows, round(dt)), n=n), 1.0)
            _cur, centre, sigma = _rsi_auto_start(rows)
            start_logit = np.random.normal(centre, sigma, n)

            horizon = max((datetime(end_year, 12, 31) - cur['date']).days, 1)
            pdays = _fan_days(horizon)
            pdates = [cur['date'] + timedelta(days=int(d)) for d in pdays]
            x_end = pdates[-1]

            # AL4 and AL5 come off the *same* sampled paths — AL5 is those paths
            # shifted per sample — so the two fans cannot tell different stories
            # about the rung they share.
            shifts = {'al4': np.zeros(n)}
            if lag_days is not None:
                shifts['al5'] = _rsi_al5_tau_draws(lag_days, n, lag['slow'], lag['floor'])
            bands = {
                'al4': [(5, 95, 'rgba(52,152,219,0.10)'),
                        (10, 90, 'rgba(52,152,219,0.18)'),
                        (25, 75, 'rgba(52,152,219,0.28)')],
                'al5': [(5, 95, 'rgba(155,89,182,0.10)'),
                        (10, 90, 'rgba(155,89,182,0.18)'),
                        (25, 75, 'rgba(155,89,182,0.28)')]}
            medians = {}
            for key, shift in shifts.items():
                pct = _fan_pctiles(start_logit, proj_slope, pdays,
                                   (5, 10, 25, 50, 75, 90, 95), logit=True, shift=shift)
                medians[key] = pct[50]
                for i, (lo, hi, color) in enumerate(bands[key]):
                    fig.add_trace(go.Scatter(
                        x=pdates + pdates[::-1],
                        y=list(pct[hi]) + list(pct[lo][::-1]),
                        fill='toself', fillcolor=color, line=dict(width=0),
                        # One legend entry per fan, not per band.
                        name=f"{key.upper()}{'+' if key == 'al4' else ''} "
                             "50/80/90% CI",
                        hoverinfo='skip', showlegend=(i == 0)))

            hdays = np.arange(0, (cur['date'] - base).days + 1, dtype=float)
            hdates = [base + timedelta(days=int(d)) for d in hdays]
            hy = _inv_logit(icpt + slope * hdays) * 100
            fig.add_trace(go.Scatter(
                x=hdates, y=hy.tolist(), mode='lines',
                line=dict(color='#2c3e50', width=2.5),
                name=f"AL4+ fitted trend (2× odds:{dt:.0f}d)",
                hovertext=[f"{d.strftime('%b %d, %Y')}<br>Trend: {y:.1f}%"
                           for d, y in zip(hdates, hy)],
                hoverinfo='text'))
            for key, med in medians.items():
                fig.add_trace(go.Scatter(
                    x=pdates, y=med.tolist(), mode='lines',
                    line=dict(color=_RSI_AUTO_COLORS[key], width=2.5, dash='dash'),
                    name=(f"{key.upper()}+ median projection" if key == 'al4'
                          else "AL5 median (assumed lag)"),
                    hovertext=[f"{d.strftime('%b %d, %Y')}<br>"
                               f"{key.upper()} median: {y:.1f}%"
                               for d, y in zip(pdates, med)],
                    hoverinfo='text'))

        # The rungs below AL4, as measured context. Saturated months draw hollow:
        # they are real readings, but a share pinned against 100 carries no rate,
        # so they are excluded from that rung's fit.
        for key in ('al2', 'al3'):
            usable = {id(r) for r in _rsi_auto_points(rows, key)}
            fig.add_trace(go.Scatter(
                x=[r['date'] for r in rows], y=[r[key] for r in rows],
                mode='lines', line=dict(color=_RSI_AUTO_COLORS[key], width=2),
                name=_RSI_AUTO_LABELS[key],
                hovertext=[f"{r['date']:%b %Y}<br>{_RSI_AUTO_LABELS[key]}: "
                           f"{r[key]:.1f}%"
                           + ("" if id(r) in usable else
                              "<br>at the ceiling — charted, not fitted")
                           for r in rows],
                hoverinfo='text'))
            sat = [r for r in rows if id(r) not in usable]
            if sat:
                fig.add_trace(go.Scatter(
                    x=[r['date'] for r in sat], y=[r[key] for r in sat],
                    mode='markers',
                    marker=dict(color='white', size=7,
                                line=dict(color=_RSI_AUTO_COLORS[key], width=2)),
                    hoverinfo='skip', showlegend=False))

        # AL4: the months under 1% hollow at zero, the fitted ones with the
        # figure's own 90% whiskers.
        unfit = [r for r in rows if not r['fitted']]
        if unfit:
            fig.add_trace(go.Scatter(
                x=[r['date'] for r in unfit], y=[r['al4'] for r in unfit],
                mode='markers',
                marker=dict(color='#aaaaaa', size=7, symbol='circle-open',
                            line=dict(color='#777777', width=1.5)),
                hovertext=[f"{r['date']:%b %Y}<br>AL4 under 1%<br>"
                           "charted at zero, not fitted" for r in unfit],
                hoverinfo='text', showlegend=False))
        fig.add_trace(go.Scatter(
            x=[r['date'] for r in fitted_rows], y=[r['al4'] for r in fitted_rows],
            mode='markers+lines',
            line=dict(color=_RSI_AUTO_COLORS['al4'], width=2),
            marker=dict(color=_RSI_AUTO_COLORS['al4'], size=11,
                        line=dict(color='white', width=2)),
            name=_RSI_AUTO_LABELS['al4'],
            error_y=dict(type='data', symmetric=False,
                         array=[r['hi'] - r['al4'] for r in fitted_rows],
                         arrayminus=[r['al4'] - r['lo'] for r in fitted_rows],
                         color='rgba(79,141,253,0.85)', thickness=1.5, width=5),
            hovertext=[f"{r['date']:%b %Y}<br>AL4 or above: {r['al4']:.0f}%<br>"
                       f"90% measurement interval: {r['lo']:.1f}–{r['hi']:.1f}%"
                       for r in fitted_rows],
            hoverinfo='text'))
        # AL5's own measurements, zero every month, as a line: AL4's pre-March
        # zeros sit on the same points. The axis floor sits below zero so the
        # axis line does not hide it.
        fig.add_trace(go.Scatter(
            x=[r['date'] for r in rows], y=[0.0] * len(rows),
            mode='lines',
            line=dict(color=_RSI_AUTO_COLORS['al5'], width=3),
            name='AL5 measured (zero every month)',
            hovertext=[f"{r['date']:%b %Y}<br>No AL5 band<br>"
                       f"below the figure's ~{_RSI_AUTO_FLOOR:g}pt floor"
                       for r in rows],
            hoverinfo='text'))

        # One bar, two crossings: both rungs are dated against the same level, so
        # the gap between where the fans meet it is the ladder's step made visible.
        fig.add_hline(
            y=_RSI_AUTO_TARGET, line=dict(color='#e74c3c', width=1.5, dash='dash'),
            annotation_text=f"{_RSI_AUTO_TARGET:.0f}% — of AI R&D work: "
                            "led by Claude (AL4+), then unsupervised (AL5)",
            annotation_position="top left",
            annotation_font=dict(size=11, color='#e74c3c'))
        _add_today_diamond(fig, 'AL4+ median projection', lambda v: f"{v:.0f}%", label="AL4+ trend")
        _add_today_diamond(fig, 'AL5 median (assumed lag)', lambda v: f"{v:.1f}%",
                           label="AL5", color='#c0392b', position='top right')
        _add_today_vline(fig)

        fig.update_layout(
            height=580, margin=dict(l=50, r=60, t=86, b=40),
            font=dict(color='#1a1a2e'),
            xaxis=dict(title="Month rated",
                       range=[rows[0]['date'] - timedelta(days=20), max(x_end, rows[-1]['date'])],
                       **_RSI_AXIS),
            yaxis=dict(title="Share of AI R&D work at this level or above",
                       range=[-3, 100], tick0=0, dtick=20, ticksuffix='%',
                       **_RSI_AXIS),
            hovermode='closest',
            # Above the plot: nine keys inside it would sit on top of the AL5 fan
            # whichever corner they took, the chart being full left to right.
            legend=dict(orientation='h', yanchor='bottom', y=1.02,
                        xanchor='left', x=0, font=dict(color='#1a1a2e', size=11)),
            plot_bgcolor='white', paper_bgcolor='white')
        return fig
    st.plotly_chart(_fig_memo(_build), width="stretch")


def _render_rsi_auto_caption():
    """The ladder chart's source line and its notes."""
    _fn_caption(
        "Cumulative shares on a frozen basket of tasks, judged by a model. "
        "Only AL4 is fitted — the rungs below it are against the ceiling "
        "and AL5 is never observed at all. The bar is this app's, not the "
        f"post's. Source: [Anthropic R&D Automation Index "
        f"{_RSI_AUTO_VERSION}]({_RSI_AUTO_SOURCE_URL}), digitized from the "
        "figure's weekly bars and averaged by month.",
        ("Cumulative shares",
         "Each line is “at this level or above” — the stacked "
         "figure's band boundaries, not a band's own height. Cumulative "
         "because that is the monotone quantity a bounded fit wants: a single "
         "band's height rises and then falls as work moves up past it, which "
         "is why the AL3 band is shrinking while AL3+ still climbs."),
        ("the rungs below it are against the ceiling",
         "AL2+ passes 99% in May 2026 and AL1+ in December 2025. A share "
         "that close to 100 carries no rate — one pixel of digitization "
         "moves its log-odds further than a month of progress does — so "
         "those months are charted hollow and dropped before fitting. AL3+ is "
         "the one rung that spans a full climb."),
        ("AL5 is never observed at all",
         "So its band carries the AL4 fit's uncertainty and the lag's, and "
         "not the question of whether a ladder measured inside supervised "
         "work says anything about the step that removes the supervisor. That "
         "is the dominant uncertainty here, it is structural rather than "
         "statistical, and no band can express it: if full autonomy is gated "
         "by verification and accountability rather than by capability, this "
         "curve is measuring the wrong thing rather than measuring it "
         "imprecisely."),
        ("judged by a model",
         "A Claude judge assigned the levels and agreed with staff about as "
         "often as staff agreed with each other: in the July edition, exactly "
         "59% of the time against 35% between two humans, the disagreement "
         "concentrated at the AL3/AL4 boundary this series is drawn at."),
        ("digitized from the figure",
         "The figure prints one number, 51% for its last bar (Nov 28), which "
         "this reading reproduces; November's average is lower because the "
         "share climbed through the month. AL4 is read off the figure's AL4+ line; the "
         "other rungs off the band edges. Reading AL4's band edge the same "
         "way and comparing it to the line is the calibration guard on that "
         "method: the two agree within 0.4 points."),
        ("The bar is this app's, not the post's",
         f"The post names no threshold. {_RSI_AUTO_TARGET:.0f}% is the app's "
         "choice for both rungs — one level, so the gap between the two "
         "crossings is the ladder's own step. A majority would not do for "
         "AL4: the fitted trend has already passed one, so it would date "
         "nothing."))


def _render_rsi_survey(end_year):
    """The report's other substitution series: self-reported researcher uplift.

    Fitted and projected the same way the CoBench half is, but on the log of
    the gain over no AI (`_rsi_survey_fit`) rather than log-odds: an output
    multiple has no ceiling to bound it against, so its gain compounds the way
    METR's horizon does.
    """

    rows = load_rsi_survey()
    base, intercept, slope = _rsi_survey_fit(rows)
    cur = rows[-1]

    def _build():
        fig = go.Figure()

        if slope > 0:
            dt = np.log(2) / slope
            n = N_SAMPLES
            proj_slope = np.log(2) / np.maximum(
                _lognormal_around(dt, *_rsi_survey_dt_ci(rows, dt), n=n), 1.0)
            fitted = intercept + slope * (cur['date'] - base).days
            centre, sigma = _fan_start_on_trend(fitted, _rsi_log_gain(cur['uplift']),
                                       np.log(_RSI_SURVEY_POS_FACTOR) / 1.282)
            start_log = np.random.normal(centre, sigma, n)

            pdays = _fan_days(max((datetime(end_year, 12, 31) - cur['date']).days, 1))
            pdates = [cur['date'] + timedelta(days=int(d)) for d in pdays]
            pct = {q: v + 1 for q, v in _fan_pctiles(
                start_log, proj_slope, pdays, (5, 10, 25, 50, 75, 90, 95)).items()}

            _rsi_fan_bands(fig, pdates, pct)

            hdays = np.arange(0, (cur['date'] - base).days + 1, dtype=float)
            hdates = [base + timedelta(days=int(d)) for d in hdays]
            trend = 1 + np.exp(intercept + slope * hdays)
            fig.add_trace(go.Scatter(
                x=hdates, y=trend.tolist(), mode='lines',
                line=dict(color='#2c3e50', width=2.5),
                name=f"Fitted trend (gain over no AI 2×:{dt:.0f}d)",
                hovertext=[f"{d.strftime('%b %d, %Y')}<br>Trend: ~{y:.1f}×"
                           for d, y in zip(hdates, trend)],
                hoverinfo='text'))
            _rsi_median_line(fig, pdates, pct[50], "~{:.1f}×")
            x_end = pdates[-1]
            y_top = min(float(pct[95][-1]), _PC_RSI_SURVEY_TARGET_X * _RSI_MULTIPLE_VIEW)
            y_top = max(y_top, _PC_RSI_SURVEY_TARGET_X * 1.3)
        else:
            x_end, y_top = cur['date'], _PC_RSI_SURVEY_TARGET_X * 1.3

        for r in rows:
            if 'lo' in r:
                fig.add_trace(go.Scatter(
                    x=[r['date'], r['date']], y=[r['lo'], r['hi']],
                    mode='lines', line=dict(color='#4F8DFD', width=1.5),
                    opacity=0.35, hoverinfo='skip', showlegend=False))
            _est = r.get('estimated', False)
            _metr = r.get('metr', False)
            fig.add_trace(go.Scatter(
                x=[r['date']], y=[r['uplift']], mode='markers+text',
                marker=dict(color='white' if _est else '#4F8DFD', size=13,
                            symbol='triangle-up' if _metr else 'circle',
                            line=dict(color='#4F8DFD', width=2) if _est
                            else dict(color='white', width=2)),
                text=[r['name'] + (' (est.)' if _est else '')],
                # METR's readings label to the right, so two rounds on one date
                # don't collide; Model 4's goes above, clear of today's diamond.
                textposition=_RSI_SURVEY_LABEL_AT.get(
                    r['name'], 'bottom center' if _est else
                    'middle right' if _metr else 'top center'),
                textfont=dict(size=10, color='#999999' if _est else '#1a1a2e'),
                hovertext=f"{r['name']}<br>{r['date'].strftime('%b %Y')}<br>"
                          f"~{r['uplift']:g}× output vs no AI<br>{r['note']}",
                hoverinfo='text', showlegend=False))

        fig.add_hline(y=_PC_RSI_SURVEY_TARGET_X,
                      line=dict(color='#e74c3c', width=1.5, dash='dash'))
        # By hand, not `annotation_text`: on a log axis plotly reads an
        # annotation's y as the exponent and parks the label off the chart.
        fig.add_annotation(
            xref='x domain', x=0.01, y=np.log10(_PC_RSI_SURVEY_TARGET_X),
            yanchor='bottom', xanchor='left', showarrow=False,
            text=f"{_PC_RSI_SURVEY_TARGET_X:.0f}× — the milestone bar, " + (
                f"passed by {cur['name']}" if cur['uplift'] >= _PC_RSI_SURVEY_TARGET_X
                else f"{np.log2(_PC_RSI_SURVEY_TARGET_X / cur['uplift']):.1f} "
                     "doublings past the last round"),
            font=dict(size=11, color='#e74c3c'))
        _add_today_diamond(fig, 'Median projection', lambda v: f"~{v:.1f}×", label="trend", log=True)
        _add_today_vline(fig)
        fig.update_layout(
            height=480, margin=dict(l=50, r=60, t=40, b=40),
            font=dict(color='#1a1a2e'),
            xaxis=dict(title="Survey round",
                       range=[base - timedelta(days=30), max(x_end, rows[-1]['date'])],
                       **_RSI_AXIS),
            yaxis=dict(title="Self-reported output vs. no AI assistance",
                       type='log', range=[np.log10(0.8), np.log10(y_top * 1.3)],
                       # Decades only, as on the merged-code chart: the default
                       # log axis labels every minor tick and buries them.
                       dtick=1, ticksuffix='x',
                       **_RSI_AXIS),
            hovermode='closest',
            legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01,
                        bgcolor='rgba(255,255,255,0.95)', font=dict(color='#1a1a2e')),
            plot_bgcolor='white', paper_bgcolor='white')
        return fig
    st.plotly_chart(_fig_memo(_build), width="stretch")

    _n_rounds = len(rows)
    _fn_caption(
        "Anthropic surveys its own technical staff on productivity uplift per "
        f"frontier model: {_TK_NUMBER_WORDS[_n_rounds] if _n_rounds < 10 else _n_rounds} "
        f"rounds since {rows[0]['date']:%b %Y}, the latest {cur['name']} at "
        f"~{cur['uplift']:g}×. The rounds differ in sample and statistic, and the "
        "trend is fitted on the log of the gain over no AI (the multiple less 1). Source: "
        f"[Redacted Risk Report, August 2026, \u00a73.4.2]({_RSI_SOURCE_URL}), "
        f"the corresponding Claude system cards and [METR's chart]({_METR_ACCEL_SOURCE_URL}).",
        ("differ in sample and statistic",
         "Targeted surveys of heavy users and broad opt-in Slack polls, medians and "
         "geometric means; the METR-chart rounds are polls METR calls very loose "
         "evidence. Hover a point for its own note."),
        ("fitted on the log of the gain over no AI", f"All {_n_rounds} points, projected the "
                                              "way the CoBench fan above is, but "
                                              "only a year out \u2014 compounded "
                                              "further it leaves the chart, which "
                                              "is a fact about the fit rather "
                                              "than about the future."))


def _render_rsi_code(end_year):
    """Anthropic's own merged-code volume per engineer.

    The counted counterpart to the self-reported survey above, fitted the same
    way — OLS on log(multiple) — over the quarters from 2025 on.
    """
    _fn_line(
        "The survey asks staff how much faster they are; this counts what "
        "they ship. Lines of code changed per active contributor each quarter, "
        "against the pre-2025 average.",
        ("Lines of code changed per active contributor",
         "Lines added plus lines deleted, tests and agent-written changes "
         "included, each change capped at the 99th percentile of size. An "
         "active contributor is anyone who committed code in the previous "
         "twelve months."))

    rows = load_rsi_code()
    base, icpt, slope = _rsi_code_fit(rows)
    cur = rows[-1]
    oai, oai_q = _rsi_openai_code_shown(), load_rsi_openai_code_quarters()

    def _build():
        fig = go.Figure()

        if slope > 0:
            dt = np.log(2) / slope
            n = N_SAMPLES
            proj_slope = np.log(2) / np.maximum(
                _lognormal_around(dt, *_rsi_code_dt_ci(rows, dt), n=n), 1.0)
            fitted = icpt + slope * (cur['date'] - base).days
            start_log = np.random.normal(*_fan_start_on_trend(
                fitted, np.log(cur['mult']), np.log(_RSI_CODE_POS_FACTOR) / 1.282), n)

            pdays = _fan_days(max((datetime(end_year, 12, 31) - cur['date']).days, 1))
            pdates = [cur['date'] + timedelta(days=int(d)) for d in pdays]
            pct = _fan_pctiles(start_log, proj_slope, pdays, (5, 10, 25, 50, 75, 90, 95))

            _rsi_fan_bands(fig, pdates, pct, rgb='217,119,87')

            hdays = np.arange(0, (cur['date'] - base).days + 1, dtype=float)
            hdates = [base + timedelta(days=int(d)) for d in hdays]
            hy = np.exp(icpt + slope * hdays)
            fig.add_trace(go.Scatter(
                x=hdates, y=hy.tolist(), mode='lines',
                line=dict(color='#D97757', width=2.5),
                name=f"Anthropic fitted trend (2×:{dt:.0f}d)",
                hovertext=[f"{d.strftime('%b %d, %Y')}<br>Trend: {y:.1f}×"
                           for d, y in zip(hdates, hy)],
                hoverinfo='text'))
            _rsi_median_line(fig, pdates, pct[50], "{:.1f}×", color='#D97757')
            x_end = pdates[-1]
            y_top = min(float(pct[95][-1]), _RSI_CODE_TARGET * _RSI_MULTIPLE_VIEW)
            y_top = max(y_top, _RSI_CODE_TARGET * 1.3)
        else:
            x_end, y_top = cur['date'], _RSI_CODE_TARGET * 1.3

        # OpenAI's series on its own pre-2025 = 1x baseline, outside Anthropic's fit; its
        # own trend, the one its card dates, runs dotted to the axis's end.
        o_base, o_icpt, o_slope = _rsi_code_fit(oai_q)
        if o_slope > 0:
            o_days = np.linspace(0, (x_end - o_base).days, 60)
            o_y = np.exp(o_icpt + o_slope * o_days)
            o_dates = [o_base + timedelta(days=float(d)) for d in o_days]
            fig.add_trace(go.Scatter(
                x=o_dates, y=o_y, mode='lines',
                line=dict(color='#4F8DFD', width=1.5, dash='dot'),
                name=f"OpenAI fitted trend (2×:{np.log(2) / o_slope:.0f}d)",
                hovertext=[f"{d:%b %d, %Y}<br>OpenAI trend: {y:.1f}×"
                           for d, y in zip(o_dates, o_y)],
                hoverinfo='text'))
        fig.add_trace(go.Scatter(
            x=[r['date'] for r in oai], y=[r['mult'] for r in oai],
            mode='lines', line=dict(color='#4F8DFD', width=2),
            name="OpenAI, lines changed",
            hovertext=[f"{r['date']:%b %d, %Y}<br>OpenAI: {r['mult']:.2f}× its pre-2025 "
                       "average<br>lines changed per active contributor, 28-day "
                       "average, tests excluded" for r in oai],
            hoverinfo='text'))

        # The quarters themselves: a light connector so the quarters read as a
        # series, then markers — small, pale and hollow for the unfitted baseline bars,
        # hollow orange for the partial quarter, as the survey draws its estimate.
        fig.add_trace(go.Scatter(
            x=[r['date'] for r in rows], y=[r['mult'] for r in rows],
            mode='lines', line=dict(color='rgba(217,119,87,0.45)', width=1.5),
            hoverinfo='skip', showlegend=False))
        for grp, marker in [
                ([r for r in rows if not r['fitted']],
                 dict(color='rgba(217,119,87,0.6)', size=8, symbol='circle-open',
                      line=dict(color='rgba(217,119,87,0.6)', width=2))),
                ([r for r in rows if r['fitted'] and not r['partial']],
                 dict(color='#D97757', size=11,
                      line=dict(color='white', width=2))),
                ([r for r in rows if r['partial']],
                 dict(color='white', size=11,
                      line=dict(color='#D97757', width=2)))]:
            if not grp:
                continue
            fig.add_trace(go.Scatter(
                x=[r['date'] for r in grp], y=[r['mult'] for r in grp],
                mode='markers', marker=marker,
                hovertext=[_rsi_code_hover(r) for r in grp],
                hoverinfo='text', showlegend=False))

        fig.add_hline(y=_RSI_CODE_TARGET,
                      line=dict(color='#e74c3c', width=1.5, dash='dash'))
        # By hand, not `annotation_text`: on a log axis plotly reads an
        # annotation's y as the exponent.
        fig.add_annotation(
            xref='x domain', x=0.99, y=np.log10(_RSI_CODE_TARGET),
            yanchor='bottom', xanchor='right', showarrow=False,
            text=f"{_RSI_CODE_TARGET:.0f}× — one engineer shipping what "
                 f"{_RSI_CODE_TARGET:.0f} did before 2025",
            font=dict(size=11, color='#e74c3c'))
        _add_today_diamond(fig, 'Median projection', lambda v: f"{v:.1f}×", label="trend", log=True,
                           color='#D97757')
        _add_today_vline(fig)

        fig.update_layout(
            height=480, margin=dict(l=50, r=60, t=50, b=40),
            font=dict(color='#1a1a2e'),
            xaxis=dict(title="Quarter",
                       range=[_RSI_CODE_CHART_FROM, max(x_end, cur['date'])],
                       **_RSI_AXIS),
            yaxis=dict(title="Code per active contributor "
                             "(× own pre-2025 average)",
                       type='log', range=[np.log10(0.5), np.log10(y_top * 1.3)],
                       # Decades only: the default log axis labels every minor
                       # tick, and three decades of them bury the four that matter.
                       dtick=1, ticksuffix='x',
                       **_RSI_AXIS),
            hovermode='closest',
            # Top left, the target's label at the right: the series climbs left to right,
            # so the fan owns the bottom right corner too by the end.
            legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01,
                        bgcolor='rgba(255,255,255,0.95)', font=dict(color='#1a1a2e')),
            plot_bgcolor='white', paper_bgcolor='white')
        return fig
    st.plotly_chart(_fig_memo(_build), width="stretch")

    _fn_caption(
        "Output volume, not research progress; the last quarter is partial "
        "and the fit uses the quarters from 2025 on. The blue line is OpenAI's, "
        "fitted on its own. Sources: "
        f"[Anthropic, *How AI is changing AI research*]({_RSI_CODE_SOURCE_URL}), "
        f"digitized from the figure and averaged by quarter; [OpenAI, *The jagged frontier*]"
        f"({_RSI_OPENAI_CODE_SOURCE_URL}), the chart's own data.",
        ("The blue line is OpenAI's", "Lines changed per active contributor, a "
                                        "28-day average with tests excluded, each "
                                        "lab against its own pre-2025 average. "
                                        "Anthropic's count includes tests, so the "
                                        "two levels are not like for like; the "
                                        "slopes are the comparison. Its card dates "
                                        "its own trend, by the same rule."),
        ("Output volume", "Lines changed per contributor. A coding model "
                          "writes more lines for the same task, so some of "
                          "the multiple is verbosity rather than work done "
                          "— it measures how much code ships, not how "
                          "much research it settles."),
        ("the last quarter is partial", "It averages the weeks through "
                                        f"{cur['through']:%b %d} and is plotted "
                                        "at the middle of those days. The "
                                        "series' latest 28-day average is "
                                        "higher: 146×."),
        ("the quarters from 2025 on", "The earlier bars are the baseline the "
                                      "multiple is taken against — they "
                                      "average to 1 by construction, so there "
                                      "is no trend in them to fit. They are "
                                      "drawn hollow."))


def _render_rsi_experiments(end_year):
    _fn_line(
        "Experiments per active experimenter, relative to 2025. "
        "Four-week trailing average; threshold: 10×.",
        ("Experiments per active experimenter",
         "Neptune experiment counts exclude evaluations and automated runs. "
         "Each owner namespace contributes at most 100 experiments per day. "
         "The weekly count is divided by that week's active experimenters, "
         "then averaged over four weeks."))
    rows = load_rsi_experiments()
    base, icpt, slope = _rsi_experiment_fit(rows)
    cur = rows[-1]['date']
    end = max(datetime(end_year, 12, 31), cur)
    def _build():
        fig = go.Figure()
        draws = _rsi_experiment_draws(rows)
        y_top = _RSI_EXPERIMENT_TARGET * 1.3
        if draws is not None:
            starts, slopes = draws
            days = _fan_days((end - cur).days)
            dates = [cur + timedelta(days=float(d)) for d in days]
            pct = _fan_pctiles(starts, slopes, days, (5, 10, 25, 50, 75, 90, 95))
            for lo, hi, alpha in [(5, 95, 0.10), (10, 90, 0.18), (25, 75, 0.28)]:
                fig.add_trace(go.Scatter(
                    x=dates + dates[::-1], y=list(pct[hi]) + list(pct[lo][::-1]),
                    fill='toself', fillcolor=f'rgba(52,152,219,{alpha})',
                    line=dict(width=0), name=f'{hi - lo}% CI', hoverinfo='skip'))
            fig.add_trace(go.Scatter(
                x=dates, y=pct[50], mode='lines', name='Median projection',
                line=dict(color='#2c3e50', dash='dash'),
                hovertemplate='%{x|%b %d, %Y}<br>Median: %{y:.2f}×<extra></extra>'))
            fit_dates = [r['date'] for r in rows]
            fig.add_trace(go.Scatter(
                x=fit_dates,
                y=np.exp(icpt + slope * np.array([(d - base).days for d in fit_dates])),
                mode='lines', name=f'Fitted trend (2×:{np.log(2) / slope:.0f}d)',
                line=dict(color='#2c3e50'), hoverinfo='skip'))
            y_top = max(y_top, float(pct[95][-1]))
        fig.add_trace(go.Scatter(
            x=[r['date'] for r in rows], y=[r['mult'] for r in rows],
            mode='lines+markers', name='OpenAI observations',
            line=dict(color='#4F8DFD'),
            hovertemplate='Week: %{x|%b %d, %Y}<br>Experiments / active experimenter: '
                          '%{y:.2f}× (2025 = 1×)<extra></extra>'))
        fig.add_hline(y=_RSI_EXPERIMENT_TARGET,
                      line=dict(color='#e74c3c', dash='dash'))
        fig.add_annotation(xref='x domain', x=0.01, y=np.log10(_RSI_EXPERIMENT_TARGET),
                           text='10× the 2025 baseline', showarrow=False,
                           xanchor='left', yanchor='bottom', font=dict(color='#e74c3c'))
        # Where the trend stands today, not Takeoff's pace (that is METR's, set apart).
        _add_today_diamond(fig, 'Median projection', lambda v: f"{v:.1f}×",
                           label="trend", log=True)
        _add_today_vline(fig)
        fig.update_layout(
            height=480, margin=dict(l=50, r=60, t=50, b=40),
            xaxis=dict(title='Week', range=[base - timedelta(days=7), end],
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            yaxis=dict(title='Experiments per active experimenter (× 2025)',
                       type='log', range=[np.log10(0.5), np.log10(y_top * 1.3)],
                       dtick=1, ticksuffix='x',
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            hovermode='closest', plot_bgcolor='white', paper_bgcolor='white',
            font=dict(color='#1a1a2e'),
            legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.95)',
                        font=dict(color='#1a1a2e')),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e',
                            bordercolor='#5c6370'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)
    _fn_caption(
        f"Source: [OpenAI, *Research acceleration*]({_RSI_EXPERIMENT_SOURCE_URL}), "
        "‘Research experiments per active experimenter’ (updated Dec 2026); all "
        f"{len(rows)} weekly values, from the chart's data. "
        "Experiment volume is a proxy for research progress. Projection bands are illustrative.",
        ("Experiment volume is a proxy for research progress",
         "The source does not control for compute growth or changes in who runs "
         "experiments. More experiments do not necessarily imply more useful results."),
        ("Projection bands are illustrative",
         f"OLS on log(multiple), {rows[0]['date']:%B}–{cur:%B %Y}. An 80% doubling-time range "
         "of half to twice the fitted value and an 80% position range of fitted "
         "value divided/multiplied by 1.3. These are modeling assumptions, not "
         "source error bars; overlapping four-week averages are correlated."))


def _rsi_horizon_metr():
    """METR's 50% horizons for OpenAI's models on its pooled suite, since the
    month OpenAI's own series starts."""
    start = load_rsi_horizon()[0]['start']
    return [m for m in datasets.metr_all() if m['name'].lower().startswith('gpt')
            and m['suite'] == 'combined' and m['date'] >= start]


def _rsi_horizon_vs_metr(rows, metr):
    """METR's first model and its longest-horizon one within OpenAI's months, with
    OpenAI's own rows for the months those two came out."""
    month = {(r['start'].year, r['start'].month): r for r in rows}
    metr = [m for m in metr if (m['date'].year, m['date'].month) in month]
    ends = metr[0], max(metr, key=lambda m: m['p50_min'])
    return ends + tuple(month[m['date'].year, m['date'].month] for m in ends)


def _rsi_horizon_gap_caveat(m0, m1, o0, o1):
    """How far METR's 95% range on its longest horizon could close the gap to
    OpenAI's own growth."""
    low, own = m1['p50_lo'] / m0['p50_min'], o1['h50_min'] / o0['h50_min']
    return (f"METR's 95% range for {pretty(m1['name'])} runs from {m1['p50_lo'] / 60:,.0f} to "
            f"{m1['p50_hi'] / 60:,.0f} hours. At the low end, growth on METR's tests is "
            f"{low:.1f}×, "
            + (f"below the {own:.1f}× on OpenAI's own work, so the gap may not be real."
               if low < own else f"against {own:.1f}× on OpenAI's own work."))


def _render_rsi_horizon(end_year):
    _fn_line(
        "The human task length at which OpenAI's coding agents finish half their "
        f"internal sessions with no intervention. Threshold: {_RSI_HORIZON_TARGET_HRS:g}h.",
        ("half their internal sessions",
         "Each month's 50% horizon is fitted here, not published: a logistic fit "
         "of the post's success rate on log duration across its seven duration "
         "bins, at each bin's geometric midpoint. Uncertain outcomes count as "
         "half a success, the post's own midpoint."),
        ("no intervention",
         "50% is a share of tasks, not the odds on each one. Some kinds of work "
         "succeed most of the time (monitoring training runs, 79%) and others "
         "mostly fail (writing code for inference and serving, 25%). The post does not "
         "publish repeat attempts, so how many tasks are always, sometimes or "
         "never solved is unknown."))
    rows = load_rsi_horizon()
    base, icpt, slope = _rsi_horizon_fit(rows)
    recent = _rsi_horizon_recent(rows)
    metr = _rsi_horizon_metr()
    cur = rows[-1]['date']
    end = max(datetime(min(end_year, _RSI_MAX_END_YEAR), 12, 31), cur)
    def _build():
        fig = go.Figure()
        draws = _rsi_horizon_draws(rows)
        y_top = _RSI_HORIZON_TARGET_HRS * 2
        if draws is not None:
            starts, slopes = draws
            days = _fan_days((end - cur).days)
            dates = [cur + timedelta(days=float(d)) for d in days]
            pct = {k: v / 60 for k, v in _fan_pctiles(
                starts, slopes, days, (5, 10, 25, 50, 75, 90, 95)).items()}
            for lo, hi, alpha in [(5, 95, 0.10), (10, 90, 0.18), (25, 75, 0.28)]:
                fig.add_trace(go.Scatter(
                    x=dates + dates[::-1], y=list(pct[hi]) + list(pct[lo][::-1]),
                    fill='toself', fillcolor=f'rgba(52,152,219,{alpha})',
                    line=dict(width=0), name=f'{hi - lo}% CI', hoverinfo='skip'))
            fig.add_trace(go.Scatter(
                x=dates, y=pct[50], mode='lines', name='Median projection',
                line=dict(color='#2c3e50', dash='dash'),
                hovertemplate='%{x|%b %d, %Y}<br>Median: %{y:.1f}h<extra></extra>'))
            fit_dates = [r['date'] for r in rows]
            fig.add_trace(go.Scatter(
                x=fit_dates,
                y=np.exp(icpt + slope * np.array([(d - base).days for d in fit_dates])) / 60,
                mode='lines',
                name=f'Fitted trend (2×: {np.log(2) / slope / 30.44:.1f} mo)',
                line=dict(color='#2c3e50'), hoverinfo='skip'))
        if recent is not None:
            r_base, r_icpt, r_slope = recent
            r_dates = [r_base, end]
            fig.add_trace(go.Scatter(
                x=r_dates, mode='lines',
                y=np.exp(r_icpt + r_slope * np.array(
                    [(d - r_base).days for d in r_dates])) / 60,
                name=(f"Trend since {_RSI_HORIZON_RECENT_FROM:%B} "
                      f"(2×: {np.log(2) / r_slope / 30.44:.0f} mo)"),
                line=dict(color='#8e44ad', dash='dot', width=2), hoverinfo='skip'))
        fig.add_trace(go.Scatter(
            x=[m['date'] for m in metr], y=[m['p50_min'] / 60 for m in metr],
            mode='markers', name="METR's tests, OpenAI's models",
            marker=dict(color='#7f8c8d', size=9, symbol='diamond-open'),
            customdata=[[pretty(m['name'])] for m in metr],
            hovertemplate="%{customdata[0]}, METR's tests<br>50% horizon: %{y:.1f}h"
                          '<extra></extra>'))
        h = np.array([r['h50_min'] for r in rows]) / 60
        fig.add_trace(go.Scatter(
            x=[r['date'] for r in rows], y=h, mode='markers',
            name='50% horizon, fitted per month',
            marker=dict(color='#4F8DFD', size=8),
            error_y=dict(type='data', symmetric=False,
                         array=np.array([r['hi_min'] for r in rows]) / 60 - h,
                         arrayminus=h - np.array([r['lo_min'] for r in rows]) / 60,
                         color='rgba(79,141,253,0.5)'),
            customdata=[[f"{r['start']:%b %-d}–{r['end']:%b %-d}"] for r in rows],
            hovertemplate='%{customdata[0]}<br>50% horizon: %{y:.1f}h<extra></extra>'))
        h80 = np.array([r['h80_min'] for r in rows]) / 60
        d80 = [(r['date'] - base).days for r in rows]
        i80, s80 = fit_line(np.array(d80, dtype=float), np.log(h80))
        fig.add_trace(go.Scatter(
            x=[r['date'] for r in rows], y=h80, mode='markers+lines',
            name=(f'80% horizon, est. (2×: {np.log(2) / s80 / 30.44:.1f} mo)' if s80 > 0
                  else '80% horizon, est.'),
            line=dict(color='#e67e22', width=1, dash='dot'),
            marker=dict(color='white', size=8, line=dict(color='#e67e22', width=2)),
            hovertemplate='%{x|%b %Y}<br>80% horizon: %{y:.2f}h<extra></extra>'))
        fig.add_hline(y=_RSI_HORIZON_TARGET_HRS, line=dict(color='#e74c3c', dash='dash'))
        fig.add_annotation(xref='x domain', x=0.99, y=np.log10(_RSI_HORIZON_TARGET_HRS),
                           text=f'{_RSI_HORIZON_TARGET_HRS:g}h, one work-week',
                           showarrow=False, xanchor='right', yanchor='bottom',
                           font=dict(color='#e74c3c'))
        _add_today_diamond(fig, 'Median projection', lambda v: f"{v:.1f}h",
                           label="trend", log=True)
        _add_today_vline(fig)
        fig.update_layout(
            height=500, margin=dict(l=60, r=30, t=70, b=40),
            xaxis=dict(title='Month', range=[base - timedelta(days=20), end],
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            yaxis=dict(title='Task horizon (human work time)', type='log',
                       range=[np.log10(4 / 60), np.log10(y_top)],
                       tickvals=_RSI_HORIZON_TICKS,
                       ticktext=[f'{v * 60:g}m' if v < 1 else f'{v:g}h'
                                 for v in _RSI_HORIZON_TICKS],
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            hovermode='closest', plot_bgcolor='white', paper_bgcolor='white',
            font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, xanchor='left', y=1.02, yanchor='bottom',
                        font=dict(color='#1a1a2e', size=11)),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e',
                            bordercolor='#5c6370'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)
    first, last = rows[0], rows[-1]
    m0, m1, o0, o1 = _rsi_horizon_vs_metr(rows, metr)
    slower = recent is not None and recent[2] < slope
    gap = (f"From {m0['date']:%B} to {m1['date']:%B %Y}, the horizon grew "
           f"{m1['p50_min'] / m0['p50_min']:.1f}× on METR's tests and "
           f"{o1['h50_min'] / o0['h50_min']:.1f}× on OpenAI's own work.")
    if slower:
        gap = f"The trend since {_RSI_HORIZON_RECENT_FROM:%B} is slower. " + gap
    _fn_caption(
        f"Source: [OpenAI, *Research acceleration*]({_RSI_EXPERIMENT_SOURCE_URL}), "
        "‘Zero-intervention success by estimated human task duration’ (updated Dec 2026), "
        f"{first['start']:%B}–{last['end']:%B %-d, %Y}, from the chart's data. "
        f"{gap} The 80% horizon is extrapolated. Projection bands are illustrative.",
        *([(f"The trend since {_RSI_HORIZON_RECENT_FROM:%B} is slower",
            "Five noisy months, with the start picked after seeing the data, so this is "
            "suggestive. OpenAI says it is deliberate about deploying its newest models, "
            "and that the tasks people delegate may have changed. Drawn for comparison: "
            "the fan and the forecast use every month.")] if slower else []),
        ("The 80% horizon is extrapolated",
         "The same per-month fit read at 80% success. It falls under 15 minutes, inside "
         "the post's shortest bin (<15m, already 76–85% success, its midpoint taken as "
         "7.5 minutes), so it leans on that assumption. No fan: the 40h bar is far off "
         "on its trend."),
        ("on METR's tests",
         f"METR's 50% horizon for {pretty(m0['name'])} and {pretty(m1['name'])}, beside OpenAI's own sessions "
         f"in the months they came out ({o0['h50_min']:.0f} and {o1['h50_min']:.0f} minutes). "
         "Internal sessions are real research work, judged on whether it needed a human at "
         "all, and staff may have used other models. " + _rsi_horizon_gap_caveat(m0, m1, o0, o1)),
        ("Projection bands are illustrative",
         f"OLS on log(horizon) over the {len(rows)} months; 80% doubling-time range "
         "half to twice the fit. The error bars refit each month with every bin at "
         "its sampling-envelope bound at once, wider than a per-month interval. "
         "The mix of tasks people delegate is lengthening, which this does not "
         "control for."))


def _render_rsi_completion():
    """Anthropic's autonomous completion by unit length, a line per month, with
    OpenAI's first and latest months dashed. Display only."""
    ours, theirs = load_rsi_completion(), load_rsi_task_success()
    months = list(dict.fromkeys(r['month'] for r in ours))
    ends = [theirs[0]['month'], theirs[-1]['month']]

    def at(rows, month, name='2-4h'):
        return next(r['success'] for r in rows if r['month'] == month and r['bin'] == name)
    _fn_line(
        "The share of real research work agents finish with no human help, by how long it "
        f"would take a person. At 2\u20134 hours, Anthropic went from {at(ours, months[0]):.0f}% "
        f"({months[0]:%b}) to {at(ours, months[-1]):.0f}% ({months[-1]:%b}) and OpenAI from "
        f"{at(theirs, ends[0]):.0f}% ({ends[0]:%b}) to {at(theirs, ends[1]):.0f}% ({ends[1]:%b}).",
        ("with no human help",
         "The labs count this differently. Anthropic traces whole units of work and counts one "
         "as assisted if a person supplied access or context; OpenAI rates tasks within coding "
         "sessions. Each also has its own model estimate how long a person would take. Compare "
         "the slopes, not the levels."))

    def _build():
        fig = go.Figure()
        for month, color in zip(months, ('#f0b89f', '#e08a63', '#b8593a', '#5a2a1c')):
            rows = [r for r in ours if r['month'] == month]
            y = np.array([r['success'] for r in rows])
            fig.add_trace(go.Scatter(
                x=[r['mid_h'] for r in rows], y=y, mode='lines+markers',
                name=f'Anthropic, {month:%b %Y}', line=dict(color=color, width=2),
                error_y=dict(type='data', symmetric=False, thickness=1, color=color,
                             array=np.array([r['hi90'] for r in rows]) - y,
                             arrayminus=y - np.array([r['lo90'] for r in rows])),
                customdata=[[r['bin'], r['lo90'], r['hi90']] for r in rows],
                hovertemplate='%{customdata[0]}: %{y:.0f}% (90% interval '
                              '%{customdata[1]:.0f}\u2013%{customdata[2]:.0f}%)'
                              f'<extra>Anthropic, {month:%b %Y}</extra>'))
        for month, color in zip(ends, ('#9cc3e6', '#1f618d')):
            rows = [r for r in theirs if r['month'] == month]
            fig.add_trace(go.Scatter(
                x=[r['mid_h'] for r in rows], y=[r['success'] for r in rows],
                mode='lines+markers', name=f'OpenAI, {month:%b %Y}',
                line=dict(color=color, width=2, dash='dash'), marker=dict(symbol='square'),
                customdata=[[r['bin']] for r in rows],
                hovertemplate='%{customdata[0]}: %{y:.0f}%'
                              f'<extra>OpenAI, {month:%b %Y}</extra>'))
        ticks = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32]
        fig.update_layout(
            height=460, margin=dict(l=50, r=30, t=70, b=40),
            xaxis=dict(title='Time the work would take a person (log scale)', type='log',
                       tickvals=ticks, ticktext=[f'{v * 60:g}m' if v < 1 else f'{v:g}h'
                                                 for v in ticks], **_RSI_AXIS),
            yaxis=dict(title='Finished with no human help', range=[0, 100], ticksuffix='%',
                       **_RSI_AXIS),
            hovermode='closest', plot_bgcolor='white', paper_bgcolor='white',
            font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, xanchor='left', y=1.02, yanchor='bottom',
                        font=dict(color='#1a1a2e', size=11)),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e', bordercolor='#5c6370'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)
    _fn_caption(
        f"Sources: [Anthropic, *How AI is changing AI research*]({_RSI_AUTO_SOURCE_URL}), Figure "
        f"A1 (Dec 2026), read off the chart; [OpenAI, *Research acceleration*]"
        f"({_RSI_EXPERIMENT_SOURCE_URL}) (updated Dec 2026). Drawn at each bin's midpoint. "
        "Not a forecast input.",
        ("Drawn at each bin's midpoint",
         "The geometric midpoint; the open-ended bins at each end are placed by assumption "
         "(half the first edge, 1.4 times the last)."),
        ("Not a forecast input",
         "OpenAI's months already feed the automated-coder blend through the task horizon "
         "above. Anthropic warns the mix of work changes month to month and that its labels "
         "are not validated against human raters."))


def _loss_point_labels(fig, rows, value, sides, log=False):
    """Name the models in `sides` ({model: 'left', 'right', 'above' or 'below'}) beside
    their points, a fixed pixel gap clear of the marker."""
    for r in rows:
        side = sides.get(r['model'])
        if side:
            y = float(np.log10(r[value])) if log else r[value]
            xanchor, dx, dy = {'left': ('right', -9, 0), 'right': ('left', 9, 0),
                               'above': ('center', 0, 13), 'below': ('center', 0, -13)}[side]
            fig.add_annotation(x=r['date'], y=y, text=r['model'].removeprefix('Claude '),
                               showarrow=False,
                               xanchor=xanchor, yanchor='middle', xshift=dx, yshift=dy,
                               font=dict(color='#1a1a2e', size=10))


def _loss_fit_line(fig, fit, color):
    """`_loss_piecewise`'s segments, first released model to last."""
    fig.add_trace(go.Scatter(
        x=[d for d, _ in fit['knots']], y=[v for _, v in fit['knots']], mode='lines',
        name='Piecewise linear fit', line=dict(color=color, width=2), hoverinfo='skip'))


def _loss_today_vline(fig):
    """The Today divider, its label left of the line rather than across it."""
    _add_today_vline(fig)
    fig.layout.annotations[-1].update(xanchor='right', xshift=-4)


def _render_rsi_perplexity(end_year):
    """OpenAI's base-model log-perplexity by model, a piecewise fit,
    and the post's next window with the fit's last segment run into it.
    Display only: nothing here feeds the takeoff model."""
    rows = load_openai_perplexity()
    fit, when, rate = _loss_piecewise(rows, 'ppl'), _ppl_window_dates(rows), _ppl_eci_rate(rows)
    _fn_line(
        "How well each lab's base models predict held-out text (lower is better), the "
        "measure OpenAI's chief scientist proposes labs share and set common limits on. "
        "Each lab scores its own codebase in its own units: compare the timing and shape "
        "of the two charts, not their heights.",
        ("held-out text",
         "Log-perplexity (cross-entropy loss) on a fixed snapshot of the lab's internal "
         "codebase. It measures pretraining alone: chain-of-thought and other "
         "post-training gains do not lower it."))
    _fn_line("**OpenAI** base models, on OpenAI's codebase",
             ("OpenAI's codebase", "The dataset OpenAI has tracked since GPT-3.5."))
    # The chart stops just past the window: nothing is projected beyond it.
    end = (when['public'][-1] + timedelta(days=100) if when
           else datetime(min(end_year, _RSI_MAX_END_YEAR), 12, 31))

    def _build():
        fig = go.Figure()
        lo, hi = _PPL_WINDOW
        fig.add_hrect(y0=lo, y1=hi, fillcolor='rgba(142,68,173,0.15)', line_width=0)
        fig.add_annotation(xref='x domain', x=0.01, y=(lo + hi) / 2, showarrow=False,
                           xanchor='left', text="OpenAI's next window (0.68–0.70)",
                           font=dict(color='#8e44ad', size=11))
        if fit:
            _loss_fit_line(fig, fit, '#4F8DFD')
        if when:
            # Each run ends where it leaves the window, dated under the band.
            runs = [(fit['knots'][-1], when['public'], 'Fit run on to the window',
                     '#4F8DFD', 'dash', 'left', -8)]
            if when['internal']:
                r = max((r for r in rows if r['kind'] == 'internal'), key=lambda r: r['date'])
                runs.append(((r['date'], r['ppl']), when['internal'],
                             'Same slope from the internal model', '#4F8DFD', 'dot', 'right', 8))
            for (d, v), reach, name, color, dash, anchor, shift in runs:
                fig.add_trace(go.Scatter(x=[d, reach[-1]], y=[v, lo], mode='lines', name=name,
                                         line=dict(color=color, dash=dash), hoverinfo='skip'))
                fig.add_annotation(x=reach[-1], y=lo, text=f'{reach[-1]:%b %Y}', showarrow=False,
                                   xanchor=anchor, xshift=shift, yanchor='top',
                                   font=dict(color='#1a1a2e', size=10))
        for kind, name, marker in (
                ('public', 'Released models', dict(color='#4F8DFD', size=9)),
                ('internal', 'Internal model (unreleased)',
                 dict(color='white', size=11, symbol='diamond',
                      line=dict(color='#4F8DFD', width=2)))):
            pts = [r for r in rows if r['kind'] == kind]
            fig.add_trace(go.Scatter(
                x=[r['date'] for r in pts], y=[r['ppl'] for r in pts], mode='markers', name=name,
                marker=marker, customdata=[[r['model']] for r in pts],
                hovertemplate='%{customdata[0]}<br>%{x|%b %Y}<br>'
                              'Log-perplexity: %{y:.3f}<extra></extra>'))
        # Above or below on the flat stretch, right of the points on the steep one.
        _loss_point_labels(fig, rows, 'ppl', {
            r['model']: ('left' if r['kind'] == 'internal' else
                         'right' if r['date'] >= datetime(2026, 1, 1) or r['date'] < datetime(2023, 1, 1)
                         else 'below' if r['model'] in ('GPT-4o / o1', 'GPT-4.5', 'GPT-5 / 5.1') else 'above')
            for r in rows})
        _loss_today_vline(fig)
        fig.update_layout(
            height=430, margin=dict(l=60, r=30, t=40, b=30),
            xaxis=dict(range=[datetime(2022, 1, 1), end], tickfont=dict(color='#1a1a2e'),
                       dtick='M12', tickformat='%Y', ticks='outside',
                       showgrid=False, zeroline=False),
            yaxis=dict(title='Log-perplexity (lower is better)', range=[0.655, 1.01],
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            hovermode='closest', plot_bgcolor='white', paper_bgcolor='white',
            font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, xanchor='left', y=1.02, yanchor='bottom',
                        font=dict(color='#1a1a2e', size=11)),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e',
                            bordercolor='#5c6370'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)
    text = (f"Source: [Pachocki, *Perplexity and Intelligence*]({_PPL_SOURCE_URL}) "
            "(OpenAI, Nov 22 2026), with values from Anthropic's redraw.")
    notes = [("Anthropic's redraw",
              "Kaplan's [Figure 1](" + _ANTH_LOSS_SOURCE_URL + ") embeds OpenAI's chart as "
              "data (`openai_perplexity.csv`). Pachocki's text gives GPT-3.5 ~0.99, GPT-4 "
              "~0.91 and the Millennium Prize model ~0.76; the internal model is otherwise "
              "undescribed.")]
    if when:
        pub, internal = when['public'], when['internal']
        brk = [d for d, _ in fit['knots'][1:-1]]
        text += (f" The piecewise fit's last segment falls {-fit['slopes'][-1]:.2f} a year; on it "
                 f"the public models reach 0.70 in {pub[0]:%b %Y} and 0.68 in {pub[1]:%b %Y}")
        text += (f"; the internal model, already ahead, in {internal[0]:%b %Y} and "
                 f"{internal[1]:%b %Y}." if internal else ".")
        notes.append(("piecewise fit",
                      "Least squares over all of OpenAI's released models, the number of segments "
                      "by BIC (up to three)"
                      + (f": breaks at {' and '.join(f'{d:%b %Y}' for d in brk)}" if brk else "")
                      + f"; slopes {', '.join(f'{x:+.3f}' for x in fit['slopes'])} a year. "
                      "In 2023-25 gains came mostly from "
                      "reasoning, which perplexity does not see. The post expects progress "
                      "to look slower near the data's unknown entropy floor, so a straight "
                      "line may run early."))
    if rate:
        per, (p0, e0) = rate
        lo_e, hi_e = (e0 + (p0 - v) * per for v in sorted(_PPL_WINDOW, reverse=True))
        text += f" At 2026's exchange rate the window is about ECI {lo_e:.0f}–{hi_e:.0f}."
        notes.append(("2026's exchange rate",
                      f"OLS of Epoch's ECI on log-perplexity over the 2026 models Epoch "
                      f"scores: {per / 100:.1f} ECI points per 0.01 drop. It does not hold "
                      "across eras: from GPT-4 to GPT-5.2 ECI rose 33 points while "
                      "log-perplexity fell 0.025."))
    _fn_caption(text, *notes)
    _render_anthropic_loss()


def _render_anthropic_loss():
    """Anthropic's base-model loss by model, released and internal, and
    what 2026's ECI-per-loss rate makes of its newest internal model, beside
    OpenAI's. Display only: nothing here feeds the takeoff model."""
    rows = load_anthropic_loss()
    fit = _loss_piecewise(rows, 'loss', log=True)
    _fn_line("**Anthropic** base models, on Anthropic's codebase",
             ("Anthropic's codebase",
              "Loss on a held-out snapshot of it, in Anthropic's units: the heights do not "
              "compare with OpenAI's chart above."))

    def _build():
        fig = go.Figure()
        if fit:
            _loss_fit_line(fig, fit, '#D97757')
        for kind, name, marker in (
                ('frontier', 'Released, lowest loss so far',
                 dict(color='#D97757', size=9)),
                ('other', 'Other released models',
                 dict(color='white', size=9, line=dict(color='#D97757', width=2))),
                ('internal', 'Internal models',
                 dict(color='white', size=11, symbol='diamond',
                      line=dict(color='#D97757', width=2)))):
            pts = [r for r in rows if r['kind'] == kind]
            fig.add_trace(go.Scatter(
                x=[r['date'] for r in pts], y=[r['loss'] for r in pts], mode='markers',
                name=name, marker=marker,
                customdata=[[r['model']] for r in pts],
                hovertemplate='%{customdata[0]}<br>%{x|%b %Y}<br>'
                              'Loss: %{y:.4f}<extra></extra>'))
        _loss_point_labels(fig, rows, 'loss', {
            'Claude 3.5 Sonnet': 'left', 'Claude Opus 4': 'left',
            'Claude Mythos Preview': 'left', 'Claude Fable 5.2': 'right',
            'Model 7': 'left'}, log=True)
        _loss_today_vline(fig)
        fig.update_layout(
            height=400, margin=dict(l=60, r=30, t=40, b=30),
            xaxis=dict(range=[datetime(2023, 1, 1), datetime(2027, 3, 1)],
                       tickfont=dict(color='#1a1a2e'),
                       dtick='M12', tickformat='%Y', ticks='outside',
                       showgrid=False, zeroline=False),
            yaxis=dict(title='Loss on Anthropic\'s codebase (log)', type='log',
                       range=[np.log10(0.215), np.log10(0.325)],
                       tickvals=[0.22, 0.24, 0.26, 0.28, 0.30, 0.32],
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            hovermode='closest', plot_bgcolor='white', paper_bgcolor='white',
            font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, xanchor='left', y=1.02, yanchor='bottom',
                        font=dict(color='#1a1a2e', size=11)),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e',
                            bordercolor='#5c6370'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)

    eci = {m['version']: m['eci'] for m in _eci_rows_by_version()}
    by = {r['model']: r for r in rows}
    flat = eci[by['Claude 3.7 Sonnet']['epoch_model']] - eci[by['Claude 3.5 Sonnet']['epoch_model']]
    a26, a_old = _loss_eci_fit(rows, 'loss', _PPL_TREND_FROM), _loss_eci_fit(rows, 'loss', until=_PPL_TREND_FROM)
    opn = load_openai_perplexity()
    o26, o_old = _loss_eci_fit(opn, 'ppl', _PPL_TREND_FROM), _loss_eci_fit(opn, 'ppl', until=_PPL_TREND_FROM)
    newest = max((r for r in rows if r['kind'] == 'internal'), key=lambda r: r['date'])
    est = _loss_eci_at(a26, newest['loss'])
    o_int = max((r for r in opn if r['kind'] == 'internal'), key=lambda r: r['date'])
    tk_now = _tk_trained_now(float(st.session_state.get("tk_eci_today", _TK_ECI_TODAY)),
                             _today())
    p0, e0 = a26['anchor']
    text = (f"Source: [Kaplan, *Measuring model capabilities for pacing the frontier*]"
            f"({_ANTH_LOSS_SOURCE_URL}) (Anthropic, Dec 4 2026), Figure 1. "
            f"Four times loss holds flat across releases while ECI rises (3.5 to 3.7 "
            f"Sonnet: +{flat:.0f} points), the RL gain loss does not see. Since "
            f"Dec 2025 each 1% drop in loss has come with {a26['per_pct']:.1f} ECI points "
            f"(OpenAI: {o26['per_pct']:.1f}); at that rate the newest internal model, "
            f"{newest['loss']:.3f} in {newest['date']:%b %Y}, is about ECI {est:.0f}.")
    notes = []
    if fit and len(fit['slopes']) > 1:
        pct = [100 * (1 - np.exp(x)) for x in fit['slopes']]
        text += (f" The piecewise fit falls {pct[-2]:.0f}% a year until "
                 f"{fit['knots'][-2][0]:%b %Y}, then at a rate of {pct[-1]:.0f}% a year.")
        last = sum(r['date'] >= fit['knots'][-2][0] for r in rows if r['kind'] != 'internal')
        notes.append(("piecewise fit",
                      "Least squares on log loss over all released models, the number of segments by "
                      f"BIC (up to three). The last segment rests on {last} models."))
    notes += [
        ("Figure 1",
         "The values the page embeds with the chart (`anthropic_pretraining_loss.csv`). "
         "Dates are internal release, so most sit a week or more before Epoch's public dates."),
        (f"{a26['per_pct']:.1f} ECI points",
         f"OLS of Epoch's ECI on log loss over Anthropic's released models since Dec 2025 "
         f"(n={a26['n']}, r={a26['r']:.2f}); before then {a_old['per_pct']:.1f} "
         f"(r={a_old['r']:.2f}). OpenAI's: {o26['per_pct']:.1f} (r={o26['r']:.2f}) and "
         f"{o_old['per_pct']:.1f} (r={o_old['r']:.2f}), its 2024-25 loss barely moving while "
         "reasoning raised ECI. A percent of each lab's loss is the nearest the two "
         "datasets come to one unit; each has its own entropy floor."),
        (f"about ECI {est:.0f}",
         f"Run from Fable 5.2 ({p0:.3f}, ECI {e0:.0f}). The post calls this model Anthropic's "
         "most capable internally deployed one, and loss a lower bound on capability, "
         "not an upper one. OpenAI's internal model on its own "
         f"2026 rate: about ECI {_loss_eci_at(o26, o_int['ppl']):.0f}. The takeoff model "
         f"puts today's internal frontier at ECI {tk_now:.0f}.")]
    _fn_caption(text, *notes)


_RACE_COLORS = {'anthropic': '#D97757', 'openai': '#10a37f'}


def _race_lead_since(lead, other):
    """When `lead`'s current spell ahead began: the day `other`'s last lead
    was matched, or `_RACE_FROM`."""
    prior = [r for r in _race_leads(other, lead, _RACE_FROM) if not r[4]]
    return prior[-1][0] + timedelta(days=30.44 * prior[-1][3]) if prior else _RACE_FROM


def _render_lab_race():
    """Anthropic and OpenAI on Epoch's ECI: each lab's released record-setters,
    each lab's internal models from its own index, and each lead as the months the other lab took to match it.
    Display only: nothing here feeds the takeoff model."""
    f = _race_frontiers()
    ld, le, lh = f['openai_loss']
    _fn_line("Each lab's best released model on Epoch's ECI, OpenAI's Pro variants apart, "
             "with the internal models each has shown. Each lab against its own trend: the "
             "[Lab Acceleration tab](?tab=labs).",
             ("internal models",
              "Anthropic's from METR's and Kaplan's AECI points put on Epoch's scale "
              "(`_metr_on_eci`). Each bar spans the estimate under every AECI-to-Epoch gap of "
              "the models both score in the four months before it, and at least 80% of the "
              "mapping's residual sd. OpenAI's come from its own index, OECI, the same way "
              "(`_oeci_internal_on_eci`). Pro variants "
              "are a separate higher-inference product with no Anthropic equivalent, and Epoch "
              "scores none after GPT-5.5, so they sit off the line."))

    def _build():
        fig = go.Figure()
        for key, lab in (('anthropic', 'Anthropic'), ('openai', 'OpenAI')):
            pts = f[key]
            fig.add_trace(go.Scatter(
                x=[d for d, _, _ in pts] + [datetime.combine(_today(), datetime.min.time())],
                y=[e for _, e, _ in pts] + [pts[-1][1]], mode='lines+markers',
                line=dict(color=_RACE_COLORS[key], width=2, shape='hv'),
                marker=dict(color=_RACE_COLORS[key], size=[7] * len(pts) + [0]),
                name=f'{lab}, released', customdata=[[n] for _, _, n in pts] + [['today']],
                hovertemplate='%{customdata[0]}<br>%{x|%b %d %Y}<br>ECI %{y:.1f}<extra></extra>'))
        pro = f['openai_pro']
        fig.add_trace(go.Scatter(
            x=[d for d, _, _ in pro], y=[e for _, e, _ in pro], mode='markers',
            marker=dict(color='white', size=8, line=dict(color=_RACE_COLORS['openai'], width=1.5)),
            name='OpenAI Pro (off the line)', customdata=[[n] for _, _, n in pro],
            hovertemplate='%{customdata[0]}<br>%{x|%b %d %Y}<br>ECI %{y:.1f}<extra></extra>'))
        for key, lab, symbol in (('anthropic', 'Anthropic', 'circle-dot'),
                                 ('openai', 'OpenAI', 'diamond')):
            pts = f[key + '_internal']
            fig.add_trace(go.Scatter(
                x=[p[0] for p in pts], y=[p[1] for p in pts], mode='markers', opacity=0.8,
                error_y=dict(type='data', symmetric=False, array=[p[4] - p[1] for p in pts],
                             arrayminus=[p[1] - p[3] for p in pts],
                             color=_RACE_COLORS[key], thickness=1, width=4),
                marker=dict(color='white', size=9, symbol=symbol,
                            line=dict(color=_RACE_COLORS[key], width=2)),
                name=f'{lab}, internal', customdata=[[p[2], p[3], p[4]] for p in pts],
                hovertemplate='%{customdata[0]} (internal)<br>%{x|%b %d %Y}<br>'
                              'ECI %{y:.1f} (%{customdata[1]:.1f}–%{customdata[2]:.1f})<extra></extra>'))
        _add_today_vline(fig)
        fig.update_layout(
            height=480, margin=dict(l=60, r=30, t=60, b=40),
            xaxis=dict(title='Release date (internal models: first internal use)',
                       range=[_RACE_FROM, datetime(2027, 1, 31)],
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            yaxis=dict(title="Epoch's ECI", tickfont=dict(color='#1a1a2e'),
                       title_font=dict(color='#1a1a2e'), gridcolor='rgba(0,0,0,0.12)',
                       zeroline=False),
            hovermode='closest', plot_bgcolor='white', paper_bgcolor='white',
            font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, xanchor='left', y=1.02, yanchor='bottom',
                        font=dict(color='#1a1a2e', size=11)),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e', bordercolor='#5c6370'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)

    a, o = f['anthropic'], f['openai']
    since = datetime(2025, 1, 1)
    la, lo = _race_leads(a, o, since), _race_leads(o, a, since)
    rows = sorted([("Anthropic", *r) for r in la] + [("OpenAI", *r) for r in lo],
                  key=lambda r: r[1])
    st.dataframe(pandas.DataFrame({
        "Lab": [r[0] for r in rows], "Record": [r[3] for r in rows],
        "Released": [f"{r[1]:%b %d %Y}" for r in rows], "ECI": [round(r[2], 1) for r in rows],
        "Months until the other lab matched": [
            f"{r[4]:.1f}" + (" so far" if r[5] else "") for r in rows]}),
        hide_index=True, width='stretch')

    def spells(leads):
        return [r[3] for r in leads if not r[4]]
    med_a, med_o = np.median(spells(la)), np.median(spells(lo))
    a_int, o_int = (max(f[k + '_internal'], key=lambda p: p[1]) for k in ('anthropic', 'openai'))
    top_a = a[-1][1] >= o[-1][1]
    ahead = "Anthropic" if top_a else "OpenAI"
    since_pub = _race_lead_since(a, o) if top_a else _race_lead_since(o, a)
    text = (f"Measured on released models since 2025, Pro apart: each Anthropic lead lasted a median "
            f"{med_a:.1f} months before OpenAI matched it, each OpenAI lead {med_o:.1f}. "
            f"{ahead} has been ahead since {since_pub:%b} {since_pub.day}, by "
            f"{abs(a[-1][1] - o[-1][1]):.1f} points. Counting internal models, all "
            f"estimated, Anthropic's best is about {a_int[1]:.1f} and OpenAI's "
            f"about {o_int[1]:.1f}.")
    a_loss = min(load_anthropic_loss(), key=lambda r: r['loss'])
    a_by_loss, _ = _loss_eci_predict(_loss_eci_fit(load_anthropic_loss(), 'loss', _PPL_TREND_FROM),
                                     a_loss['loss'])
    notes = [("Counting internal models",
              "Every internal point is an estimate: Epoch scores no unreleased model. Each is "
              "its lab's own index (Anthropic's AECI, OpenAI's OECI) less that index's gap to "
              "Epoch's. The released lead above is the measured one. As a cross-check, mapped "
              f"from base-model loss instead, Anthropic's newest is {a_by_loss:.1f} and OpenAI's "
              f"{ld:%b %Y} model {le:.1f} ± {lh:.1f} (80%). Either lab may have internal "
              "models it has not shown.")]
    _fn_caption(text, *notes)
    _render_index_map()


_IDX_LAB_COLORS = {'Anthropic': _RACE_COLORS['anthropic'], 'OpenAI': _RACE_COLORS['openai'],
                   'Google': '#4285F4'}


def _render_index_map():
    """Epoch's ECI, OpenAI's OECI and Anthropic's AECI against each other on
    the models each pair shares, and each lab's best model on all three.
    Display only: nothing here feeds the takeoff model."""
    models = _idx_models()
    fits = {p: _idx_fit(models, *p) for p in _IDX_PAIRS}
    st.markdown("##### How the three indexes map to each other")
    ao, ae, oe = (fits[p] for p in _IDX_PAIRS)
    _fn_line(
        f"Each lab's index favors its own models. At the same AECI, an OpenAI model scores "
        f"{ao['offset']:.1f} points higher than a Claude model on OECI.",
        ("favors its own models",
         f"Against Epoch's ECI, OECI and AECI each lean toward the lab that built them: at the "
         f"same OECI, Epoch puts OpenAI's models {-oe['offset']:.1f} ± {oe['offset_half']:.1f} "
         f"points below Claude models; at the same AECI, {ae['offset']:.1f} ± "
         f"{ae['offset_half']:.1f} above (80%). OpenAI says its models score higher against "
         "competitors on OECI, likely from the benchmark mix. AECI tests Claude at its best "
         "internal settings and OpenAI's models at public ones."))

    def _build():
        from plotly.subplots import make_subplots
        fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08, subplot_titles=[
            f"{_IDX_NAMES[y].split()[-1]} by {_IDX_NAMES[x].split()[-1]}" for x, y in _IDX_PAIRS])
        for col, (x, y) in enumerate(_IDX_PAIRS, 1):
            fit = fits[x, y]
            for lab in fit['n']:
                pts = [m for m in models if m['lab'] == lab and None not in (m[x], m[y])]
                xs = [m[x] for m in pts]
                ends = [min(xs), max(xs)]
                fig.add_trace(go.Scatter(
                    x=ends, y=[_idx_predict(fit, lab, v)[0] for v in ends], mode='lines',
                    line=dict(color=_IDX_LAB_COLORS[lab], width=1.5), opacity=0.6,
                    legendgroup=lab, showlegend=False, hoverinfo='skip'), row=1, col=col)
                fig.add_trace(go.Scatter(
                    x=xs, y=[m[y] for m in pts], mode='markers', name=lab, legendgroup=lab,
                    showlegend=(x, y) == ('oeci', 'eci'),
                    marker=dict(color=_IDX_LAB_COLORS[lab], size=8),
                    customdata=[[m['model']] for m in pts],
                    hovertemplate='%{customdata[0]}<br>' + _IDX_NAMES[x] + ' %{x:.1f}<br>'
                                  + _IDX_NAMES[y] + ' %{y:.1f}<extra></extra>'), row=1, col=col)
            fig.update_xaxes(title=_IDX_NAMES[x], row=1, col=col, **_RSI_AXIS)
            fig.update_yaxes(title=_IDX_NAMES[y], row=1, col=col, **_RSI_AXIS)
        fig.update_layout(
            height=400, margin=dict(l=50, r=20, t=80, b=50), hovermode='closest',
            plot_bgcolor='white', paper_bgcolor='white', font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, xanchor='left', y=1.12, yanchor='bottom',
                        font=dict(color='#1a1a2e')),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e', bordercolor='#5c6370'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)

    st.dataframe(pandas.DataFrame([{
        "From": _IDX_NAMES[x], "To": _IDX_NAMES[y],
        "Models in both": f"{sum(f['n'].values())} (" + ", ".join(
            f"{n} {lab}" for lab, n in f['n'].items()) + ")",
        "Slope": f"{f['slope']:.2f}", "Typical miss": f"{f['sd']:.1f}",
        "OpenAI less Claude, same score": f"{f['offset']:+.1f} ± {f['offset_half']:.1f}"}
        for (x, y), f in fits.items()]), hide_index=True, width='stretch')
    routes = np.array([r[1:] for r in _idx_routes(models)])
    direct, via = (float(np.sqrt(np.mean((routes[:, i] - routes[:, 0]) ** 2))) for i in (1, 2))
    apart = float(np.mean(np.abs(routes[:, 1] - routes[:, 2])))
    _fn_caption(
        f"Going from AECI to OECI directly or through Epoch's ECI gives much the same answer: "
        f"the two differ by {apart:.1f} points on average, and miss the real score by "
        f"{direct:.1f} and {via:.1f}.",
        ("miss the real score",
         f"Root mean square over the {len(routes)} models all three indexes score, each "
         "predicted by fits that leave it out. Fits use models released since 2025, one slope "
         "and a level for each lab; *typical miss* is the residual sd and every ± is 80%. "
         "OECI is v1.3.1 throughout, and AECI is Anthropic's own chart, not METR's older fit."))

    best = _idx_best(models)

    def cell(v):
        return f"{v[0]:.1f}" if v[1] is None else f"~{v[0]:.0f} ± {v[1]:.0f}"
    st.dataframe(pandas.DataFrame([{
        "Each lab's best model": f"{b['model']} ({b['lab']})",
        **{_IDX_NAMES[k]: cell(b[k]) for k in ('aeci', 'oeci', 'eci')}} for b in best]),
        hide_index=True, width='stretch')
    a, o = best
    last = max((m for m in models if m['lab'] == 'Anthropic' and None not in (m['aeci'], m['oeci'])),
               key=lambda m: m['date'])
    by_gap = {k: a['aeci'][0] - (last['aeci'] - last[k]) for k in ('oeci', 'eci')}
    def lead(k):
        """Anthropic's best less OpenAI's on index `k`, and whether the 80% error covers it."""
        d = a[k][0] - o[k][0]
        return (f"{d:+.1f} on {_IDX_NAMES[k]}"
                + (" (inside the error)" if abs(d) < np.hypot(a[k][1] or 0, o[k][1] or 0) else ""))
    _fn_caption(
        "Internal models included, Anthropic's best less OpenAI's: "
        + ", ".join(lead(k) for k in ('aeci', 'oeci', 'eci')) + ". The rest is estimated.",
        ("estimated",
         f"~ marks an estimate from the fits above. {a['model']} scores above every shared "
         f"Claude model, so the fit is stretched to reach it. At the gap of the newest shared "
         f"one ({last['model']}) instead, it would be {by_gap['oeci']:.1f} on OECI and "
         f"{by_gap['eci']:.1f} on Epoch's ECI, which is where the chart at the top puts it. "
         f"{last['model']}'s AECI is its first internal snapshot's, so that gap may run small."))


# Released Claudes from Fable 5.2 on are trained to know less about LLM research.
_CLAUDE_LIMITED_LINE = " Claude Fable 5.2 is deliberately limited at this work."
_CLAUDE_LIMITED_NOTE = (
    "deliberately limited",
    "From Fable 5.2 on, Anthropic [trains released Claude models]"
    "(https://www.anthropic.com/news/expanding-safeguards-ai-research) to gain less at LLM "
    "research; its internal research models have no such limit. So Fable 5.2's score may "
    "understate Anthropic's real frontier. It stays in the fit.")


def _render_rsi_rsibench():
    """Scale's RSI Bench by release date: each model's gap-closed score, and the
    cross-model ECI fit run from the internal frontier's ECI today at today's
    pace to the 90% bar. Display only: nothing here feeds the takeoff model."""
    rows = load_rsibench()
    fit = _rsibench_eci_fit(rows)
    today = _today()
    start = (today, _tk_trained_now(_TK_ECI_TODAY, today))
    early, mid, late = _rsibench_eta(rows, _TK_ECI_TODAY, start)
    _fn_line(
        "How much of the gap from a working baseline to the best possible result an "
        "agent closes on 45 short LLM research tasks, scored on a hidden test."
        + _CLAUDE_LIMITED_LINE,
        ("45 short LLM research tasks",
         "Pre- and post-training, data, architecture, evals, inference and infra, from "
         "about 60 researchers. Each starts from a working baseline with up to 12 "
         "H100-hours; 0 is the baseline, 100 the task's theoretical best, which is not "
         "always reachable. Mean of 3 attempts per task. Pre-training is the hard "
         "corner: no model averages above 6.2."),
        _CLAUDE_LIMITED_NOTE)

    def _build():
        fig = go.Figure()
        t_end = min((late or mid) + timedelta(days=365), datetime(_RSI_MAX_END_YEAR, 12, 31))
        days = np.arange(0, (t_end - start[0]).days + 1, 7)
        dates = [start[0] + timedelta(days=int(d)) for d in days]
        eci = start[1] + _TK_ECI_TODAY * days / 365.25

        def on_fit(b):
            return 100 / (1 + np.exp(-(fit['y0'] + b * (eci - fit['x0']))))
        a, b = on_fit(fit['lo']), on_fit(fit['hi'])
        fig.add_trace(go.Scatter(x=dates + dates[::-1],
                                 y=np.r_[np.maximum(a, b), np.minimum(a, b)[::-1]],
                                 fill='toself', fillcolor='rgba(79,141,253,0.15)',
                                 line=dict(width=0), name="Slope's 80% CI",
                                 hoverinfo='skip'))
        fig.add_trace(go.Scatter(
            x=dates, y=on_fit(fit['slope']), mode='lines',
            line=dict(color='#4F8DFD', width=2, dash='dash'),
            name=f"Internal frontier on the cross-model fit, {_TK_ECI_TODAY:g} ECI/yr",
            customdata=eci, hovertemplate='%{x|%b %Y}: %{y:.0f} (ECI %{customdata:.0f})'
                                          '<extra></extra>'))
        fig.add_hline(y=_RSIBENCH_TARGET, line=dict(color='#c0392b', dash='dot', width=1.5))
        fig.add_annotation(xref='x domain', x=0.01, y=_RSIBENCH_TARGET, yanchor='bottom',
                           xanchor='left', showarrow=False, text='90% of the gap',
                           font=dict(color='#c0392b', size=11))
        fig.add_trace(go.Scatter(
            x=[r['date'] for r in rows], y=[r['score'] for r in rows], mode='markers',
            name='Released models, scored Dec 2026', marker=dict(color='#4F8DFD', size=10),
            error_y=dict(type='data', array=[r['pm'] for r in rows], color='#999999',
                         thickness=1, width=0),
            customdata=[[r['name'], r['harness'], r['pm'], r['eci']] for r in rows],
            hovertemplate='%{customdata[0]} (%{customdata[1]})<br>Released %{x|%b %d, %Y}'
                          '<br>ECI %{customdata[3]:.1f}<br>Score %{y:.1f} '
                          '± %{customdata[2]}<extra></extra>'))
        _add_today_vline(fig)
        fig.update_layout(
            height=480, margin=dict(l=60, r=30, t=70, b=40),
            xaxis=dict(title='Release date (all scored Dec 2026)',
                       range=[datetime(2026, 6, 1), t_end],
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            yaxis=dict(title='RSI Bench score (% of gap closed)', range=[0, 100],
                       tickfont=dict(color='#1a1a2e'), title_font=dict(color='#1a1a2e'),
                       gridcolor='rgba(0,0,0,0.12)', zeroline=False),
            hovermode='closest', plot_bgcolor='white', paper_bgcolor='white',
            font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, xanchor='left', y=1.02, yanchor='bottom',
                        font=dict(color='#1a1a2e', size=11)),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e',
                            bordercolor='#5c6370'))
        return fig
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)

    e50, e90 = _rsibench_eci_at(fit, 50), _rsibench_eci_at(fit, _RSIBENCH_TARGET)
    rng = f"{early:%b %Y} to {late:%b %Y}" if late else f"from {early:%b %Y}"
    text = (f"Source: [Scale Labs, *RSI Bench*]({_RSIBENCH_SOURCE_URL}) "
            f"([leaderboard]({_RSIBENCH_BOARD_URL}), Dec 2 2026), one evaluation of "
            f"{len(rows)} models. The fit across them reaches 50 at ECI {e50:.0f} and 90 at ECI "
            f"{e90:.0f}; the internal frontier, at ECI {start[1]:.0f} now, gets to 90 "
            f"around {mid:%b %Y} ({rng}).")
    notes = [
        ("internal frontier",
         f"The line starts at the takeoff model's estimate of today's best trained model "
         f"(ECI {start[1]:.0f}, ahead of the best released, {max(r['eci'] for r in rows):.0f}) "
         f"and climbs at its {_TK_ECI_TODAY:g} ECI points a year, so it starts above every "
         f"released model's score and dates when a lab has a 90 model in hand, not when one "
         f"ships. Range: the fit's slope 80% interval only. The leading models alone gain "
         f"about a third as much score per ECI point, which would put 90 near 2030; the "
         f"all-model fit is kept because one evaluation can't yet tell a plateau from noise."),
        ("one evaluation of",
         "Each model in its lab's own agent, at high to maximum effort; the four "
         "open-weight models, run in a generic agent, are left out; ± as the "
         "leaderboard prints it, level unstated. No human "
         "baseline is published, and 100 is a theoretical best, so 90 may sit above what "
         "is reachable.")]
    _fn_caption(text, *notes)


def _render_rsi_metr():
    """METR's AECI acceleration finding beside Epoch's public ECI on one chart:
    Anthropic's models on both indexes, internal models projected onto Epoch's,
    and where the Takeoff model starts today."""
    rows = load_metr_aeci()
    # Anthropic's models sit at their estimated end of training (`produced`),
    # not METR's staff-availability dates; METR's own fit used the latter.
    anth = [dict(r, date=r['produced'] or r['date']) for r in rows if r['chart'] == 'anthropic']
    fit = _metr_hinge([r['date'] for r in anth if r['kind'] != 'not_frontier'],
                      [r['aeci'] for r in anth if r['kind'] != 'not_frontier'])
    _fn_line(
        f"METR finds Anthropic's benchmark index climbing 1.9× its pre-October-2025 "
        "rate, and judges AI R&D there about 2× as fast. Dated by when each model "
        f"finished training, it is {fit['ratio']:.2f}×. Epoch's public index on the "
        "same models shows less.",
        ("Anthropic's benchmark index",
         "AECI: Anthropic's version of Epoch's Capabilities Index, Epoch's code on "
         "Anthropic's mix of internal and external benchmarks. The fit is METR's: "
         "least squares with the slope changing on Oct 7, 2025, refitted here on "
         "the digitized points. METR dates each model by when most staff could use "
         "it; here Anthropic's models sit at an estimated end of training (bars: the "
         "plausible window), which moves 1.90× to 1.91×. Re-dated 10,000 ways at "
         "random within those windows, it stays within 1.80–2.01×."),
        ("judges AI R&D there about 2× as fast",
         "Capabilities on well-specified tasks improving ~2× the Mar 2024–Oct 2025 "
         "rate; 1.3× or 3× would not surprise METR. About 80% of today's "
         "acceleration put down to AI, with substantial uncertainty. Anthropic "
         "redacted most of the evidence METR found most informative."))
    eci = {m['version']: m for m in _eci_rows_by_version()}
    today = _today()
    eci_today = float(st.session_state.get("tk_eci_today", _TK_ECI_TODAY))
    # Outside `_build`: the memo keys on the data it closes over.
    metr_eci = _metr_on_eci(rows)
    tk_now = _tk_trained_now(eci_today, today)
    # Internal models newer than METR's assessment, from Anthropic's own AECI
    # chart: projected ECI as the trained frontier reads them, and that chart's
    # AECI, a later fit than METR's, so drawn apart, never on METR's fit.
    known = {r['model'] for r in metr_eci}
    own = {r['model']: r['aeci'] for r in load_anthropic_aeci() if r['lab'] == 'Anthropic'}
    later = [dict(r, date=r['date'] - _AECI_FINISH_LEAD, produced=True,
                  aeci=own[r['model']])
             for r in _metr_on_eci() if r['model'] not in known and r['model'] in own]

    def _build():
        figure = go.Figure()

        def dots(pts, name, color, symbol, size=9, group=None, show=True, ys=None,
                 what="AECI", note="", **kw):
            if pts and pts[0].get('produced_lo') and ys is None:
                # Each model's plausible end-of-training window, drawn as a segment
                # (plotly draws no error bars on a date axis).
                xs, yv = [], []
                for r in pts:
                    xs += [r['produced_lo'], r['produced_hi'], None]
                    yv += [r['aeci'], r['aeci'], None]
                figure.add_trace(go.Scatter(
                    x=xs, y=yv, mode='lines', line=dict(color=color, width=2),
                    opacity=0.45, hoverinfo='skip', showlegend=False, legendgroup=group or name))
            figure.add_trace(go.Scatter(
                x=[r['date'] for r in pts], y=ys or [r['aeci'] for r in pts], mode='markers',
                name=name, legendgroup=group or name, showlegend=show,
                marker=dict(color=color, symbol=symbol, size=size,
                            line=dict(width=1.5, color=color)),
                # Anthropic's points sit at an estimated end of training, so they
                # read "(internal)" and "~"; other labs' points are public releases.
                hovertext=[(f"{r['model']} (internal)<br>Training ends ~{r['date']:%b %d, %Y}"
                            if r.get('produced') else f"{r['model']}<br>Released {r['date']:%b %d, %Y}")
                           + f"<br>{what} {y:.1f}{note}"
                           for r, y in zip(pts, ys or [r['aeci'] for r in pts])],
                hoverinfo='text', **kw))

        # One meaning per channel: shape is the index (circle AECI, square Epoch
        # ECI), colour the models (green public Claude, orange internal Claude,
        # blue other labs); grey diamonds are only today's estimates, as elsewhere.
        green, orange, blue = '#1a7048', '#d8774f', '#5b8fd9'
        dots([r for r in anth if r['kind'] == 'frontier'], "Claude public: AECI",
             green, 'circle', group='pub')
        dots([r for r in anth if r['kind'] == 'not_frontier'], "Claude public: AECI",
             green, 'circle-open', group='pub', show=False)
        dots([r for r in anth if r['kind'] == 'internal'], "Claude internal: AECI",
             orange, 'circle')
        produced = {r['model']: r['date'] for r in anth}
        projected = [dict(r, date=produced.get(r['model'], r['date']), produced=True)
                     for r in metr_eci if r['projected'] and r['kind'] == 'internal']
        dots(projected, "Claude internal: ECI, projected", orange, 'square-open',
             ys=[r['eci'] for r in projected],
             what="Projected ECI", note=" (AECI less Claude's gap at that date; bar: 80%)",
             error_y=dict(type='data', array=[1.2816 * r['sd'] for r in projected],
                          color='rgba(216,119,79,0.45)', thickness=1, width=0))
        if later:
            dots(later, "Later internal (Anthropic's chart): ECI, projected", orange,
                 'square-open', ys=[r['eci'] for r in later], what="Projected ECI",
                 note=" (Anthropic's AECI less its Fable 5.2 gap; bar: 80%)",
                 error_y=dict(type='data', array=[1.2816 * r['sd'] for r in later],
                              color='rgba(216,119,79,0.45)', thickness=1, width=0))
            dots(later, "Later internal: Anthropic's own AECI", orange, 'triangle-up-open',
                 size=10, note=" on Anthropic's Dec 2026 chart, a later fit than METR's")
        matched = [(r, eci[r['epoch_model']]) for r in anth if r['epoch_model'] in eci]
        figure.add_trace(go.Scatter(
            x=[e['date'] for _, e in matched], y=[e['eci'] for _, e in matched],
            mode='markers', name="Claude public: ECI",
            marker=dict(color=green, symbol='square', size=7),
            text=[f"{r['model']}: ECI {e['eci']:.1f} (AECI {r['aeci']:.1f})" for r, e in matched],
            hovertemplate='%{text}<br>Released %{x|%b %d, %Y}<extra></extra>'))
        others = [r for r in rows if r['chart'] == 'all_developers' and r['kind'] == 'other']
        dots(others, "Other labs: AECI", blue, 'circle', size=6)
        first = min(r['date'] for r in anth + others)
        last = max(r['date'] for r in anth)
        fit_name = (f"Fit by end of training: +{fit['pre']:.0f} → +{fit['post']:.0f} AECI a year "
                    f"({fit['ratio']:.2f}×; METR's, by availability: 1.90×)")
        for (a, b, slope, dash, color, show) in (
                (first, _METR_BREAK, fit['pre'], None, '#2c3e50', True),
                (_METR_BREAK, last, fit['post'], None, '#2c3e50', False),
                (last, today, fit['post'], 'dot', '#2c3e50', False),
                (_METR_BREAK, today, fit['pre'], 'dash', '#b0b7bb', False)):
            ys = [fit['icpt'] + slope * (d - _METR_BREAK).days / 365.25 for d in (a, b)]
            figure.add_trace(go.Scatter(
                x=[a, b], y=ys, mode='lines', hoverinfo='skip', legendgroup='fit',
                name=fit_name if show else ('fit carried to today' if dash == 'dot' else ''),
                showlegend=show, line=dict(color=color, dash=dash, width=2)))
        # Where the Takeoff model's ECI projection starts: today's trained frontier.
        aeci_now = fit['icpt'] + fit['post'] * (today - _METR_BREAK).days / 365.25
        # Today's estimates in the chart's own shapes: a circle on METR's AECI
        # trend, a square where the takeoff model's ECI starts.
        figure.add_trace(go.Scatter(
            x=[today], y=[aeci_now], mode='markers+text', showlegend=False,
            text=[f"today (est.)<br>AECI {aeci_now:.0f}"], textposition='top right',
            textfont=dict(size=11), marker=dict(symbol='circle-open', size=11,
                                                color='#2c3e50', line=dict(width=2)),
            hovertemplate="METR's post-break AECI line carried to today<extra></extra>"))
        figure.add_trace(go.Scatter(
            x=[today], y=[tk_now], mode='markers+text', showlegend=False,
            text=[f"today (est.)<br>ECI {tk_now:.0f}<br>model starts"],
            textposition='bottom right', textfont=dict(size=11),
            marker=dict(symbol='square-open', size=11, color='#2c3e50', line=dict(width=2)),
            hovertemplate="Where the takeoff model's ECI starts: the latest US release "
                          "plus the US ship lag at today's ECI growth, i.e. the best "
                          "model as trained today<extra></extra>"))
        _add_today_vline(figure)
        figure.update_layout(
            height=480, margin=dict(l=50, r=20, t=20, b=20),
            xaxis=dict(title='Training ends (internal) date',
                       range=[first - timedelta(days=20), today + timedelta(days=130)],
                       gridcolor='rgba(0,0,0,0.10)'),
            yaxis=dict(title='Capabilities index (AECI or ECI)', gridcolor='rgba(0,0,0,0.10)'),
            plot_bgcolor='white', paper_bgcolor='white', font=dict(color='#1a1a2e'),
            legend=dict(orientation='h', x=0, y=-0.14, yanchor='top', font=dict(size=11)),
            hoverlabel=dict(bgcolor='#ffffff', font_color='#1a1a2e'))
        return figure
    st.plotly_chart(_fig_memo(_build), width='stretch', theme=None)
    offsets = _metr_offsets(rows)
    recent = [o['offset'] for o in offsets if o['anthropic'] and o['date'] >= datetime(2026, 4, 1)]
    gap_others = [o['offset'] for o in offsets
                  if not o['anthropic'] and o['date'] >= _METR_GAP_FROM]
    _, gap_slope, _ = _metr_gap_trend(rows)
    _fn_caption(
        "Circles are AECI, squares Epoch ECI; the dark open marks are today's estimates. "
        "Why the two differ: same code and scale, but different benchmarks, "
        "bigger token budgets and internal-use dates. Those explain the steady "
        f"~{np.median(gap_others):+.0f} on other labs' models; recent Claude models sit "
        f"{min(recent):+.0f} to {max(recent):+.0f}, a gap growing ~{gap_slope:.0f} a "
        "year whose cause we can't yet pin down. Projected ECI takes it off.",
        ("different benchmarks",
         "AECI: Anthropic's mix of internal and external benchmarks. ECI: Epoch's "
         "public set."),
        ("bigger token budgets",
         "Anthropic's runs: ~2.5M input and 72k output tokens an attempt (10M and 94k "
         "on agentic coding). Epoch's: ~0.5M and 10k. METR guesses more tokens add "
         "\"a handful of points\", similarly across models."),
        ("internal-use dates",
         "AECI dates a model when most Anthropic staff could use it; ECI at public "
         "release, weeks to months later."),
        ("whose cause we can't yet pin down",
         "Every 2026 model scored on both indexes is a Claude model, so the data "
         "can't separate two causes: AECI favouring Claude, or Epoch's benchmarks "
         "saturating on the newest models."),
        ("Projected ECI",
         "Each internal model's AECI less Claude's gap at its date (fitted since "
         "2025), with 80% bars: what Epoch's index would likely read. Blue dots are "
         "other labs' record-setting models; METR shows no others. Triangles: internal models newer than METR's assessment, on Anthropic's own "
         "AECI chart (Dec 2026), a later fit whose scale sits a few points off METR's, "
         "so they stay off METR's fit. Their squares "
         "are the projected ECI the takeoff model's trained frontier uses."))


def _render_rsi_direction(end_year):
    """Anthropic's detour study: can the model pick a better next step?

    Fitted and projected exactly as the CoBench half is: a bounded win rate,
    so the trend runs on the log-odds, dated against the study's own 90%
    practical ceiling.
    """
    _fn_line(
        "Automating research means choosing what to do next, not just doing "
        "it. Anthropic replayed 129 turns where one of its own researchers "
        "went the wrong way and asked each model for the next step instead.",
        ("129 turns where one of its own researchers went the wrong way",
         "Real Claude Code sessions from January–March 2026 on open-ended "
         "problems — debugging a training crash, chasing a benchmark "
         "regression. Anthropic found 129 moments where the researcher took a "
         "detour that sent the session off-track, showed each model only the "
         "work before the detour, and had a separate Claude that could see "
         "the whole session, resolution included, judge whose next step was "
         "better."))

    rows = datasets.rsi_dir_all()
    frontier = datasets.rsi_dir_frontier_all()
    base, intercept, slope = _rsi_dir_fit(frontier)
    fit_dt = np.log(2) / slope if slope > 0 else 0.0
    cur = frontier[-1]

    def _build():
        fig = go.Figure()

        if slope > 0:
            n = N_SAMPLES
            proj_slope = np.log(2) / np.maximum(
                _lognormal_around(fit_dt, *_rsi_dir_dt_ci(frontier, round(fit_dt)), n=n), 1.0)
            start_logit = np.random.normal(*_rsi_dir_start(frontier), n)

            end_date = datetime(end_year, 12, 31)
            pdays = _fan_days(max((end_date - cur['date']).days, 1))
            pdates = [cur['date'] + timedelta(days=int(d)) for d in pdays]
            pct = _fan_pctiles(start_logit, proj_slope, pdays, (5, 10, 25, 50, 75, 90, 95),
                               logit=True)

            _rsi_fan_bands(fig, pdates, pct)

            hdays = np.arange(0, (cur['date'] - base).days + 1, dtype=float)
            hdates = [base + timedelta(days=int(d)) for d in hdays]
            hy = _inv_logit(intercept + slope * hdays) * 100
            fig.add_trace(go.Scatter(
                x=hdates, y=hy.tolist(), mode='lines',
                line=dict(color='#2c3e50', width=2.5),
                name=f"Fitted trend (2× odds:{fit_dt:.0f}d)",
                hovertext=[f"{d.strftime('%b %d, %Y')}<br>Trend: {y:.1f}%"
                           for d, y in zip(hdates, hy)],
                hoverinfo='text'))
            _rsi_median_line(fig, pdates, pct[50], "{:.1f}%")
            x_end = pdates[-1]
        else:
            x_end = cur['date']

        for r, _pos in zip(rows, _rsi_dir_label_positions(rows)):
            _is_fr = r['is_frontier']
            fig.add_trace(go.Scatter(
                x=[r['date']], y=[r['better']],
                mode='markers+text' if _pos else 'markers',
                marker=dict(color='#4F8DFD' if _is_fr else '#aaaaaa', size=12,
                            symbol='circle' if _is_fr else 'circle-open',
                            line=dict(color='white' if _is_fr else '#777777', width=2)),
                text=[r['name'].replace('Claude ', '')] if _pos else None,
                textposition=_pos or 'top center',
                textfont=dict(size=10, color='#1a1a2e'),
                hovertext=f"{r['name']}<br>{_rsi_date_label(r)}<br>"
                          f"Better: {r['better']:.0f}% · tie: {r['tie']:.0f}%",
                hoverinfo='text', showlegend=False))

        fig.add_hline(
            y=_RSI_DIR_TARGET, line=dict(color='#e74c3c', width=1.5, dash='dash'),
            annotation_text=f"{_RSI_DIR_TARGET:.0f}% — the study's practical "
                            "ceiling: a judge shown the finished session",
            annotation_position="top left",
            annotation_font=dict(size=11, color='#e74c3c'))
        _add_today_diamond(fig, 'Median projection', lambda v: f"{v:.0f}%", label="trend")
        _add_today_vline(fig)

        fig.update_layout(
            height=520, margin=dict(l=50, r=60, t=50, b=40),
            font=dict(color='#1a1a2e'),
            xaxis=dict(title="Release date",
                       range=[rows[0]['date'] - timedelta(days=25), max(x_end, rows[-1]['date'])],
                       **_RSI_AXIS),
            yaxis=dict(title="Sampled turns where the model's next step won (%)",
                       range=[0, 100], ticksuffix='%',
                       **_RSI_AXIS),
            hovermode='closest',
            legend=dict(yanchor='bottom', y=0.02, xanchor='right', x=0.98,
                        bgcolor='rgba(255,255,255,0.95)', font=dict(color='#1a1a2e')),
            plot_bgcolor='white', paper_bgcolor='white')
        return fig
    st.plotly_chart(_fig_memo(_build), width="stretch")

    _fn_caption(
        "The turns were chosen for having room for improvement, and the bar "
        "is the study's own ceiling. Source: "
        f"[Anthropic, *When AI builds itself*]({_RSI_DIR_SOURCE_URL}).",
        ("chosen for having room for improvement",
         "So this is not “how often Claude out-researches a human”: "
         "the sample is turns where the researcher's own next move was "
         "already known to be a detour. It measures the trend in that "
         "comparison, not its level."),
        ("the study's own ceiling",
         f"{_RSI_DIR_TARGET:.0f}% is what a model shown the complete session, "
         "resolution included, scores against the same researchers — the only "
         "bar the study names, and the one the fan is dated against. The fan "
         "is a log-odds trend, so it carries on past that line; nothing in "
         "the study says a model gets there."))


def _render_rsi_tasteval(end_year):
    """TasteVal: how much compute a model's experiment choices save against
    expert researchers', then how well it predicts an experiment's result.
    Neither enters the automated-coder blend; both feed Takeoff's judgment
    elasticity and the prediction card. The multiplier runs on as a fan from
    the post-GPT-5.2 fit (no bar or ETA: the experts are already passed); the
    prediction curve is the paper's own."""
    _fn_line(
        "Research also means picking which experiment to run. TasteVal has a "
        "model design the experiments on eight AI R&D tasks while a fixed "
        "coder runs them, and asks how much compute it needs to match "
        "expert researchers." + _CLAUDE_LIMITED_LINE,
        ("how much compute it needs to match expert researchers",
         "The compute multiplier: the GPU hours the best of two or more "
         "human experts needed to reach a score, over the hours the model "
         "needed, on one H100 with a 40-hour budget. 2× means the model's "
         "choices got there on half the compute. Serial compute only, and "
         "tasks built to be quick to score, so the paper says the level may "
         "overstate frontier R&D."),
        _CLAUDE_LIMITED_NOTE)

    rows = load_tasteval()
    _render_tasteval_multiplier(rows, end_year)
    _render_tasteval_prediction(rows, end_year)


def _render_tasteval_multiplier(rows, end_year):
    """TasteVal's compute multiplier: the two fitted regimes, the scores, the ECI
    estimates and the post-break fan, then its caption."""
    segs = _tasteval_fit(rows)
    brk = datetime.strptime(_TASTEVAL_BREAK, '%Y-%m-%d')
    est = _tasteval_eci_estimate(rows)   # outside `_build`: the memo keys on it

    def _build():
        fig = go.Figure()
        for d0, d1, icpt, slope in segs:
            days = np.arange(0, (d1 - d0).days + 1, 7, dtype=float)
            dates = [d0 + timedelta(days=int(d)) for d in days]
            ys = 2 ** (icpt + slope * np.array([(d - brk).days / 365.25 for d in dates]))
            fig.add_trace(go.Scatter(
                x=dates, y=ys.tolist(), mode='lines',
                line=dict(color='#2c3e50', width=2.5),
                name=f"{'Before' if d0 < brk else 'From'} GPT-5.2: "
                     f"2× every {12 / slope:.1f} mo",
                hoverinfo='skip'))
        for fitted, name in ((True, "Frontier models (fitted)"),
                             (False, "Not fitted")):
            pts = [r for r in rows if r['fitted'] == fitted]
            # A CI that rounds to 0.00 is drawn to the axis floor, not to log(0).
            lo = [max(r['lo'], 0.005) for r in pts]
            fig.add_trace(go.Scatter(
                x=[r['date'] for r in pts], y=[r['mult'] for r in pts],
                mode='markers', name=name,
                marker=dict(color='#4F8DFD' if fitted else '#aaaaaa', size=11,
                            symbol='circle' if fitted else 'circle-open',
                            line=dict(color='white' if fitted else '#777777', width=2)),
                error_y=dict(type='data', symmetric=False,
                             array=[r['hi'] - r['mult'] for r in pts],
                             arrayminus=[r['mult'] - l for r, l in zip(pts, lo)],
                             color='rgba(79,141,253,0.4)' if fitted else 'rgba(0,0,0,0.2)',
                             thickness=1.2, width=3),
                hovertext=[f"{r['name']}" + (f" ({r['setting']})" if r['setting'] else "")
                           + f"<br>{r['date'].strftime('%b %d, %Y')}"
                           f"<br>Compute multiplier: {r['mult']:.2f}×"
                           f" (95% CI {r['lo']:.2f}–{r['hi']:.2f})"
                           for r in pts],
                hoverinfo='text'))
        if est:
            fig.add_trace(go.Scatter(
                x=[e['date'] for e in est], y=[e['mult'] for e in est],
                mode='markers+text', name="Estimated from ECI (not scored)",
                marker=dict(color='white', size=11, symbol='diamond-open',
                            line=dict(color='#d35400', width=2)),
                error_y=dict(type='data', symmetric=False,
                             array=[e['hi'] - e['mult'] for e in est],
                             arrayminus=[e['mult'] - e['lo'] for e in est],
                             color='rgba(211,84,0,0.4)', thickness=1.2, width=3),
                text=[e['name'].replace('Claude ', '') + " (est.)" for e in est],
                textposition='middle right', textfont=dict(size=10, color='#d35400'),
                hovertext=[f"{e['name']}<br>{e['date'].strftime('%b %d, %Y')}"
                           f"<br>Estimated multiplier: {e['mult']:.1f}× "
                           f"(80% {e['lo']:.1f}–{e['hi']:.1f}×)<br>from its ECI "
                           f"{e['eci']:.1f}, at 2× per {e['per_doubling']:.1f} ECI "
                           "points (the scored models since GPT-5.2); not in the fit"
                           for e in est],
                hoverinfo='text'))
        # Only the leader is named: the models just past 1× ship within weeks of
        # each other and their labels collide.
        top = max(rows, key=lambda r: r['mult'])
        fig.add_annotation(x=top['date'], y=np.log10(top['mult']),
                           text=top['name'].replace('Claude ', ''),
                           showarrow=False, xanchor='right', xshift=-8,
                           font=dict(size=10, color='#1a1a2e'))
        fig.add_hline(y=1.0, line=dict(color='#e74c3c', width=1.5, dash='dash'))
        # By hand, not `annotation_text`: on a log axis plotly reads an
        # annotation's y as the exponent.
        fig.add_annotation(
            xref='x domain', x=0.01, y=0.0, yanchor='bottom', xanchor='left',
            text="1× — the best human expert", showarrow=False,
            font=dict(size=11, color='#e74c3c'))
        # The post-break fit carried on as a fan, like the other evidence charts:
        # 80% from half to double its doubling time, widened to the t-interval.
        post = [r for r in rows if r['fitted'] and r['date'] >= brk]
        _d0, _d1, p_icpt, p_slope = segs[-1]
        y_top = 6.0
        if len(post) >= 2 and p_slope > 0:
            pdays = [(r['date'] - post[0]['date']).days for r in post]
            fit_dt = 365.25 / p_slope                       # days per doubling
            dt_lo, dt_hi = _dt_ci_t_widened(pdays, np.log([r['mult'] for r in post]), fit_dt)
            anchor = post[-1]['date']
            fitted = np.log(2) * (p_icpt + p_slope * (anchor - brk).days / 365.25)
            centre, sigma = _fan_start_on_trend(fitted, np.log(post[-1]['mult']), 0.0)
            # A local generator: this chart's draws must not shift the tab's stream.
            rng = np.random.default_rng(20261106)
            n = N_SAMPLES
            starts = rng.normal(centre, sigma, n)
            slopes = np.log(2) / rng.lognormal(
                np.log(fit_dt), np.log(dt_hi / dt_lo) / (2 * 1.282), n)
            end = datetime(int(end_year), 12, 31)
            fdays = _fan_days(max((end - anchor).days, 1))
            fdates = [anchor + timedelta(days=float(d)) for d in fdays]
            pct = _fan_pctiles(starts, slopes, fdays, (10, 50, 90))
            med, fast, slow = pct[50], pct[90], pct[10]
            a_val = float(np.exp(centre))
            fig.add_trace(go.Scatter(
                x=fdates + fdates[::-1], y=list(fast) + list(slow[::-1]), fill='toself',
                mode='lines', fillcolor='rgba(52,152,219,0.18)', line=dict(width=0),
                name='80% CI', hoverinfo='skip'))
            fig.add_trace(go.Scatter(
                x=fdates, y=med.tolist(), mode='lines', name='Median projection',
                line=dict(color='#2c3e50', dash='dash'),
                hovertemplate='%{x|%b %d, %Y}<br>Median: %{y:.1f}×<extra></extra>'))
            today = _today()
            y_top = max(y_top, 20 * a_val * 2 ** (max((today - anchor).days, 0) / fit_dt))
        _add_today_diamond(fig, 'Median projection', lambda v: f"{v:.1f}×",
                           label="trend", log=True)
        _add_today_vline(fig)
        x_end = max(datetime(int(end_year), 12, 31), rows[-1]['date']) + timedelta(days=45)
        fig.update_layout(
            height=480, margin=dict(l=50, r=60, t=50, b=40),
            font=dict(color='#1a1a2e'),
            xaxis=dict(title="Release date",
                       range=[rows[0]['date'] - timedelta(days=45), x_end],
                       **_RSI_AXIS),
            yaxis=dict(title="Compute multiplier vs. experts (×)", type='log',
                       range=[np.log10(0.004), np.log10(y_top)],
                       **_RSI_AXIS),
            hovermode='closest',
            legend=dict(yanchor='bottom', y=0.02, xanchor='right', x=0.98,
                        bgcolor='rgba(255,255,255,0.95)', font=dict(color='#1a1a2e')),
            plot_bgcolor='white', paper_bgcolor='white')
        return fig
    st.plotly_chart(_fig_memo(_build), width="stretch")

    top = max(rows, key=lambda r: r['mult'])
    doubling = f"every {12 / segs[-1][3]:.1f} months since GPT-5.2"
    _fn_caption(
        f"{top['name'].replace('Claude ', '')} leads at {top['mult']:.1f}× the experts, "
        f"and the multiplier has doubled {doubling}. Source: "
        f"[P-Zero Research, *TasteVal*]({_TASTEVAL_SOURCE_URL}), Table 2, and its "
        f"[leaderboard]({_TASTEVAL_BOARD_URL}).",
        (doubling,
         "The paper's Chow scan puts a break at GPT-5.2 (14 months a doubling "
         "before it, 3.0 from it through Opus 5.5); this line also fits the "
         "frontier models P-Zero has scored since, which its own fits leave "
         "out. Read against capability that is 15.7 then 4.6 ECI "
         "points a doubling, and Takeoff's judgment elasticity carries both "
         "regimes, since a steady trend in final scores reproduces the break "
         "as models near the experts' flattening curve. At a 5-hour budget "
         "the doubling stretches to ~7 months."),
        ("Table 2",
         "Each model at its main setting, the highest reasoning available "
         "(GPT-5.2 at high). Grey points are outside the fit: the "
         "non-frontier models (the Kimis, GLM-5.3, Inkling) and two baselines. "
         "Models scored after the paper (Fable 5.2 and GPT-6.2 Astra among "
         "them) come from the leaderboard; dates are Epoch's release dates."
         + (" The orange diamond is not scored: its "
            "multiplier is estimated from its ECI, on the line the scored models "
            "since GPT-5.2 trace from ECI to multiplier, which the Chinese "
            "models also sit on." if _tasteval_eci_estimate(rows) else "")))


def _render_tasteval_prediction(rows, end_year):
    """TasteVal's prediction error: the paper's sigmoid refit and its extrapolation,
    the models scored since, then its caption."""
    pred_end = datetime(end_year, 12, 31)
    first = datetime(2024, 4, 9)               # GPT-4 Turbo, the paper's first
    last = rows[-1]['date']
    grid = [first + timedelta(days=int(d))
            for d in _fan_days((pred_end - first).days)]
    mase = _tasteval_predict_mase(grid)
    bar = (_TASTEVAL_PREDICT_BASELINE - _TASTEVAL_PREDICT_TARGET / 100
           * (_TASTEVAL_PREDICT_BASELINE - _TASTEVAL_PREDICT_FLOOR))
    def _build():
        fig = go.Figure()
        fan_dates = [d for d in grid if d >= last]
        fan = _tasteval_predict_fan(fan_dates)
        fig.add_trace(go.Scatter(
            x=fan_dates + fan_dates[::-1], y=list(fan[90]) + list(fan[10][::-1]),
            fill='toself', fillcolor='rgba(52,152,219,0.18)', line=dict(width=0),
            name='80% CI', hoverinfo='skip'))
        for past, dash, name in ((True, 'solid', "The fit"),
                                 (False, 'dash', "Its extrapolation")):
            idx = [i for i, d in enumerate(grid) if (d <= last) == past]
            if past and idx and idx[-1] + 1 < len(grid):
                idx.append(idx[-1] + 1)     # meet the dashed half
            fig.add_trace(go.Scatter(
                x=[grid[i] for i in idx], y=[float(mase[i]) for i in idx],
                mode='lines', name=name,
                line=dict(color='#2c3e50', width=2.5, dash=dash),
                hovertext=[f"{grid[i].strftime('%b %Y')}<br>MASE {mase[i]:.3f}"
                           for i in idx],
                hoverinfo='text'))
        held = [(n, datetime.strptime(d, '%Y-%m-%d'), m, lo, hi)
                for n, d, m, lo, hi in _TASTEVAL_PREDICT_HELDOUT]
        if held:
            on_curve = _tasteval_predict_mase([h[1] for h in held])
            fig.add_trace(go.Scatter(
                x=[h[1] for h in held], y=[h[2] for h in held],
                mode='markers+text', name="Scored after the paper",
                marker=dict(color='#d35400', size=10),
                error_y=dict(type='data', symmetric=False,
                             array=[h[4] - h[2] for h in held],
                             arrayminus=[h[2] - h[3] for h in held],
                             color='rgba(211,84,0,0.5)'),
                text=[h[0].replace("Claude ", "") for h in held],
                textposition='bottom right', textfont=dict(size=11, color='#d35400'),
                hovertext=[f"{h[0]} ({h[1].strftime('%b %Y')})<br>MASE {h[2]:.3f} "
                           f"(95% CI {h[3]:.3f}–{h[4]:.3f})<br>the curve: "
                           f"{c:.3f}" for h, c in zip(held, on_curve)],
                hoverinfo='text'))
        for y, color, label in ((_TASTEVAL_PREDICT_BASELINE, '#6b7280',
                                 f"{_TASTEVAL_PREDICT_BASELINE} — predict the run's last score"),
                                (_TASTEVAL_PREDICT_FLOOR, '#5b9bd5',
                                 f"{_TASTEVAL_PREDICT_FLOOR} — replication noise floor"),
                                (bar, '#e74c3c',
                                 f"{_TASTEVAL_PREDICT_TARGET:.0f}% of the gap closed")):
            fig.add_hline(y=y, line=dict(color=color, width=1.5, dash='dash'),
                          annotation_text=label, annotation_position="top left",
                          annotation_font=dict(size=11, color=color))
        _add_today_diamond(fig, "Its extrapolation", lambda v: f"{v:.2f}", label="extrapolated")
        _add_today_vline(fig)
        fig.update_layout(
            height=420, margin=dict(l=50, r=60, t=50, b=40),
            font=dict(color='#1a1a2e'),
            xaxis=dict(title="Release date",
                       range=[first - timedelta(days=45), pred_end],
                       **_RSI_AXIS),
            yaxis=dict(title="Prediction error (MASE)", range=[0.15, 0.65],
                       **_RSI_AXIS),
            hovermode='closest',
            legend=dict(yanchor='top', y=0.98, xanchor='right', x=0.98,
                        bgcolor='rgba(255,255,255,0.95)', font=dict(color='#1a1a2e')),
            plot_bgcolor='white', paper_bgcolor='white')
        return fig
    st.plotly_chart(_fig_memo(_build), width="stretch")

    _fn_caption(
        "Predicting an experiment's score before running it: models have "
        "closed half the gap from a naive guess to the noise floor. The curve "
        "is the paper's sigmoid, refit with the models scored since.",
        ("Predicting an experiment's score",
         "Given the task, the experiment's description and the run's earlier "
         "results, predict its validation score. 1,173 experiments from 120 "
         "runs, scored by mean absolute scaled error: lower is better, 0.608 "
         "is what guessing the last score gets, 0.211 the floor set by "
         "re-running experiments with fresh seeds."),
        ("refit with the models scored since",
         "The paper's sigmoid runs from 0.608 to 0.211 and is fit through "
         "GPT-4 Turbo to Opus 5.5 (midpoint July 2026, 0.51 a year, "
         f"{_TASTEVAL_PREDICT_TARGET:.0f}% in October 2030). Here its ten "
         "models, read off its figure, are refit with "
         + ", ".join(h[0] for h in _TASTEVAL_PREDICT_HELDOUT)
         + f", weighted by their error bars: midpoint "
         f"{datetime.strptime(_TASTEVAL_PREDICT_MID, '%Y-%m-%d'):%B %Y}, "
         f"{_TASTEVAL_PREDICT_RATE:.2f} a year, {_TASTEVAL_PREDICT_TARGET:.0f}% in "
         f"{datetime.strptime(_TASTEVAL_PREDICT_DATES[1], '%Y-%m-%d'):%B %Y}. "
         "The same fit on the ten alone lands within a week of the paper's. Its "
         f"{_TASTEVAL_PREDICT_TARGET:.0f}% crossing is the milestone card "
         "below, which, like this chart, sits outside the automated-coder "
         "projection: predicting results is research skill, not coding."))


def _fill_al5_card(years, today, horizon=None, end_date=None):
    """Draw the AL5 milestone card into its slot from `_tk_al5_at`'s years per
    scenario, or, with None (no run, or none yet), from the raw trend."""
    slot = run_state.get().get("al5_card")
    if slot is None:
        return
    box, label, note, trend = slot
    fmt = lambda t: (f"{today + timedelta(days=float(t) * 365.25):%b %Y}"
                     if t <= horizon else f"after {end_date:%Y}")
    early, med, late = (
        [f"{d:%b %Y}" for d in trend] if years is None else
        [fmt(np.quantile(years, q, method="lower")) for q in (.1, .5, .9)])
    with box.container():
        st.metric(label, med, help=note if years is None else (
            "Read from the takeoff simulation, not a separate forecast: AL5 trails AL4 by each "
            "scenario's own gap, along that scenario's own pace of progress, and lands no later "
            "than its RSI date, since at RSI no research stage needs people (*Autopilot from "
            "RSI*; off, only the pace applies). It cannot check RSI. The index's trend alone, "
            f"at a constant pace, says {trend[1]:%b %Y} (80%: {trend[0]:%b %Y} to "
            f"{trend[2]:%b %Y}). **AL5 has no measurements: it is zero in every month.**"
            + _tk_staff_al5_note()))
        st.caption(f"80% CI: {early} \u2013 {late}")


def _pc_render_milestones(timing_label, today, condition=True, ramp_days=0.0,
                          end_year=None):
    """Capabilities Milestones and the automated coder blend under them. With
    `condition` (the sidebar's "not crossed yet" checkbox, default off) both are
    conditioned on the present via `_pc_condition_on_today`: the cards read
    the same conditioned draws the blend mixes, so they cannot disagree.
    """
    today = today.replace(hour=0, minute=0, second=0, microsecond=0)
    _cap, survival, _cap_raw, _notes = _pc_rsi_components(
        today, timing_label, condition, ramp_days)
    passed = _pc_passed()
    if _cap:
        st.subheader("Capabilities Milestones")
        _start = 0
        for _size in _pc_card_rows(len(_cap)):
            _chunk = _cap[_start:_start + _size]
            _start += _size
            for col, (slug, lab, _anchor, _days) in zip(st.columns(_size),
                                                         _chunk):
                early, med, late = _pc_eta_dates(_anchor, _days)
                if slug == f"al5_{_RSI_AL5_TARGET:.0f}":
                    # Dated by the simulation, which runs below: `_fill_al5_card`.
                    run_state.get()["al5_card"] = (col.empty(), lab, _notes.get(slug),
                                                   (early, med, late))
                    _fill_al5_card(None, today)
                    continue
                with col:
                    if slug in passed:
                        st.metric(lab, "Passed", help=_notes.get(slug))
                        st.caption(f"{passed[slug][1]}, {passed[slug][0]:%b %Y}")
                        continue
                    st.metric(lab, med.strftime('%b %Y'),
                              help=_notes.get(slug))
                    st.caption(f"80% CI: {early:%b %Y} \u2013 {late:%b %Y}")

        _cond_note = ("" if not condition else
                      " Dates are conditioned on the milestone not having "
                      "crossed by today.")
        st.caption(
            "Each card reproduces its own tab at that tab's defaults, so the "
            "two cannot quote different dates for the same bar \u2014 hover a "
            "card for its fit, its clock and what the bar means."
            + _cond_note)

        _pc_render_rsi_blend(_pc_blend_parts(_cap), today, survival,
                             horizon=(datetime(end_year, 12, 31)
                                      if end_year else None),
                             raw_components=_cap_raw and _pc_blend_parts(_cap_raw))
