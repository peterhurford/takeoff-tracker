"""Pacing: plan settings and presets, compute projections, milestone ETAs and the capability
blend (docs/china-pacing.md)."""

from datetime import datetime, timedelta
from types import SimpleNamespace
import bisect
import statistics

import numpy as np
import streamlit as st

import takeoff_model as takeoff

from tracker import datasets
from tracker import run_state
from tracker.config import N_SAMPLES
from tracker.dates import _pc_add_months
from tracker.fmt import fmt_hrs
from tracker.stats import _logit, _lognormal_around, _lognormal_from_ci, _seeded_rng, fit_line
from tracker.data.metr import _metr_pos_ci
from tracker.data.eci import _eci_mtime, load_eci_frontier
from tracker.data.datacenters import _DAYS_6MO
from tracker.data.rli import _rli_start_interval
from tracker.data.rsi import (
    _fan_start_on_trend, _rsi_al5_lag, _RSI_AL5_TARGET, _rsi_al5_tau_draws, _rsi_auto_dt_ci,
    _rsi_auto_fit, _rsi_auto_start, _RSI_AUTO_TARGET, _RSI_CODE_POS_FACTOR, _RSI_CODE_TARGET,
    _RSI_DIR_N, _RSI_DIR_POS_CI, _RSI_DIR_TARGET, _RSI_EXPERIMENT_TARGET, _rsi_horizon_draws,
    _RSI_HORIZON_TARGET_HRS, _RSI_SUBSTITUTION_BAR, _RSI_SURVEY_POS_FACTOR,
    _TASTEVAL_PREDICT_DATES, _TASTEVAL_PREDICT_PUBLISHED, _TASTEVAL_PREDICT_TARGET,
    load_rsi_automation, load_rsi_code, load_rsi_experiments, load_rsi_horizon, load_rsi_openai_code_quarters,
    load_rsi_survey,
)
from tracker.data.revenue import _ANTHROPIC_REVENUE, _OPENAI_REVENUE
from tracker.ship_lag import _ship_lag, _SHIP_LAG_DEFAULTS
from tracker.models.eci import _eci_internal_models
from tracker.models.datacenters import (
    _cc_cn_band, _DC_CN_ACCESS_ABROAD, _DC_CN_USABLE,
    _DC_CN_USABLE_LOGIT_SD,
    _dc_company_networked_series, _dc_country_groups, _dc_country_steps, _DC_CTY_CN,
    _DC_CTY_CN_ACCESS, _DC_CTY_CN_DOMESTIC, _dc_cty_fit, _DC_CTY_PLAN_HORIZON_DAYS, _DC_CTY_US,
    _DC_DEFAULTS, _DC_PARTY_OPTIONS, _dc_series_for_metric, _dc_site_country, _dc_timing_shift,
    _PC_HORIZON, _pc_projection,
)
from tracker.models.china_sources import (
    _cn_src_channel_cut, _CN_SRC_EXT_LAST, _CN_SRC_LEGAL_COUNT_GROWTH,
    _CN_SRC_SMUGGLED_COUNT_GROWTH,
    _cn_src_supply_cut, _DUV_CN_OUTPUT_GROWTH, _duv_cut_path, _duv_policy_cut,
    _DUV_SERVICE_DECAY_PCT, _DUV_WAFER_SHARE_PCT,
)
from tracker.models.china import (
    _CC_CHANNELS, _cc_cn_channels, _cc_country_frontier, _cc_country_pace_check,
    _CC_DIFF_ABSORB_YRS,
    _cc_frontier_eci_slope, _cc_frontier_grade_algo, _cc_iso_compute_rate, _cc_pooled_decomp,
    _cc_rate_calibration, _cc_us_compute_band, _pc_cn_installed, _pc_lead_band_at,
    _pc_us_installed,
)
from tracker.models.rsi_evidence import (
    _PC_RSI_SURVEY_TARGET_X, _rsi_code_dt_ci, _rsi_code_fit, _RSI_DEFAULTS, _rsi_dir_dt_ci,
    _rsi_dir_fit, _rsi_dir_start, _rsi_dt_ci, _rsi_experiment_draws, _rsi_fit, _rsi_log_gain,
    _rsi_survey_dt_ci, _rsi_survey_fit,
)
from tracker.models.takeoff import _PC_FREEZE, _PC_HOLD, _PC_RESEARCH, _tk_path_at, _tk_seed, _tk_staff_al5_note, _tk_ultra_eci


def _pc_rsi_al5_eta(rows, target_pct=_RSI_AL5_TARGET, lag_days=None, n=None,
                    samples=False, slow_days=None, floor_days=None):
    """(early, median, late) dates for the AL5 share to reach `target_pct`.

    AL5 is the AL4 curve shifted, so this is the AL4 sampler's own draw plus a
    sampled lag — the two cards cannot disagree about the rung they share.
    Returns None if AL4's fitted slope is flat or the ladder will not fit.
    """
    n = n or N_SAMPLES
    base = _pc_rsi_auto_eta(rows, target_pct, n=n, samples=True)
    if base is None:
        return None
    anchor, days_to = base
    if lag_days is None:
        lag = _rsi_al5_lag(rows)
        if lag is None:
            return None
        lag_days, slow_days, floor_days = lag['lag'], lag['slow'], lag['floor']
    days_to = days_to + _rsi_al5_tau_draws(float(lag_days), n, slow_days, floor_days)
    return _pc_eta_out(anchor, np.maximum(days_to, 0.0), samples)


def _pc_rsi_horizon_eta(rows, target_hrs=_RSI_HORIZON_TARGET_HRS, n=None,
                        samples=False):
    """Dates OpenAI's internal 50% horizon reaches `target_hrs`, off the
    section's own draws."""
    draws = _rsi_horizon_draws(rows, n=n)
    if draws is None:
        return None
    starts, slopes = draws
    days = np.maximum((np.log(target_hrs * 60) - starts) / slopes, 0.0)
    return _pc_eta_out(rows[-1]['date'], days, samples)


def _pc_condition_setting(notyet=None, unseen_pct=None):
    """The milestone machinery's `condition`: False with the reality check off,
    else the likelihood a crossing already made is still unseen (0.0 is the
    hard cut at today)."""
    ss = st.session_state
    notyet = ss.get("rsi_notyet", _RSI_DEFAULTS["rsi_notyet"]) if notyet is None else notyet
    if not notyet:
        return False
    pct = ss.get("rsi_unseen_pct", _RSI_DEFAULTS["rsi_unseen_pct"]) \
        if unseen_pct is None else unseen_pct
    return round(float(pct) / 100, 4)


def _pc_rsi_experiment_eta(rows, target_x=_RSI_EXPERIMENT_TARGET,
                           n=None, samples=False):
    draws = _rsi_experiment_draws(rows, n=n)
    if draws is None:
        return None
    starts, slopes = draws
    days = np.maximum((np.log(target_x) - starts) / slopes, 0.0)
    return _pc_eta_out(rows[-1]['date'], days, samples)


# ══════════════════════════════════════════════════════════════════════════
# Pacing — when does each entity first command a threshold-scale run?
# ══════════════════════════════════════════════════════════════════════════

# The bar a pause agreement (or an observer) might care about, in total 8-bit
# ops of one training job. For scale: GPT-5 ≈ 2e25, Mythos ≈ 1e27.
# The race's bar is normally the US's own largest run at the pause; this is
# only the floor for a catalogue with no US capacity to read.
_PC_FALLBACK_THRESHOLD = 1e28
_PC_RUN_OPTIONS = {"6-month run": "train_flop_6mo", "2-month run": "train_flop"}

_PC_TABLE_N_YEARS = 3   # at most this many P(crossed by EOY …) columns


def _pc_table_years(end_year, today):
    """The P(crossed by EOY …) columns: each year-end from next year through
    *Project through*, at most `_PC_TABLE_N_YEARS`."""
    first = today.year + 1
    return tuple(range(first, min(end_year, first + _PC_TABLE_N_YEARS - 1) + 1)) \
        or (end_year,)


# The Pacing tab adds a third attribution: entities are countries, with China
# listed twice (mainland alone, and with Chinese labs' sites abroad).
_PC_PARTY_OPTIONS = dict(_DC_PARTY_OPTIONS, Country='country')

# Several milestones are dated off *released, publicly benchmarked* models
# — METR horizons, RLI scores, the detour study. The rest are internal
# evaluations, and Anthropic reports them for models it has not shipped. So
# when the tab's *Date points at* is anything but "Model release", the
# released ones come back by the US trained-to-release lag to sit on the same
# clock as everything else on the page. Sampled over this fraction of the lag
# rather than fixed, so the spread lands in the CI.
_PC_REPORT_LAG_SPREAD = (0.7, 1.3)
_PC_TIMING_RELEASE = "Model release"


def _pc_report_lag_days(us_lag=None):
    """(low, high) days a release-dated milestone is pulled back."""
    lag = _SHIP_LAG_DEFAULTS["us_ship_lag"] if us_lag is None else us_lag
    return tuple(lag * f for f in _PC_REPORT_LAG_SPREAD)


def _pc_report_lag(days_to, release_dated, timing_label, n=None, us_lag=None):
    """Pull a release-dated milestone back onto the run-finished clock."""
    if not release_dated or timing_label == _PC_TIMING_RELEASE:
        return days_to
    lo, hi = _pc_report_lag_days(us_lag)
    return days_to - np.random.uniform(lo, hi, n or len(days_to))


def _pc_ramp_for(timing_label, ramp_days, us_lag=None):
    """The near-term discount window actually applied.

    On the release clock a crossing t days out must already have finished
    training ~a report lag earlier, so an active window extends by the lag's
    lower bound. A window set to 0 stays 0 — off is off.
    """
    if ramp_days > 0 and timing_label == _PC_TIMING_RELEASE:
        return ramp_days + _pc_report_lag_days(us_lag)[0]
    return ramp_days


# The tentative RSI blend. Each milestone is one operationalization of "the
# recursive-self-improvement threshold"; the weight is how much credence it
# gets, and the result is the *mixture* of their date distributions, not an
# average of their medians. Keyed by slug because the card labels are built
# from the target constants.
_PC_RSI_WEIGHTS = {
    # Equal credence across the eleven research cards. AL5 is a card only
    # (`_PC_RSI_CARD_ONLY`), outside the blend.
    "metr_p50": 10.0,
    "metr_p80": 10.0,
    "rli_90": 10.0,
    "cobench_85": 10.0,
    "staff_10x": 10.0,
    "code_30x": 10.0,
    "experiments_10x": 10.0,
    "oai_horizon_40h": 10.0,
    "rdauto_90": 10.0,
    "nextstep_90": 10.0,
    "oai_code_30x": 10.0,
}
_PC_RSI_W_KEY = "pc_rsiw_"        # session-state prefix, one float per slug

# Cards shown in the milestone row but left out of the RSI projection, its
# weights table and editor, and Takeoff's coding blend: AL5 dates full R&D
# autonomy itself, not a candidate definition of the threshold, and TasteVal's
# experiment prediction is a research skill, not coding.
_PC_RSI_CARD_ONLY = ("al5_90", "tasteval_predict_90")


def _pc_blend_parts(components):
    """The milestone components the RSI projection mixes."""
    return [c for c in components if c[0] not in _PC_RSI_CARD_ONLY]


# Milestone cards wider than this truncate their labels mid-word.
_PC_CARDS_PER_ROW = 4

_PC_WIN_MAX = 10  # phases the plan builder offers

# What R&D compute is used for, in `takeoff.COMPUTE_USES` order: the key
# suffix of each use's kept-share setting and its name on the page.
_PC_USES = {"train": "training", "exp": "experiments", "agents": "AI researchers"}

# Percent of its baseline compute a use keeps; over 100 is compute moved in.
# A reallocating phase opens on half of training's compute moved to experiments,
# at the experiments multiple that leaves the total unchanged at Takeoff's split.
_PC_REALLOC_EXP = round(100 * (1 + 0.5 * takeoff.DEFAULTS["training_share"]
                               / takeoff.DEFAULTS["experiment_share"]))
_PC_USE_OPTIONS = sorted({10, 17, 25, 33, 50, 67, 75, 100, 125, 150, 200, 300, _PC_REALLOC_EXP})

# A phase's ban on runaway RSI: the least human review, in months, each
# capability gain waits for before research builds on it (a successor
# model's validation and each batch of fast improvements); 0 is no ban.
# Half a month is Anthropic's voluntary 14 days; 2-3 months Amodei's proposed
# 60-90 day speed limit. Floats, so a URL's 0.5 survives `_coerce_url_value`.
_PC_BAN_OPTIONS = [0.5, 1.0, 2.0, 3.0, 6.0]

# An *Internal deployment lag* phase: months a new model waits after
# training before AI R&D may use it (Larsen's AF1 deck asks 6-9).
_PC_LAG_OPTIONS = [3.0, 6.0, 9.0, 12.0]

# A *Ban AI in AI R&D* phase: 0 bans all AI from AI research, else the
# highest ECI a model doing it may have.
_PC_AI_OPTIONS = [0, 150, 160, 170, 180, 190, 200, 220]

# A *Cap capability* phase: the highest ECI a US model may be trained to.
# OpenAI's next perplexity window (0.68-0.70, Pachocki, Nov 22 2026) is about
# ECI 180-182 at 2026's exchange rate (`openai_perplexity.csv`).
# 0 is today's trained frontier, whatever its score.
_PC_CAP_OPTIONS = [0, 180, 185, 190, 200, 210, 225, 250]

# How a cap ends: 0 lifts it at once, else it rises from the phase's end at
# that multiple of today's ECI pace.
_PC_LIFT_OPTIONS = [0, 2, 1]

# A *Cut US R&D compute* phase divides every use's compute by this.
_PC_CUT_OPTIONS = [2, 3, 6, 10, 12, 30]

# A *Cap R&D share* phase holds R&D (training, experiments, AI researchers) to
# `share`% of a lab's total compute, R&D being `rdshare`% of it today, so every
# use keeps share/rdshare and a cap at or above today's share does nothing.
# 66% is pacing-ai.com's "today" (Dean & Larsen, Nov 2026, unsourced; their
# example disclosure says 64%, their FAQ ~75% for Anthropic; Epoch put OpenAI
# near 50% in 2025). Percent bounds of the two number inputs:
_PC_SHARE_RANGE = (0.1, 100.0)

# What a phase does, {kind: its button and row name}: each kind's row shows
# only its own setting(s) and dates, and `_pc_phase_effect` reads only those.
_PC_PHASE_KINDS = {"freeze": "Freeze compute buildup", "hold": "Freeze training compute",
                   "cut": "Cut R&D compute",
                   "share": "Cap R&D share of compute", "realloc": "Reallocate compute",
                   "research": "Pause algorithmic research",
                   "noai": "Ban AI in AI R&D", "ban": "Ban runaway RSI",
                   "lag": "Internal deployment lag",
                   "cap": "Cap capability", "pace": "Slow everything"}

# The plan builder's columns: the three things a pause can stop, then the
# levers that stop none of them alone. Every kind sits in one.
_PC_PHASE_GROUPS = {
    "Compute buildup": ("freeze", "hold", "cut", "share", "realloc"),
    "Algorithmic research": ("research",),
    "Internal use of AI": ("noai", "ban", "lag"),
    "Training and overall pace": ("cap", "pace"),
}

# Months the time-bought sweep moves the whole plan by, 0 being the plan as set.
_PC_TB_SHIFTS = tuple(range(-12, 19, 3))

_PC_TB_VIEWS = ("Over time", "By start date: chance", "By start date: time bought")

_PC_TB_COLORS = {"automated coder": "#E8871E", "RSI": "#7B3FA0",
                 "ultraintelligence": "#C0392B"}

_PC_PHASE_FIELDS = ("kind", "pace", "cut", "share", "rdshare", "start", "end", *_PC_USES,
                    "ban", "ai", "capeci", "lift", "lag")
_PC_RESET_KEYS = ["pc_run", "pc_pool", "pc_party", "pc_tb_date", "pc_tb_view",
                  "pc_timing", "pc_end_year", "pc_stop_dist",
                  "pc_cut_remote", "pc_withhold", "pc_dom_slow", "pc_duv_ban",
                  "pc_internal",
                  "pc_cut_smuggling", "pc_cut_legal", "pc_dist_cut",
                  "pc_legal_growth", "pc_smug_growth",
                  "pc_duv_service", "pc_duv_decay", "pc_duv_wafer",
                  "pc_duv_growth",
                  "pc_dist_when", "pc_remote_when", "pc_smug_when",
                  "pc_legal_when", "pc_hbm", "pc_hbm_when", "pc_payoff",
                  "pc_cn_run",
                  "pc_leak_cut", "pc_leak_when", "pc_leak_absorb",
                  "pc_sec_sched", "pc_sec_when", "pc_sec_sprint",
                  "pc_sec_halve", "pc_sec_on",
                  "pc_vendor_cut", "pc_vendor_share", "pc_vendor_when",
                  "pc_vendor_replace",
                  "pc_theft_when", "pc_theft_share",
                  "pc_theft_realloc", "pc_theft_weights", "pc_wt_when",
                  "pc_wt_mode",
                  "pc_win_n"] + \
                 [f"pc_win{i}_{f}" for i in range(1, _PC_WIN_MAX + 1)
                  for f in _PC_PHASE_FIELDS] + \
                 [_PC_RSI_W_KEY + s for s in _PC_RSI_WEIGHTS]
_PC_WHEN_NOW = "Now"          # first option of the pause-scenario date sliders
_PC_CN_RUN_MAX = 12           # months: longest Chinese catch-up training run
_PC_DOM_SLOW_MAX = 90         # percent: hardest slowdown of China's own buildout

# Share of the harvested data a distillation cut stops. The capability
# distilled falls ~_PC_DIST_PER_OOM per 10x less data (IFP, 20-35%), so a
# 90% cut keeps ~75% of the channel and only a total cut stops it.
_PC_DIST_CUT_OPTIONS = [50, 90, 95, 99, 100]

# Share of China's domestic AI chip output that controls on smuggled foreign
# HBM remove: IFP's estimate through end-2027, held after it.
_PC_HBM_CUT = 0.09

# What 10x training compute is worth in the catch-up: our frontier-grade fit
# (`_cc_frontier_grade_algo`), IFP's lead model (10.8 months of US progress
# per 10x before distillation, Fist, Adamson & Pilz 2026), or their mean.
# Every channel is rescaled to China's observed slope, so this moves what
# the chip levers buy, not the no-lever crossing.
_PC_IFP_MO_PER_OOM = 10.8
_PC_PAYOFF_OPTIONS = {"Average of the two": "average", "Our fit": "fit",
                      "IFP's": "ifp"}


def _pc_payoff_fit(cc_rows):
    """(a_partial, b_time, US ECI/yr since 2024): the frontier-grade pair
    (pooled fallback), as in _cc_us_vs_china, and the US slope that converts
    IFP's months into ECI."""
    a_partial, b_algo = _cc_pooled_decomp(cc_rows)
    fgm = _cc_frontier_grade_algo(
        cc_rows, load_eci_frontier(mtime=_eci_mtime(), full_window=True))
    if fgm:
        a_partial, b_algo = fgm['a_partial'], fgm['b_time']
    us_fr = _cc_country_frontier(load_eci_frontier(mtime=_eci_mtime()),
                                 'United States of America')
    return a_partial, b_algo, (_cc_frontier_eci_slope(us_fr, datetime(2024, 1, 1))
                               or 15.0)


def _pc_compute_payoff(fit, us_eci_per_yr, choice):
    """ECI per 10x training compute for the Pacing catch-up."""
    ifp = _PC_IFP_MO_PER_OOM * us_eci_per_yr / 12.0
    return {"fit": fit, "ifp": ifp, "average": 0.5 * (fit + ifp)}[choice]


_PC_DIST_PER_OOM = 0.25
_PC_DIST_PER_OOM_RANGE = (0.20, 0.35)


def _pc_dist_keep(cut_pct, per_oom=_PC_DIST_PER_OOM):
    """Share of the distillation channel left when `cut_pct`% of the
    harvested data is stopped."""
    if cut_pct >= 100:
        return 0.0
    return max(0.0, 1.0 - per_oom * float(np.log10(100.0 / (100.0 - cut_pct))))


# Defenses that tighten over time: from their start a sprint removes
# `pc_sec_sprint`% of a channel over _PC_SEC_SPRINT_YRS, then what is left
# halves every `pc_sec_halve` years.
_PC_SEC_SPRINT_YRS = 0.5
_PC_SEC_ON_OPTIONS = ["Distillation and US software", "Distillation only",
                      "US software only"]

# A thief with the US's software no longer runs its own experiments on the
# stolen compartments, so it moves that compute into training: Takeoff's
# 40% training share puts all of it at 2.5x the training compute.
_PC_THEFT_REALLOC = 2.5
_PC_WT_MODES = ["Once", "Ongoing"]


def _pc_sec_keep(t, start, sprint, halve):
    """Share of a channel the defense schedule leaves at year `t`: 1 before
    `start`, falling linearly by `sprint` over the sprint, then halving every
    `halve` years (inf: never)."""
    t = np.asarray(t, dtype=float)
    ramp = np.clip((t - start) / _PC_SEC_SPRINT_YRS, 0.0, 1.0)
    after = np.maximum(t - start - _PC_SEC_SPRINT_YRS, 0.0)
    return (1.0 - sprint * ramp) * 0.5 ** (after / halve)


# Stopping US data vendors' sales to Chinese labs (expert data, rubrics, RL
# environments): a judged share of the leak, unmeasured (CHINA_COMPUTE_JUDGMENTS.md
# §15), that China's own vendors replace over `pc_vendor_replace` years.
_PC_VENDOR_SHARE = 25
_PC_VENDOR_REPLACE_YRS = 1.5


def _pc_vendor_keep(t, start, share, replace):
    """Share of the leak a vendor cutoff leaves for ideas leaving the US at year `t`: 1
    before `start`, then 1 - `share`, recovering linearly to 1 over `replace` years
    as China's own vendors replace the US ones."""
    t = np.asarray(t, dtype=float)
    gone = np.clip(1.0 - (t - start) / max(float(replace), 1e-9), 0.0, 1.0)
    return np.where(t >= start, 1.0 - share * gone, 1.0)


def _pc_dist_cut_label(cut_pct):
    """'99% · keeps 50% (30–60%)': the kept share over IFP's range."""
    if cut_pct >= 100:
        return f"{cut_pct}% \u00b7 keeps 0%"
    lo, hi = (_pc_dist_keep(cut_pct, r) for r in _PC_DIST_PER_OOM_RANGE[::-1])
    return (f"{cut_pct}% \u00b7 keeps {_pc_dist_keep(cut_pct):.0%} "
            f"({lo * 100:.0f}\u2013{hi:.0%})")


# Phase dates are months from today — integers, so a bookmarked URL can never
# carry a label that has gone stale (as the scenario cut-off sliders can).
_PC_PAUSE_LAST_YM = (2035, 12)    # the latest date the pacing sliders offer
_PC_PAUSE_MO_MAX = ((_PC_PAUSE_LAST_YM[0] - datetime.now().year) * 12
                    + _PC_PAUSE_LAST_YM[1] - datetime.now().month)
_PC_PAUSE_DEFAULT_YM = (2027, 7)  # where presets and new phases start

# A phase's US pace: the share of its ECI growth the US keeps, 100 (no
# pacing) down to 0 (a pause).
_PC_PACE_OPTIONS = list(range(100, -1, -5))


def _pc_cut_equivalent(base, cut, start):
    """The pacing plan nearest an R&D compute cut: (pace %, months) such that
    pacing the uncut US (`base`, `_pc_takeoff_us`) at that pace for that long
    from `start` (years), then not at all, best tracks the cut run's median
    ECI, least squares on the uncut run's clock up to ultraintelligence; None
    when the cut run has under three months to fit."""
    m0 = np.maximum.accumulate(np.median(base["paths"], axis=0))
    m1 = np.median(cut["paths"], axis=0)
    years = base["years"][:len(m1)]          # a cut run may stop sooner
    ok = (years >= start) & (m1 <= min(m0[-1], base["ultra"]))
    if ok.sum() < 3:
        return None
    t = years[ok]
    clock = np.minimum(np.interp(m1[ok], m0, base["years"]), t)   # the uncut date at that ECI
    best = None
    for pace in _PC_PACE_OPTIONS[1:]:
        for months in range(1, 121):
            end = start + months / 12
            fit = np.where(t < end, start + pace / 100 * (t - start),
                           t - (1 - pace / 100) * months / 12)
            err = float(np.sum((fit - clock) ** 2))
            if best is None or err < best[0]:
                best = (err, pace, months)
    return best[1], best[2]


def _pc_uses_label(kept):
    """A compute change's label on the chart: "R&D compute ÷2" for every use
    alike, else each use that changes ("training 50%, experiments 150%")."""
    if kept == _PC_HOLD:
        return "training compute frozen"
    if kept == _PC_FREEZE:
        return "compute buildup frozen"
    if kept == _PC_RESEARCH:
        return "research paused"
    if len(set(kept)) == 1:
        n = round(1 / kept[0])   # 17% and 33% read as ÷6 and ÷3
        return (f"R&D compute ÷{n if abs(n * kept[0] - 1) < 0.05 else round(1 / kept[0], 1):g}"
                if kept[0] < 1
                else f"R&D compute ×{kept[0]:g}")
    return ", ".join(f"{name} {k:.0%}" for name, k in zip(_PC_USES.values(), kept)
                     if k != 1)


def _pc_cut_spans(today):
    """Every span the plan changes US R&D compute over, [(start date, end
    date, kept share per use)]: each phase that moves compute."""
    return [(a, b, uses) for a, b, _, uses, _ in _pc_plan_phases(today)
            if any(u != 1 for u in uses)]


def _pc_buildup_clock(today):
    """Years of US compute buildup made by `t` years from today under the
    plan's *Freeze compute buildup* phases (`_pc_paced_clock` at pace 0
    inside each), so a frozen year is a year behind for good; None without
    one. Installed compute and cluster capacity read at this clock."""
    wins = [((a - today).days / 365.25, (b - today).days / 365.25, 0.0)
            for a, b, kept in _pc_cut_spans(today) if kept == _PC_FREEZE]
    if not wins:
        return None
    t0 = min(w[0] for w in wins)
    return lambda t: _pc_paced_clock(np.asarray(t, dtype=float), t0, 1.0, wins)


def _pc_warp_traj(traj, grid, today, clock):
    """Projected paths `traj` (draws x `grid` dates) read at `clock`'s time
    instead of the calendar's, linear between grid points."""
    g = np.array([(d - today).days / 365.25 for d in grid])
    pos = np.interp(clock(g), g, np.arange(len(g), dtype=float))
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(g) - 1)
    f = pos - lo
    return traj[:, lo] * (1 - f) + traj[:, hi] * f


def _pc_cut_schedule(today, day):
    """`_pc_cut_spans` as `_tk_cut_path` takes them, a schedule by use in
    years from `day`; None when the plan leaves compute alone."""
    def yrs(d):
        return max((d - day).days, 0) / 365.25
    spans = _pc_cut_spans(today)
    return tuple((yrs(a), yrs(b), kept) for a, b, kept in spans) or None


def _pc_phase(today, kind, start, end=None, **v):
    """One phase as {field: value} over `_PC_PHASE_FIELDS`, `start` and `end`
    in months from `_PC_PAUSE_DEFAULT_YM` (no end: the last month on offer,
    which reads as for good); unnamed settings at their defaults."""
    t0 = _pc_pause_default_mo(today)
    return {"kind": kind, "pace": v.get("pace", 50), "cut": v.get("cut", 2),
            "share": v.get("share", 25.0), "rdshare": v.get("rdshare", 66.0),
            "start": min(t0 + start, _PC_PAUSE_MO_MAX),
            "end": _PC_PAUSE_MO_MAX if end is None else min(t0 + end, _PC_PAUSE_MO_MAX),
            **{u: v.get(u, 100) for u in _PC_USES}, "ban": v.get("ban", 1),
            "ai": v.get("ai", 0), "capeci": v.get("capeci", 185), "lift": v.get("lift", 0),
            "lag": v.get("lag", 6.0)}


def _pc_plan_presets(today):
    """The plan builder's presets, {name: the phases it adds}; *Clear plan*
    adds none. Each pauses one thing, or all three, for two years from now,
    so they compare (`_PC_PRESET_HELP`)."""
    t0 = _pc_pause_default_mo(today)

    def now(kind, **v):
        return _pc_phase(today, kind, -t0, 24 - t0, **v)
    return {
        "Clear plan": (),
        "Compute buildup, 2 years": (now("freeze"),),
        "Algorithmic research, 2 years": (now("research"),),
        "Internal AI use, 2 years": (now("noai"),),
        "All three, 2 years": (now("freeze"), now("research"), now("noai")),
        "Training past today's frontier, 2 years": (now("cap", capeci=0),),
        "Full stop, 2 years": (now("pace", pace=0),),
    }


# What each kind of pause preset stands for, on its button.
_PC_PRESET_HELP = {
    "Compute buildup, 2 years": (
        "No new US chips or data centers for two years: every use's compute holds "
        "at today's level, then grows again from there, two years behind. "
        "Research and training go on with the compute already built. A freeze, "
        "not a shutdown: today's clusters keep running."),
    "Algorithmic research, 2 years": (
        "No new algorithmic progress for two years, by people or AI: compute "
        "keeps growing and labs keep training bigger models on the algorithms "
        "they have."),
    "Internal AI use, 2 years": (
        "No AI used inside the labs to do AI research for two years: people do "
        "every hour. Models still train, and research and compute go on."),
    "All three, 2 years": (
        "Compute buildup, algorithmic research and internal AI use all paused "
        "for two years. Training goes on, on today's compute and algorithms, so "
        "this is not a treaty that also caps training; add *Cap capability* "
        "for that."),
    "Training past today's frontier, 2 years": (
        "No US model trained past today's frontier; research, chip buying and "
        "AI use go on. What most pause proposals ask for: FLI's 2023 letter, "
        "PauseAI, responsible scaling policies and OpenAI's proposed perplexity "
        "limits. The cap lifts at once; set *How it lifts* to end it gradually."),
    "Full stop, 2 years": (
        "The US's whole effort waits and picks up where it left off, so every "
        "date moves by the full two years: the upper bound on what a pause buys."),
}


def _pc_apply_preset(phases):
    """A preset button: its phases join the end of the list, each with its
    own X; *Clear plan* (no phases) empties it."""
    if not phases:
        st.session_state["pc_win_n"] = 0
        return
    n = st.session_state.get("pc_win_n", 0)
    for i, ph in enumerate(phases[:_PC_WIN_MAX - n], n + 1):
        st.session_state.update({f"pc_win{i}_{f}": v for f, v in ph.items()})
        st.session_state["pc_win_n"] = i


def _pc_compute_total(kept):
    """US R&D compute in use under `kept` (share each use keeps, `_PC_USES`
    order) against no plan, at the Takeoff tab's split between the uses."""
    train, exp = (st.session_state.get(f"tk_{k}", takeoff.DEFAULTS[k]) / 100.0
                  for k in ("training_share", "experiment_share"))
    return kept[0] * train + kept[1] * exp + kept[2] * (1 - train - exp)


def _pc_first_phase_mo():
    """Months from today to the earliest phase's start (phases that end on
    or before their start left out, as `_pc_plan_phases`); 0 with none."""
    spans = [[st.session_state.get(f"pc_win{i}_{f}", _PC_DEFAULTS[f"pc_win{i}_{f}"])
              for f in ("start", "end")]
             for i in range(1, int(st.session_state.get("pc_win_n", 0) or 0) + 1)]
    return min((a for a, b in spans if b > a), default=0)


_PC_PHASE_HELP = {
    "freeze": "No new chips or data centers: every use's compute holds at its "
              "level when the phase starts, and when it ends grows from there, "
              "never making up the time lost. Research and training go on with "
              "the compute already built.",
    "hold": "Training runs may not use more compute than when the phase starts; "
            "experiments and AI researchers keep growing.",
    "cut": "US labs put this many times less compute into AI research, every "
           "use alike. The compute still exists, so when the phase ends it "
           "comes back at the level it would have had.",
    "share": "Labs may spend at most this share of their total compute on AI "
             "R&D (training, experiments and AI researchers), the cap on "
             "pacing-ai.com. *R&D share today* is what they spend now: 66% is "
             "that page's estimate (unsourced; its FAQ puts Anthropic near 75%, "
             "and Epoch put OpenAI near 50% in 2025). Every use keeps cap / "
             "today's share of its compute, so a cap at or above today's share "
             "does nothing; total compute keeps growing, and the cap with it.",
    "realloc": "Each use keeps this share of its compute: under 100% takes "
               "compute away, over 100% moves compute in. Training sets how "
               "large each model is; experiments and AI researchers drive research.",
    "research": "No new algorithmic progress, by people or AI: compute keeps "
                "growing and labs keep training bigger models on the algorithms "
                "they have. When it ends, research resumes from where it stopped.",
    "lag": "A new model may not be used in AI R&D until this long after its "
           "training ends; labs keep training on schedule. Research gets the "
           "help of the model it is allowed to use, so the newest model's "
           "capability (and every milestone, read on it) runs ahead of the "
           "help. Larsen's AF1 deck asks 6-9 months.",
    "noai": "US labs may not use AI, or AI above an ECI level, to do AI "
            "research: research gets only the help an allowed model gives "
            "(none under *All AI*). Models still train.",
    "ban": "Labs may use AI in research but not let it run on its own: each "
           "gain in capability waits for this much human review. One month is "
           "today's validation, so 2 weeks (Anthropic's voluntary 14 days) binds "
           "only once AI verification gets faster than that.",
    "cap": "No US model may be trained past an ECI level (OpenAI's proposed "
           "perplexity limit; its next window is about ECI 180-182). Research "
           "and compute go on, so when the cap lifts the next model jumps to "
           "where research has got, unless *How it lifts* raises it gradually. "
           "China is not capped.",
    "pace": "Runs the whole US effort at a share of its own speed: research, "
            "compute buildup and training together. 0% is a full stop.",
}


def _pc_phase_kind(i):
    """Phase `i`'s kind, `pace` for one a link left unknown."""
    kind = st.session_state.get(f"pc_win{i}_kind", "pace")
    return kind if kind in _PC_PHASE_KINDS else "pace"


def _pc_clamp_end(end):
    """A phase's end, a link's past the last month on offer read as that
    month, "no end": the last month counts down from today, so a shared
    link's "no end" would otherwise outlive the option and reset."""
    return min(end, _PC_PAUSE_MO_MAX) if isinstance(end, (int, float)) else end


def _pc_phase_effect(i):
    """Phase `i` as (start month, end month, pace 0–1, kept share of compute
    per use in `_PC_USES` order, review months or 0), reading only its
    kind's settings, so a field another kind would use does nothing."""
    def get(f):
        return st.session_state.get(f"pc_win{i}_{f}", _PC_DEFAULTS[f"pc_win{i}_{f}"])
    kind = _pc_phase_kind(i)
    return (get("start"), _pc_clamp_end(get("end")),
            get("pace") / 100.0 if kind == "pace" else 1.0,
            tuple(get(u) / 100.0 for u in _PC_USES) if kind == "realloc"
            else (1.0 / get("cut"),) * 3 if kind == "cut"
            else (_pc_share_kept(get("share"), get("rdshare")),) * 3 if kind == "share"
            else _PC_HOLD if kind == "hold" else _PC_FREEZE if kind == "freeze"
            else _PC_RESEARCH if kind == "research" else (1.0, 1.0, 1.0),
            get("ban") if kind == "ban" else 0)


def _pc_share_kept(share, rdshare):
    """The share of its compute each R&D use keeps under a cap at `share`%
    of total compute, R&D being `rdshare`% of it today."""
    return min(1.0, share / rdshare) if rdshare > 0 else 1.0


def _pc_add_phase(kind):
    """A kind's button: one more row of that kind, at its defaults; a cut
    or a ban has no end, as those levers last until someone lifts them, a
    freeze or research pause runs two years, and a cap opens now for two."""
    n = min(st.session_state.get("pc_win_n", 0) + 1, _PC_WIN_MAX)
    st.session_state["pc_win_n"] = n
    for f in _PC_PHASE_FIELDS:
        st.session_state[f"pc_win{n}_{f}"] = _PC_DEFAULTS[f"pc_win{n}_{f}"]
    st.session_state[f"pc_win{n}_kind"] = kind
    if kind in ("cut", "share", "ban", "lag", "noai", "hold"):
        st.session_state[f"pc_win{n}_end"] = _PC_PAUSE_MO_MAX
    elif kind in ("freeze", "research"):
        st.session_state[f"pc_win{n}_end"] = min(
            st.session_state[f"pc_win{n}_start"] + 24, _PC_PAUSE_MO_MAX)
    elif kind == "cap":
        # A cap is a level, which the US passes before the usual start: it
        # opens now, for two years.
        st.session_state[f"pc_win{n}_start"], st.session_state[f"pc_win{n}_end"] = 0, 24


def _pc_remove_phase(i):
    """A phase row's X: the phases after `i` move up one, the last goes."""
    n = st.session_state.get("pc_win_n", 0)
    for j in range(i, n):
        for f in _PC_PHASE_FIELDS:
            st.session_state[f"pc_win{j}_{f}"] = st.session_state.get(
                f"pc_win{j + 1}_{f}", _PC_DEFAULTS[f"pc_win{j + 1}_{f}"])
    for f in _PC_PHASE_FIELDS:
        st.session_state.pop(f"pc_win{n}_{f}", None)
    st.session_state["pc_win_n"] = max(n - 1, 0)


def _pc_pace_label(p):
    return ("100% · no pacing" if p == 100 else "0% · pause" if p == 0
            else f"{p}%")


def _pc_pause_default_mo(today=None):
    """Months from today to `_PC_PAUSE_DEFAULT_YM`, clamped to the slider."""
    t = today or datetime.now()
    m = ((_PC_PAUSE_DEFAULT_YM[0] - t.year) * 12
         + _PC_PAUSE_DEFAULT_YM[1] - t.month)
    return min(max(m, 0), _PC_PAUSE_MO_MAX)


_PC_DEFAULTS = {"pc_run": "2-month run",
                "pc_pool": "Nearby + announced fabric",
                "pc_party": "Tenant (who trains there)",
                "pc_timing": "Training run finished",
                "pc_end_year": _PC_HORIZON.year,
                "pc_stop_dist": False, "pc_cut_remote": 0,
                "pc_withhold": False, "pc_dom_slow": 0, "pc_duv_ban": False,
                "pc_internal": True,
                "pc_cut_smuggling": 0, "pc_cut_legal": 0,
                "pc_legal_growth": round(100 * _CN_SRC_LEGAL_COUNT_GROWTH),
                "pc_smug_growth": round(100 * _CN_SRC_SMUGGLED_COUNT_GROWTH),
                "pc_dist_cut": 95,
                "pc_duv_service": False,
                "pc_duv_decay": _DUV_SERVICE_DECAY_PCT,
                "pc_duv_wafer": _DUV_WAFER_SHARE_PCT,
                "pc_duv_growth": _DUV_CN_OUTPUT_GROWTH,
                "pc_dist_when": _PC_WHEN_NOW,
                "pc_remote_when": _PC_WHEN_NOW,
                "pc_smug_when": _PC_WHEN_NOW, "pc_legal_when": _PC_WHEN_NOW,
                "pc_hbm": False, "pc_hbm_when": _PC_WHEN_NOW,
                "pc_payoff": "Average of the two",
                "pc_cn_run": 2, "pc_leak_cut": 0,
                "pc_leak_when": _PC_WHEN_NOW,
                "pc_leak_absorb": _CC_DIFF_ABSORB_YRS,
                "pc_sec_sched": False, "pc_sec_when": _PC_WHEN_NOW,
                "pc_sec_sprint": 50, "pc_sec_halve": 1.0,
                "pc_sec_on": "Distillation and US software",
                "pc_vendor_cut": False, "pc_vendor_share": _PC_VENDOR_SHARE,
                "pc_vendor_when": _PC_WHEN_NOW,
                "pc_vendor_replace": _PC_VENDOR_REPLACE_YRS,
                "pc_theft_when": _PC_WHEN_NOW, "pc_theft_share": 0,
                "pc_theft_realloc": _PC_THEFT_REALLOC,
                "pc_theft_weights": False, "pc_wt_when": _PC_WHEN_NOW,
                "pc_wt_mode": "Once",
                "pc_win_n": 0,
                "pc_tb_date": "Mar 2029", "pc_tb_view": _PC_TB_VIEWS[0],
                # Each phase opens on the year after the one before it.
                **{k: v for i in range(1, _PC_WIN_MAX + 1) for k, v in (
                    (f"pc_win{i}_kind", "pace"), (f"pc_win{i}_pace", 50),
                    (f"pc_win{i}_cut", 2), (f"pc_win{i}_share", 25.0),
                    (f"pc_win{i}_rdshare", 66.0),
                    (f"pc_win{i}_start", min(_pc_pause_default_mo() + 12 * (i - 1),
                                             _PC_PAUSE_MO_MAX - 1)),
                    (f"pc_win{i}_end", min(_pc_pause_default_mo() + 12 * i,
                                           _PC_PAUSE_MO_MAX)),
                    # Reallocating opens on training compute moved to experiments.
                    (f"pc_win{i}_train", 50), (f"pc_win{i}_exp", _PC_REALLOC_EXP),
                    (f"pc_win{i}_agents", 100), (f"pc_win{i}_ban", 1.0),
                    (f"pc_win{i}_ai", 0), (f"pc_win{i}_capeci", 185),
                    (f"pc_win{i}_lift", 0), (f"pc_win{i}_lag", 6.0))},
                **{_PC_RSI_W_KEY + s: w for s, w in _PC_RSI_WEIGHTS.items()}}
_PC_END_YEARS = list(range(2027, 2036))


def _pc_internal_pts(names=False):
    """Anthropic's internal models as (first internal use, ECI[, name]) when
    Pacing's *Anthropic internal models* toggle is on, else none."""
    if not st.session_state.get("pc_internal", _PC_DEFAULTS["pc_internal"]):
        return []
    return [(m['date'], m['eci_score']) + ((m['display_name'],) if names else ())
            for m in _eci_internal_models("Anthropic")]


def _pc_when_options(today, end=_PC_HORIZON):
    """['Now', 'Sep 2026', …]: month labels for the cut-off date sliders.

    Month strings rather than dates so the value round-trips through the URL
    and the reset default is a constant. Built from `today`, so a stale
    bookmarked label is dropped by the caller's guard.
    """
    opts, d = [_PC_WHEN_NOW], datetime(today.year, today.month, 1)
    while True:
        d = datetime(d.year + d.month // 12, d.month % 12 + 1, 1)
        if d > end:
            return opts
        opts.append(f"{d:%b %Y}")


def _pc_cross_years(traj, grid, target):
    """Per-sample first crossing of `target` on `traj`, NaN where never.

    The same sub-step interpolation `_cc_cn_crossing_sim` does internally
    (snapping to the monthly grid swallows sub-month differences), pulled
    out so one set of sampled paths can be re-read against a second bar —
    what the Chinese-run-length comparison needs. `target` may be scalar,
    per-sample, or a per-sample path (n, len(grid)) — a moving bar.
    """
    if np.ndim(target) == 2:
        d = traj - np.asarray(target, dtype=float)
        hit = d >= 0
        ok = hit.any(axis=1)
        idx = np.argmax(hit, axis=1)
        rows = np.arange(len(traj))
        d0 = -d[rows, np.maximum(idx - 1, 0)]
        d1 = -d[rows, idx]
        frac = np.clip(d0 / np.maximum(d0 - d1, 1e-12), 0.0, 1.0)
        dt = grid[1] - grid[0] if len(grid) > 1 else 0.0
        years = grid[np.maximum(idx - 1, 0)] + frac * dt
        return np.where(ok, np.where(idx == 0, 0.0, years), np.nan)
    tgt = np.broadcast_to(np.asarray(target, dtype=float).ravel()
                          if np.ndim(target) else float(target), len(traj))
    hit = traj >= tgt[:, None]
    ok = hit.any(axis=1)
    idx = np.argmax(hit, axis=1)
    rows = np.arange(len(traj))
    prev = traj[rows, np.maximum(idx - 1, 0)]
    frac = np.clip((tgt - prev) / np.maximum(traj[rows, idx] - prev, 1e-12),
                   0.0, 1.0)
    dt = grid[1] - grid[0] if len(grid) > 1 else 0.0
    years = grid[np.maximum(idx - 1, 0)] + frac * dt
    return np.where(ok, np.where(idx == 0, 0.0, years), np.nan)


def _pc_at_years(cum, grid, years):
    """Per-sample value of a cumulative (n, len(grid)) array at `years`.

    Linear inside the step, matching `_pc_cross_years`' own interpolation, so
    a channel's contribution is read at exactly the crossing that channel
    helped produce. NaN where `years` is NaN (never crossed).
    """
    yr = np.nan_to_num(np.asarray(years, dtype=float), nan=0.0)
    dt = grid[1] - grid[0] if len(grid) > 1 else 1.0
    idx = np.clip((yr / dt).astype(int), 0, len(grid) - 2)
    rows = np.arange(len(cum))
    frac = np.clip((yr - grid[idx]) / dt, 0.0, 1.0)
    out = cum[rows, idx] + frac * (cum[rows, idx + 1] - cum[rows, idx])
    return np.where(np.isnan(years), np.nan, out)


def _pc_tri(lo, hi, n, pad=0.01):
    """Symmetric triangular draw over [lo, hi], as _cc_cn_crossing_sim does it."""
    lo, hi = min(lo, hi), max(lo, hi)
    if hi - lo < 1e-6:
        lo, hi = lo - pad, hi + pad
    return np.random.triangular(lo, 0.5 * (lo + hi), hi, n)


def _pc_when_date(label, today):
    """A `_pc_when_options` label back to a date; 'Now' (or unknown) → today."""
    if not label or label == _PC_WHEN_NOW:
        return today
    try:
        return datetime.strptime(label, "%b %Y")
    except ValueError:
        return today


def _pc_race_threshold(caps):
    """The race's bar: the US's median largest run at the pause.

    `caps` is `_pc_capacity_at`'s reading, so the race and the state-of-play
    table above it cannot describe different scales, and the pause date and
    run length move both. `_PC_FALLBACK_THRESHOLD` covers a catalogue with no
    US capacity.
    """
    return caps[_DC_CTY_US][1] if _DC_CTY_US in caps else _PC_FALLBACK_THRESHOLD


def _pc_capacity_at(rows, dcs, today, when, since=None, qs=(10, 50, 90),
                    also=None):
    """Each entity's largest training run at one date: label -> (q10, q50, q90).

    Runs the threshold race's own projection (`_pc_projection`) rather than a
    second fit, so the state-of-play numbers above the pause chart and the
    race table below it cannot quote different capacity for the same country,
    and reads the grid month containing `when`. Entities with nothing
    recorded are omitted. With `also` (a second date) it returns a pair of
    readings off the same projection, so a second date costs no extra draws.
    """
    rows = [r for r in rows if r[2]]
    if not rows or dcs is None:
        return ({}, {}) if also is not None else {}
    grid, traj = _pc_projection(rows, dcs, today, since=since,
                                horizon=max(when, today + timedelta(days=31)))

    def _read(at):
        j = max(bisect.bisect_right(grid, at) - 1, 0)
        out = {}
        for label, arr in traj.items():
            col = arr[:, j]
            col = col[np.isfinite(col)]
            if len(col):
                out[label] = tuple(float(np.percentile(col, q)) for q in qs)
        return out

    return (_read(when), _read(also)) if also is not None else _read(when)


def _pc_entity_rows(series_shown, series_all, country_of, cluster_of,
                    unattributed=frozenset(), party='tenant'):
    """The entities racing to a threshold: [(label, kind, steps, site_names)].

    For 'tenant'/'operator', the charted companies — each one's largest
    networkable group, pooled exactly as the Data Centers tab does it, hosts
    in `unattributed` marked with †. For 'country', every country instead,
    each the largest group any one company there has, on the **unfiltered**
    site list (capacity in a country counts whoever Epoch lists in the
    building) — with China listed twice: _DC_CTY_CN_ACCESS (mainland +
    Chinese labs' sites abroad) and _DC_CTY_CN_DOMESTIC (mainland alone).
    `steps` entries are (date, value, facility).
    """
    mode = 'site' if cluster_of == {} else 'company'
    rows = []
    if party == 'country':
        entries = sorted(_dc_country_groups(series_all, country_of,
                                            'abroad').items())
        dom = [n for n in series_all if country_of.get(n) == _DC_CTY_CN]
        entries.append((_DC_CTY_CN_DOMESTIC, dom))
        for label, names in entries:
            steps = _dc_country_steps(series_all, names, mode, cluster_of)
            if steps and any(s[1] > 0 for s in steps):
                rows.append((label, 'country', steps, tuple(names)))
        return rows
    sites_of = {}
    for name, v in series_shown.items():
        for co in v.get('companies', [v['company']]):
            sites_of.setdefault(co, []).append(name)
    def _facility(names, lab):
        if lab is None:
            return names[0]
        return (f"all {len(names)} sites" if lab == "all sites"
                else f"{lab} ({len(names)} sites)")

    per_co = _dc_company_networked_series(series_shown, cluster_of)
    for co in sorted(per_co):
        s2 = [(d, v, _facility(ns, lab)) for d, v, ns, lab in per_co[co]]
        if s2 and any(s[1] > 0 for s in s2):
            label = co + " †" if co in unattributed else co
            rows.append((label, 'company', s2, tuple(sites_of.get(co, ()))))
    return rows


def _pc_plan_crossing(steps, threshold):
    """(date, facility) of the first recorded or catalogued step at or above
    `threshold` — facility is the step's detail element (the site or pooled
    group that cleared the bar), None on bare (date, value) steps. (None,
    None) when the catalogue never crosses."""
    for s in steps:
        if s[1] is not None and s[1] >= threshold:
            return s[0], (s[2] if len(s) > 2 else None)
    return None, None


def _pc_crossing_idx(traj, threshold):
    """Per-sample index of the first grid date whose value reaches `threshold`.

    `traj.shape[1]` (one past the grid) is the never-crossed sentinel; NaN
    cells never hit. Per sample the index is non-decreasing in the threshold,
    so any percentile of it is too.
    """
    hit = np.where(np.isnan(traj), -np.inf, traj) >= threshold
    any_hit = hit.any(axis=1)
    first = np.argmax(hit, axis=1)
    return np.where(any_hit, first, traj.shape[1]).astype(float)


def _pc_idx_date(idx, grid, q):
    """The q-th percentile crossing date, or None when it falls past the grid."""
    j = int(round(float(np.percentile(idx, q))))
    return grid[j] if j < len(grid) else None


@st.cache_data(show_spinner=False, max_entries=32)
def _pc_rsi_projection_samples(components, weights, origin, survival, raw_components,
                               seed=None):
    """One sampled blend shared by RSI and Takeoff, before the ATC penalty."""
    mix = (weights if survival is None else
           {s: w * survival.get(s, 1.0) for s, w in weights.items()})
    with _seeded_rng(seed):
        blend_days = _pc_rsi_blend_samples(components, mix, origin)
        raw_days = (None if survival is None or raw_components is None else
                    _pc_rsi_blend_samples(raw_components, weights, origin))
    return mix, blend_days, raw_days


def _pc_rsi_onset(today):
    """(coding days, settings): the final RSI projection's sorted draws, on the
    selected clock, for Takeoff's coding-automation dates."""
    # The editors render above on the same page, so read the keys, never set
    # them: a widget's key cannot change once it is drawn.
    settings = {k: st.session_state.get(k, _RSI_DEFAULTS[k]) for k in
                ("rsi_timing", "rsi_notyet", "rsi_notyet_ramp", "rsi_unseen_pct",
                 "rsi_atc_penalty")}
    for slug, default in _PC_RSI_WEIGHTS.items():
        key = _PC_RSI_W_KEY + slug
        settings[key] = st.session_state.get(key, default)
    components, survival, raw, _ = _pc_rsi_components(
        today, settings["rsi_timing"],
        _pc_condition_setting(settings["rsi_notyet"], settings["rsi_unseen_pct"]),
        settings["rsi_notyet_ramp"])
    components, raw = _pc_blend_parts(components), raw and _pc_blend_parts(raw)
    weights = {slug: float(settings[_PC_RSI_W_KEY + slug])
               for slug, _, _, _ in components}
    if not any(weights.values()):
        return None, settings
    _, days, _ = _pc_rsi_projection_samples(components, weights, today, survival, raw,
                                            _tk_seed())
    # Sorted: stable quantile pairing with takeoff's seeded draws.
    return np.sort(_pc_rsi_atc_samples(days, settings["rsi_atc_penalty"])), settings


def _pc_card_rows(n):
    """Row sizes for `n` milestone cards.

    At most `_PC_CARDS_PER_ROW` per row (past that a label truncates
    mid-word), then balanced rather than filled greedily, so thirteen cards
    read 4-3-3-3 and not 4-4-4-1.
    """
    n_rows = max(-(-n // _PC_CARDS_PER_ROW), 1)
    return [n // n_rows + (i < n % n_rows) for i in range(n_rows)]


def _pc_clock_note(release_dated, timing_label, us_lag=None):
    """The clock sentence appended to a milestone card's hover.

    Which clock a card is on is a per-card fact (`_pc_report_lag`).
    """
    if timing_label == _PC_TIMING_RELEASE:
        return " Dates are model releases."
    if not release_dated:
        return " An internal evaluation, already on this clock."
    lo, hi = _pc_report_lag_days(us_lag)
    return (f" Dated off released models, so pulled back {lo:.0f}\u2013{hi:.0f} "
            "days (around the US trained-to-release lag) onto the "
            f"\u201c{timing_label.lower()}\u201d clock.")


def _pc_al5_lag_days():
    """The AL5 card's hand-set lag in days, or None for the ladder's own
    reading (slow tail, floor, 4-year minimum). The *Months AL5 trails AL4*
    box at its default (the ladder's lag, rounded as the box shows it) counts
    as the ladder's, so visiting the RSI evidence does not change the card
    (`test_the_al5_card_keeps_the_ladder_tail_once_the_lag_box_exists`)."""
    mo = st.session_state.get("rsi_al5_lag_mo")
    if mo is None:
        return None
    lag = _rsi_al5_lag(load_rsi_automation())
    if lag is not None and float(mo) == float(round(lag['lag'] / 30.44, 1)):
        return None
    return max(float(mo) * 30.44, 1.0)


@st.cache_data(show_spinner=False, max_entries=24)
def _pc_milestone_components(timing_label, today, condition, ramp_days, n, data_key,
                             seed=None, us_lag=None):
    """Shared milestone draws, from `seed`; the data key invalidates cache on
    source changes."""
    with _seeded_rng(seed):
        return _pc_milestone_draws(timing_label, today, condition, ramp_days, n,
                                   us_lag)


def _pc_passed():
    """{slug: (date, reading)} for each card whose own series has already
    reached its bar: the first reading at or past it. Such a card shows
    "Passed" instead of a forecast, and its blend draws all sit on that date:
    evidence the bar was too low and evidence automated coding is here, which
    the reality check weighs like any crossing before today (`TestPcPassed`)."""
    series = [
        (f"staff_{_PC_RSI_SURVEY_TARGET_X:.0f}x", load_rsi_survey(), 'uplift',
         _PC_RSI_SURVEY_TARGET_X, lambda r, v: f"{v:g}\u00d7 ({r['name']})"),
        (f"code_{_RSI_CODE_TARGET:.0f}x",
         [r for r in load_rsi_code() if r['fitted']], 'mult', _RSI_CODE_TARGET,
         lambda r, v: f"{v:g}\u00d7 ({r['q']})"),
        (f"oai_code_{_RSI_CODE_TARGET:.0f}x",
         [r for r in load_rsi_openai_code_quarters() if r['fitted']], 'mult',
         _RSI_CODE_TARGET, lambda r, v: f"{v:.1f}\u00d7 ({r['q']})"),
        (f"experiments_{_RSI_EXPERIMENT_TARGET:.0f}x", load_rsi_experiments(),
         'mult', _RSI_EXPERIMENT_TARGET, lambda r, v: f"{v:g}\u00d7"),
        (f"oai_horizon_{_RSI_HORIZON_TARGET_HRS:.0f}h", load_rsi_horizon(), 'h50_min',
         _RSI_HORIZON_TARGET_HRS * 60, lambda r, v: f"{v / 60:.1f}h ({r['start']:%b %Y})"),
        (f"cobench_{_RSI_SUBSTITUTION_BAR:.0f}", datasets.rsi_frontier_all(), 'cobench',
         _RSI_SUBSTITUTION_BAR, lambda r, v: f"{v:g}% ({r['name']})"),
        (f"nextstep_{_RSI_DIR_TARGET:.0f}", datasets.rsi_dir_frontier_all(), 'better',
         _RSI_DIR_TARGET, lambda r, v: f"{v:g}% ({r['name']})"),
        (f"rdauto_{_RSI_AUTO_TARGET:.0f}", load_rsi_automation(), 'al4',
         _RSI_AUTO_TARGET, lambda r, v: f"{v:g}% ({r['month']})"),
    ]
    out = {}
    for slug, rows, key, bar, fmt in series:
        hit = [r for r in rows if r.get(key) is not None and r[key] >= bar]
        if hit:
            r = min(hit, key=lambda r: r['date'])
            out[slug] = (r['date'], fmt(r, r[key]))
    return out


def _pc_milestone_draws(timing_label, today, condition, ramp_days, n, us_lag=None):
    """Shared milestone draws (`_pc_milestone_components` caches them).

    Both RSI and Takeoff consume these exact arrays. The date is normalized to
    midnight, so revisiting a tab does not silently redraw its input forecast.
    """
    # (slug, label, eta, release_dated, note) — see `_pc_report_lag`. The
    # note is the card's hover: what fit produced the date and what the bar
    # means.
    _cap = [(f"metr_{lab}",
             f"METR {lab} horizon reaches {_PC_METR_TARGET_HRS:.0f}h",
             _pc_metr_eta(datasets.frontier_all(), k, n=n, samples=True), True,
             f"The horizon at {lab[1:]}% task success. METR tab at its "
             "defaults: piecewise fit broken at GPT-4o, doubling time over "
             "[DT/2, DT\u00d72], position over the current model's own CI "
             "\u2014 the p50 slope sets the trend for both levels, so only "
             "the intercept and the position CI are re-fit here. "
             f"{_PC_METR_TARGET_HRS:.0f}h is about one work-month.")
            for lab, k in _PC_METR_LEVELS]
    _cap.append((f"rli_{_PC_RLI_TARGET_PCT:.0f}",
                 f"RLI reaches {_PC_RLI_TARGET_PCT:.0f}%",
                 _pc_rli_eta(datasets.rli_frontier_all(), n=n, samples=True), True,
                 "RLI tab at its defaults: single OLS in logit space, "
                 "odds-doubling time over [DT/2, DT\u00d72] floored at 5 "
                 "days, position the newest record blended with the one before, "
                 "widened by release scatter. "
                 f"{_PC_RLI_TARGET_PCT:.0f}% is above that tab's own "
                 "milestone table, which stops at 50%."))
    _cap.append((f"cobench_{_RSI_SUBSTITUTION_BAR:.0f}",
                 f"CoBench reaches {_RSI_SUBSTITUTION_BAR:.0f}%",
                 _pc_rsi_eta(datasets.rsi_frontier_all(), n=n, samples=True), False,
                 "The CoBench fan above, at its defaults: single OLS in "
                 "logit space, odds-doubling over that fit's widened rate "
                 f"CI, position \u00b1{_PC_RSI_POS_CI:g} points. "
                 f"{_RSI_SUBSTITUTION_BAR:.0f}% is Anthropic's own stated "
                 "full-substitution bar, not a benchmark ceiling."))
    _cap.append((f"rdauto_{_RSI_AUTO_TARGET:.0f}",
                 f"Claude leads {_RSI_AUTO_TARGET:.0f}% of Anthropic R&D",
                 _pc_rsi_auto_eta(load_rsi_automation(), samples=True), False,
                 "The R&D automation fan above, at its defaults: single OLS "
                 "in logit space over the months since May 2026, odds-doubling "
                 "over that fit's t-widened rate CI, stretched to the "
                 "slower climb of the last four months; position on the fitted line, its "
                 "band reaching the latest reading, which sits below it. "
                 f"{_RSI_AUTO_TARGET:.0f}% is this app's bar, not the post's, "
                 "and it still has a human supervising \u2014 AL5 is zero "
                 "throughout. Nine points on a steep ramp, judged by a model "
                 "against a basket frozen in July 2026; treat the narrowness "
                 "as the fit's, not the world's."))
    _cap.append((f"al5_{_RSI_AL5_TARGET:.0f}",
                 f"AL5: {_RSI_AL5_TARGET:.0f}% of R&D fully autonomous",
                 _pc_rsi_al5_eta(load_rsi_automation(), lag_days=_pc_al5_lag_days(),
                                 samples=True), False,
                 "The AL5 fan above: the AL4 fit shifted by the ladder's own "
                 "step, extrapolated one rung, and at least as long as AL4 itself "
                 "has been off the figure's floor. **AL5 has no "
                 "measurements — it is zero in every month.** The band "
                 "carries the AL4 fit and the lag, not the question of whether "
                 "a ladder measured inside supervised work says anything about "
                 "the step that removes the supervisor. Treat it as the "
                 "section's assumption made datable, not as a forecast the "
                 "data supports." + _tk_staff_al5_note()))
    _cap.append((f"staff_{_PC_RSI_SURVEY_TARGET_X:.0f}x",
                 f"Anthropic staff acceleration \u2265{_PC_RSI_SURVEY_TARGET_X:.0f}\u00d7",
                 _pc_rsi_survey_eta(load_rsi_survey(), n=n, samples=True), False,
                 "The staff-survey fan above, at its defaults: OLS on "
                 "log(multiple − 1) over every round fitted, the carried-over "
                 "estimated point included. The rounds do not report the "
                 f"same statistic on the same sample. "
                 f"{_PC_RSI_SURVEY_TARGET_X:.0f}× is each person getting ten "
                 "people's pre-AI output, by their own report."))
    _cap.append((f"code_{_RSI_CODE_TARGET:.0f}x",
                 f"Anthropic code per person reaches {_RSI_CODE_TARGET:.0f}×",
                 _pc_rsi_code_eta(load_rsi_code(), n=n, samples=True), False,
                 "The code-per-person fan above, at its defaults: OLS on "
                 "log(multiple) over the quarters from 2025 on, doubling "
                 "time over that fit's t-widened rate CI, position on the "
                 "fit, its band reaching the latest quarter. "
                 f"{_RSI_CODE_TARGET:.0f}× is one contributor shipping what "
                 f"{_RSI_CODE_TARGET:.0f} did before 2025 \u2014 lines "
                 "changed, which a coding "
                 "model inflates directly, so it is output volume rather "
                 "than research progress."))
    _cap.append((f"experiments_{_RSI_EXPERIMENT_TARGET:.0f}x",
                 f"OpenAI experiment velocity reaches {_RSI_EXPERIMENT_TARGET:.0f}×",
                 _pc_rsi_experiment_eta(load_rsi_experiments(), n=n, samples=True), False,
                 "The experiment-velocity fan above, at its defaults: OLS on "
                 "log(multiple) over every displayed week; doubling time "
                 "over [DT/2, DT*2], position divided/multiplied by 1.3. "
                 "10× means experiments per active experimenter relative to 2025. "
                 "Four-week trailing averages overlap; the bands are illustrative. "
                 "Compute growth and changes in the active population are not controlled for."))
    _cap.append((f"oai_horizon_{_RSI_HORIZON_TARGET_HRS:.0f}h",
                 f"OpenAI internal horizon reaches {_RSI_HORIZON_TARGET_HRS:.0f}h",
                 _pc_rsi_horizon_eta(load_rsi_horizon(), n=n, samples=True), False,
                 "The internal task-horizon fan above, at its defaults: OLS on "
                 "log(50% horizon) over the monthly fits, doubling time over "
                 "[DT/2, DT\u00d72], position on the fit, its band reaching the "
                 "latest month. The horizon is the human task length at which "
                 "OpenAI's coding agents finish half their internal research "
                 "sessions with no intervention; "
                 f"{_RSI_HORIZON_TARGET_HRS:.0f}h is one work-week. One lab, "
                 f"{len(load_rsi_horizon())} months, and a delegated task mix that is lengthening."))
    _cap.append((f"nextstep_{_RSI_DIR_TARGET:.0f}",
                 f"Next-step judgment reaches {_RSI_DIR_TARGET:.0f}%",
                 _pc_nextstep_eta(datasets.rsi_dir_frontier_all(), n=n, samples=True), True,
                 "The research-direction fan above, at its defaults: single "
                 "OLS in logit space, odds-doubling over [DT/2, DT\u00d72] "
                 "widened to the slope's 80% t-interval, position on the "
                 f"fit, \u00b1{_RSI_DIR_POS_CI:g} points (the study's own binomial "
                 f"SE on n={_RSI_DIR_N}) widened to reach the latest score. {_RSI_DIR_TARGET:.0f}% is the "
                 "study's own practical ceiling \u2014 what a judge shown the "
                 "finished session scores \u2014 and the sampled turns were "
                 "selected for having room for improvement."))
    # After the other drawn cards, so they keep their draws.
    _cap.append((f"oai_code_{_RSI_CODE_TARGET:.0f}x",
                 f"OpenAI code per person reaches {_RSI_CODE_TARGET:.0f}×",
                 _pc_rsi_code_eta(load_rsi_openai_code_quarters(), n=n, samples=True), False,
                 "The Anthropic code card's bar and fit, on OpenAI's own series: OLS on "
                 "log(multiple) over the quarters from 2025 on, against its pre-2025 "
                 "average. OpenAI leaves tests out and Anthropic counts them, so the same "
                 "bar asks more of OpenAI. Lines changed is output volume, not research "
                 "progress."))
    # Appended last, and drawn off a quantile grid, so the cards above keep
    # their draws.
    def _d(i):
        return f"{datetime.strptime(_TASTEVAL_PREDICT_DATES[i], '%Y-%m-%d'):%b %Y}"
    _cap.append((f"tasteval_predict_{_TASTEVAL_PREDICT_TARGET:.0f}",
                 f"Experiment prediction {_TASTEVAL_PREDICT_TARGET:.0f}% to noise floor",
                 _pc_tasteval_predict_eta(n=n, samples=True), True,
                 "TasteVal's fit (P-Zero, Oct 2026, section 3.6), refit here "
                 "with the models P-Zero scored since: models predict an "
                 "experiment's validation score from its description and the "
                 "run's earlier results, and a sigmoid from the "
                 "predict-the-last-score baseline down to the replication noise "
                 f"floor closes {_TASTEVAL_PREDICT_TARGET:.0f}% of that gap in "
                 f"{_d(1)} (the paper: Oct 2030). Its interval "
                 f"({_d(0)}\u2013{_d(2)}, the paper's 95% one scaled to the "
                 "refit) is read here as an 80% one, since it holds the four "
                 "tasks fixed. A model there knows "
                 "what an experiment will return about as well as rerunning it "
                 "would. A card only, outside the projection: predicting "
                 "results is not coding, nor a definition of the threshold."))
    _notes = {slug: note + _pc_clock_note(rel, timing_label, us_lag)
              for slug, _l, r, rel, note in _cap if r is not None}
    _cap = [(slug, lab, r[0], _pc_report_lag(r[1], rel, timing_label, n=n,
                                             us_lag=us_lag))
            for slug, lab, r, rel, _n in _cap if r is not None]
    # A passed card is data, not a forecast: under its definition the bar
    # was crossed on its first reading, so every draw sits on that date. The
    # reality check then weighs it like any other crossing before today.
    passed = _pc_passed()
    _cap = [(slug, lab, a, np.full(len(d), float((passed[slug][0] - a).days))
             if slug in passed else d) for slug, lab, a, d in _cap]
    survival, _cap_raw = None, None
    ramp_days = _pc_ramp_for(timing_label, ramp_days, us_lag)
    if condition is not False and condition is not None:
        _cap_raw = _cap
        unseen = 0.0 if condition is True else float(condition)
        _cap, survival = _pc_condition_on_today(_cap, today, ramp_days=ramp_days,
                                                unseen=unseen)
    return _cap, survival, _cap_raw, _notes


def _pc_rsi_components(today, timing_label, condition, ramp_days):
    data_key = repr((datasets.frontier_all(), datasets.rli_frontier_all(), datasets.rsi_frontier_all(), load_rsi_survey(),
                     load_rsi_code(), load_rsi_openai_code_quarters(),
                     load_rsi_experiments(), load_rsi_horizon(),
                     datasets.rsi_dir_frontier_all(),
                     _OPENAI_REVENUE, _ANTHROPIC_REVENUE, _pc_al5_lag_days()))
    return _pc_milestone_components(timing_label, today, condition, ramp_days,
                                    N_SAMPLES, data_key, _tk_seed(), _ship_lag("us"))


def _pc_when(rec, horizon=None):
    """One phrase for when an entity crosses, whatever its state."""
    if rec['crossed']:
        return f"already there (since {rec['plan']:%b %Y})"
    if rec['med'] is None:
        return f"not by {(horizon or _PC_HORIZON).year} in most samples"
    return f"~{rec['med']:%b %Y}"


# METR time-horizon milestone quoted at the top of the tab: 174h, about one
# work-month (1mo = 176h in this repo's work-time units). Both reliability
# levels are cards, p50's earlier firing its own card and blend weight.
# `_pc_metr_eta` fits on p50 (the METR tab's own default) and takes the
# displayed series as `val_key`.
_PC_METR_TARGET_HRS = 174.0
_PC_METR_LEVELS = (("p50", "p50_min"), ("p80", "p80_min"))


def _pc_eta_out(anchor_date, days_to, samples):
    """Milestone ETA output: percentile dates, or the raw samples.

    The RSI blend below mixes these distributions, so it needs the samples
    themselves — and must read the *same* draw the card above it reports,
    or the blend and its own row would disagree.
    """
    if samples:
        return anchor_date, days_to
    return _pc_eta_dates(anchor_date, days_to)


def _pc_eta_dates(anchor_date, days_to):
    return tuple(anchor_date + timedelta(days=float(d))
                 for d in np.percentile(days_to, [10, 50, 90]))


def _pc_metr_eta(frontier, val_key, target_hrs=_PC_METR_TARGET_HRS, n=None,
                 samples=False):
    """(early, median, late) dates for the METR frontier to reach `target_hrs`.

    Reproduces `render_metr()` at its defaults — piecewise linear broken at
    GPT-4o, doubling time lognormal over [DT/2, DT*2], position lognormal over
    the current model's own CI — so the two tabs can't quote different dates
    for the same milestone. As there, the p50 slope sets the trend for both
    reliability levels and only the intercept and position CI are re-fit on the
    chosen series. Returns None if the segment slope is flat or negative.
    """
    n = n or N_SAMPLES
    base = frontier[0]['date']
    days = np.array([(m['date'] - base).days for m in frontier[datasets.gpt4o_idx():]],
                    dtype=float)
    log2_p50 = np.array([np.log2(m['p50_min']) for m in frontier[datasets.gpt4o_idx():]])
    log2_disp = np.array([np.log2(m[val_key]) for m in frontier[datasets.gpt4o_idx():]])
    slope = fit_line(days, log2_p50)[1]
    if slope <= 0:
        return None
    dt = round(1.0 / slope)
    proj_dt = _lognormal_from_ci(max(10, round(dt / 2)), dt * 2, n)
    fitted_hrs = 2 ** (np.mean(log2_disp - slope * days) + slope * days[-1]) / 60
    cur = frontier[-1]
    pos_lo, pos_hi = (v / 60 for v in _metr_pos_ci(cur, val_key))
    sigma = max((np.log(pos_hi) - np.log(pos_lo)) / (2 * 1.282), 0.0)
    start_hrs = np.random.lognormal(np.log(fitted_hrs), sigma, n)
    days_to = np.log2(target_hrs / start_hrs) * proj_dt
    return _pc_eta_out(cur['date'], days_to, samples)


# The RLI companion, on the same frontier its tab charts. 90% is above the
# tab's own milestone table (which stops at 50%), so the card is a long
# extrapolation of the same logit fit.
_PC_RLI_TARGET_PCT = 90.0


def _pc_rli_eta(frontier, target_pct=_PC_RLI_TARGET_PCT, n=None, samples=False):
    """(early, median, late) dates for the RLI frontier to reach `target_pct`.

    The RLI tab at its defaults — single OLS in logit space, odds-doubling
    time lognormal over [DT/2, DT*2] (floored at 5 days as the sidebar input
    is), position normal over `_rli_start_interval`'s 80% interval, also in
    logit space. Returns None if the fitted slope is flat or negative.
    """
    n = n or N_SAMPLES
    base = frontier[0]['date']
    days = np.array([(m['date'] - base).days for m in frontier], dtype=float)
    logit = _logit(np.array([m['rli_score'] / 100 for m in frontier]))
    slope = fit_line(days, logit)[1]
    if slope <= 0:
        return None
    dt = round(np.log(2) / slope)
    proj_slope = np.log(2) / _lognormal_from_ci(
        float(round(max(5.0, dt / 2), 0)), float(round(dt * 2, 0)), n)
    pos_lo, pos_hi = _rli_start_interval(frontier, slope)
    start = np.random.normal(0.5 * (pos_lo + pos_hi), max((pos_hi - pos_lo) / (2 * 1.282), 0), n)
    days_to = np.maximum((_logit(target_pct / 100) - start) / proj_slope, 0.0)
    return _pc_eta_out(frontier[-1]['date'], days_to, samples)


# The CoBench companion, on the RSI tab's own frontier. The target is
# Anthropic's stated full-substitution bar, the milestone that tab dates.
_PC_RSI_POS_CI = 10.0    # the RSI tab's default position CI, fitted score +/- 10pts


def _pc_rsi_eta(frontier, target_pct=_RSI_SUBSTITUTION_BAR, n=None, samples=False):
    """(early, median, late) dates for the CoBench frontier to reach `target_pct`.

    The RSI tab at its defaults — single OLS in logit space, odds-doubling time
    lognormal over `_rsi_dt_ci()` (which widens the usual [DT/2, DT*2] to span
    both segment rates), position normal over the last frontier score +/-
    `_PC_RSI_POS_CI` points, also in logit space. Returns None if the fitted
    slope is flat or negative.
    """
    n = n or N_SAMPLES
    base, intercept, slope = _rsi_fit(frontier)
    if slope <= 0:
        return None
    dt_lo, dt_hi = _rsi_dt_ci(frontier, np.log(2) / slope)
    proj_slope = np.log(2) / np.maximum(_lognormal_from_ci(dt_lo, dt_hi, n), 1.0)
    cur = frontier[-1]
    # From the measured score, not the fitted line: the fit is steepened by
    # one early jump and runs above the latest model.
    measured = _logit(cur['cobench'] / 100)
    pos_lo = _logit(round(max(cur['cobench'] - _PC_RSI_POS_CI, 1.0), 1) / 100)
    pos_hi = _logit(round(min(cur['cobench'] + _PC_RSI_POS_CI, 99.0), 1) / 100)
    start = np.random.normal(measured, max((pos_hi - pos_lo) / (2 * 1.282), 0), n)
    days_to = np.maximum((_logit(target_pct / 100) - start) / proj_slope, 0.0)
    return _pc_eta_out(cur['date'], days_to, samples)


def _pc_rsi_survey_eta(rows, target_x=_PC_RSI_SURVEY_TARGET_X, n=None,
                       samples=False):
    """(early, median, late) dates for self-reported speedup to reach `target_x`.

    The RSI tab's survey fan at its defaults — `_rsi_survey_fit` over
    every round the tab fits,
    doubling time lognormal around the fit over `_rsi_survey_dt_ci()`'s
    t-widened interval, position lognormal on the fit from
    `_fan_start_on_trend()`, reaching the latest round, base width `_RSI_SURVEY_POS_FACTOR`. Returns None if the fitted slope is flat or
    negative.
    """
    n = n or N_SAMPLES
    base, intercept, slope = _rsi_survey_fit(rows)
    if slope <= 0:
        return None
    dt = np.log(2) / slope
    proj_slope = np.log(2) / np.maximum(
        _lognormal_around(dt, *_rsi_survey_dt_ci(rows, dt), n=n), 1.0)
    fitted = intercept + slope * (rows[-1]['date'] - base).days
    start = np.random.normal(*_fan_start_on_trend(fitted, _rsi_log_gain(rows[-1]['uplift']),
                                         np.log(_RSI_SURVEY_POS_FACTOR) / 1.282), n)
    days_to = np.maximum((_rsi_log_gain(target_x) - start) / proj_slope, 0.0)
    return _pc_eta_out(rows[-1]['date'], days_to, samples)


# The merged-code companion: when does output per Anthropic engineer reach
# `_RSI_CODE_TARGET`x the pre-2025 baseline. Reuses the section's own fit and
# rate CI, so the card and the fan cannot date it differently.
def _pc_rsi_code_eta(rows, target_x=_RSI_CODE_TARGET, n=None, samples=False):
    """(early, median, late) dates for merged code per person to reach `target_x`.

    The section's fan at its defaults — OLS on log(multiple) over the quarters
    from 2025 on, doubling time lognormal around the fit over
    `_rsi_code_dt_ci()`, position lognormal on the fit from
    `_fan_start_on_trend()`, reaching the latest quarter, base
    width `_RSI_CODE_POS_FACTOR`. Returns None if the fitted slope is flat.
    """
    n = n or N_SAMPLES
    base, icpt, slope = _rsi_code_fit(rows)
    if slope <= 0:
        return None
    proj_slope = np.log(2) / np.maximum(
        _lognormal_around(np.log(2) / slope, *_rsi_code_dt_ci(rows, np.log(2) / slope),
                          n=n), 1.0)
    cur = rows[-1]
    fitted = icpt + slope * (cur['date'] - base).days
    start = np.random.normal(*_fan_start_on_trend(fitted, np.log(cur['mult']),
                                         np.log(_RSI_CODE_POS_FACTOR) / 1.282), n)
    days_to = np.maximum((np.log(target_x) - start) / proj_slope, 0.0)
    return _pc_eta_out(cur['date'], days_to, samples)


# The R&D automation companion: when does Claude lead `_RSI_AUTO_TARGET`% of
# Anthropic's own model R&D work. Reuses the section's own fit, rate CI and
# published position interval, so the card and the fan cannot disagree.
def _pc_rsi_auto_eta(rows, target_pct=_RSI_AUTO_TARGET, n=None, samples=False):
    """(early, median, late) dates for the AL4 share to reach `target_pct`.

    The section's fan at its defaults — single OLS in logit space over the
    fitted months, odds-doubling time lognormal over `_rsi_auto_dt_ci()`,
    position normal over `_rsi_auto_start()`.
    Returns None if the fitted slope is flat or negative.
    """
    n = n or N_SAMPLES
    base, icpt, slope = _rsi_auto_fit(rows)
    if slope <= 0:
        return None
    proj_slope = np.log(2) / np.maximum(
        _lognormal_around(np.log(2) / slope,
                          *_rsi_auto_dt_ci(rows, round(np.log(2) / slope)), n=n), 1.0)
    cur, centre, sigma = _rsi_auto_start(rows)
    start = np.random.normal(centre, sigma, n)
    days_to = np.maximum((_logit(target_pct / 100) - start) / proj_slope, 0.0)
    return _pc_eta_out(cur['date'], days_to, samples)


# The research-direction companion: when does the model's next step beat the
# researcher's in four turns of five. Reuses the RSI tab's own fit and rate CI
# rather than fitting its own, so the two cannot quote different dates.
def _pc_nextstep_eta(frontier, target_pct=_RSI_DIR_TARGET, n=None,
                     samples=False):
    """(early, median, late) dates for the detour study to reach `target_pct`.

    The section's fan at its defaults — single OLS in logit space,
    odds-doubling time lognormal around the fit over `_rsi_dir_dt_ci()`,
    position `_rsi_dir_start()`. Returns None if the
    fitted slope is flat or negative.
    """
    n = n or N_SAMPLES
    base, intercept, slope = _rsi_dir_fit(frontier)
    if slope <= 0:
        return None
    dt_lo, dt_hi = _rsi_dir_dt_ci(frontier, round(np.log(2) / slope))
    proj_slope = np.log(2) / np.maximum(
        _lognormal_around(np.log(2) / slope, dt_lo, dt_hi, n), 1.0)
    cur = frontier[-1]
    start = np.random.normal(*_rsi_dir_start(frontier), n)
    days_to = np.maximum((_logit(target_pct / 100) - start) / proj_slope, 0.0)
    return _pc_eta_out(cur['date'], days_to, samples)


def _pc_tasteval_predict_eta(n=None, samples=False):
    """(early, median, late) dates for TasteVal's experiment-prediction error
    to close `_TASTEVAL_PREDICT_TARGET`% of its gap to the noise floor: the
    paper's sigmoid refit with the models scored since (`_TASTEVAL_PREDICT_DATES`).
    Its 95% interval is read as an
    80% one, since that bootstrap holds the four tasks and the curve's form
    fixed. A quantile grid rather than random draws, so adding the card leaves
    every other card's seeded stream as it was."""
    n = n or N_SAMPLES
    anchor = datetime.strptime(_TASTEVAL_PREDICT_PUBLISHED, '%Y-%m-%d')
    lo, med, hi = ((datetime.strptime(d, '%Y-%m-%d') - anchor).days
                   for d in _TASTEVAL_PREDICT_DATES)
    sigma = (np.log(hi) - np.log(lo)) / (2 * 1.282)
    z = np.array([statistics.NormalDist().inv_cdf((k + 0.5) / n) for k in range(n)])
    return _pc_eta_out(anchor, np.exp(np.log(med) + sigma * z), samples)


def _pc_condition_on_today(components, today, ramp_days=0.0, unseen=0.0):
    """Condition each milestone on not having crossed by `today`.

    Every ETA sampler already truncates at its own anchor (`days_to >= 0`);
    this moves the truncation point to the present, by rejection rather than
    clamping: samples dating the crossing at or before today are dropped and
    the survivors are the conditional distribution P(T = t | T > today).

    `ramp_days` extends the update into the near future as a soft likelihood
    rather than a wider hard cut: a sample `t` days out is kept with
    probability t/ramp_days inside the window (1 beyond it) — the closer a
    crossing, the more visible its run-up would already be, so "no signs
    today" argues against it in proportion. 0 disables the ramp.

    `unseen` is the likelihood of seeing no sign yet given a crossing already
    made: a past sample is kept with that probability, at its own date, and
    inside the ramp a sample keeps max(unseen, t/ramp_days), so each CDF
    passes through today with no step. One likelihood for one observation,
    shared by every milestone: the share at today is its output, and it rises
    as milestones pass (`test_unseen_is_one_likelihood_for_every_milestone`).
    0 is the hard cut; 1 is no update.

    Returns (conditioned components, {slug: survival fraction}); a component
    with no surviving samples drops out entirely. The blend mixes with each
    weight times its survival, the expected likelihood, which is exactly the
    mixture conditioned on the observation
    (`test_condition_on_today_truncates_and_reweights`).
    """
    out, survival = [], {}
    for slug, lab, anchor, days in components:
        rel = days + (anchor - today).days
        future = (np.clip(rel / float(ramp_days), 0.0, 1.0) if ramp_days > 0
                  else (rel > 0).astype(float))
        prob = np.where(rel > 0, np.maximum(future, unseen), unseen)
        if ramp_days > 0 or unseen > 0:
            keep = np.random.random(len(days)) < prob
        else:
            keep = rel > 0
        survival[slug] = float(np.mean(keep))
        if keep.any():
            out.append((slug, lab, anchor, days[keep]))
    return out, survival


def _pc_rsi_blend_samples(components, weights, origin, n=None):
    """Mix the milestone ETAs into one distribution, in days from `origin`.

    `components` is [(slug, label, anchor_date, days_to)]; weights need not sum
    to anything in particular — zero-weight components drop out, and all-zero
    falls back to the default weighting rather than dividing by zero. Returns
    None if nothing is left to mix.
    """
    n = n or N_SAMPLES
    picks = [(c, max(float(weights.get(c[0], 0.0)), 0.0)) for c in components]
    total = sum(w for _, w in picks)
    if total <= 0:
        picks = [(c, _PC_RSI_WEIGHTS.get(c[0], 0.0)) for c in components]
        total = sum(w for _, w in picks)
    picks = [(c, w) for c, w in picks if w > 0]
    if not picks:
        return None
    # Everything on one clock so components with different anchors can mix.
    pools = [np.array([(c[2] - origin).days], dtype=float) + c[3]
             for c, _ in picks]
    p = np.array([w for _, w in picks], dtype=float) / total
    idx = np.random.choice(len(pools), size=n, p=p)
    out = np.empty(n, dtype=float)
    for i, pool in enumerate(pools):
        m = idx == i
        if m.any():
            out[m] = np.random.choice(pool, int(m.sum()), replace=True)
    return out


def _pc_rsi_atc_samples(days, penalty):
    """Delay a sampled CDF via F_adjusted(t) = F_model(t)**power.

    Calibrate power so a 10% probability becomes 10% * (1-penalty/100).
    Deterministic inverse empirical CDF sampling adds no Monte Carlo noise.
    Preserves support and total mass; zero is an exact identity.
    """
    if not 0 <= penalty <= 90:
        raise ValueError("RSI penalty must be between 0 and 90")
    if not penalty or len(days) == 0:
        return days
    power = np.log(0.1 * (1 - penalty / 100)) / np.log(0.1)
    ranks = ((np.arange(len(days)) + 0.5) / len(days)) ** (1 / power)
    indices = np.minimum((ranks * len(days)).astype(int), len(days) - 1)
    return np.sort(days)[indices]


# Realized ship lag of a US frontier model — run finished to public release,
# prep plus queue: GPT-5.5 Pro's run finished ~Feb 2026 and shipped Apr 23
# (Mythos model card). The released frontier trails the trained one by this,
# so a bar meaning "best model *trained* by the pause" sits this much climb
# above the released-frontier extrapolation. Deliberately larger than the
# 30-day `_CC_RUN_COMPLETION_LAG` prep constant, which excludes the queue.
_PC_SHIP_LAG_DAYS = 60

# The ECI->METR bridge is a fit over today's models: past this the
# state-of-play table says ">10y".
_PC_METR_CAP_HRS = 10 * 2000

# Display names for the four rate terms, in _CC_CHANNELS order.
_PC_CHANNEL_LABELS = {
    'compute': "Compute",
    'compute_domestic': "Compute, domestic clusters",
    'compute_abroad': "Compute, clusters abroad",
    'innovation': "Innovation, China's own (never stops)",
    'diffusion': "US software, leaked or stolen",
    'distillation': "Distillation, learning from US models (stops near the "
                    "teacher)",
    'speedup': "AI speed-up, China's own automated coder and RSI",
    'theft': "Theft, stolen US model weights",
}


def _pc_fmt_horizon(hours):
    """A METR horizon for the state-of-play table, capped at
    `_PC_METR_CAP_HRS` — the ECI->METR fit is not worth reading in
    centuries. The cap reads "10y+", not ">10y": st.table renders markdown,
    and a leading ">" turns the cell into a blockquote."""
    return (fmt_hrs(hours) if hours <= _PC_METR_CAP_HRS
            else f"{fmt_hrs(_PC_METR_CAP_HRS)}+")


def _pc_rate_at(cum, grid, t):
    """Per-sample ECI/yr of a cumulative (n, len(grid)) array over the grid
    step holding `t` (years, per sample). NaN where `t` is NaN."""
    tt = np.nan_to_num(np.asarray(t, dtype=float), nan=0.0)
    dt = grid[1] - grid[0] if len(grid) > 1 else 1.0
    idx = np.clip((tt / dt).astype(int), 0, len(grid) - 2)
    rows = np.arange(len(cum))
    out = (cum[rows, idx + 1] - cum[rows, idx]) / dt
    return np.where(np.isnan(np.asarray(t, dtype=float)), np.nan, out)


def _pc_ratio_paths(ci):
    """The log-compute paths behind the US-vs-China ratios, today to the
    crossing (`ci['cross_label']`, the crossing card's median date) or, with
    none, to the end of *Project through*. None without a US reading.

    Largest trainable run (cluster capacity, `_pc_capacity_at`) for China's
    usable run and its domestic clusters, against two US lines: its clusters,
    which keep growing at their own pace (`g_us`), and the largest run it
    actually trains, which grows at `pace` of that from the pacing date
    (frozen under a pause). China's runs grow from the pause at the pace the
    levers leave it.
    """
    us, now = ci.get('us'), ci.get('now') or {}
    today, pause_d = ci['today'], ci['pause_d']
    t_p = max((pause_d - today).days / 365.25, 0.0)
    cross = ci.get('cross_label') is not None
    end_d = (ci['cross_label'] if cross
             else ci['horizon'].replace(month=12, day=31))
    t_x = (end_d - today).days / 365.25
    if not us or t_x <= t_p:
        return None

    def _lv(cap):
        return float(np.log10(cap[1])) if cap else None

    us_p, us_0 = _lv(us), _lv(now.get(_DC_CTY_US)) or _lv(us)
    use_key = _DC_CTY_CN_DOMESTIC if ci.get('use_dom') else _DC_CTY_CN_ACCESS
    use_now = ci['cn_use_now'] if 'cn_use_now' in ci else now.get(use_key)

    def _path(l0, lp, g, t):
        """Log level at `t` years: today -> pause along the projection, then
        the post-pause pace."""
        if lp is None:
            return None
        if l0 is None:
            l0 = lp
        if t <= t_p:
            return l0 + (lp - l0) * (t / t_p if t_p > 0 else 1.0)
        return lp + (g or 0.0) * (t - t_p)

    g_us, pace = ci.get('g_us') or 0.0, ci.get('pace', 0.0)
    bu = ci.get('buildup') or (lambda t: t)

    def _us_cap(t):
        """US cluster capacity, which keeps growing whatever is trained,
        unless the plan freezes buildup."""
        return _path(us_0, us_p, g_us, float(bu(t)))

    def _us(t):
        """The largest run the US trains: capacity to the pacing date, then
        `pace` of the clusters' growth (none under a pause); with pacing
        windows, the capacity it would have on the paced clock."""
        if ci.get('clock'):
            return _path(us_0, us_p, g_us, min(float(ci['clock'](t)), float(bu(t))))
        return _path(us_0, us_p, pace * g_us, float(bu(t)))

    series = [  # label, colour, (l0, lp, g), (l0, lp, g) without levers
        ("Largest run China can use", '#D62728',
         (_lv(use_now), _lv(ci.get('cn_use')), ci.get('g_use')),
         (_lv(now.get(_DC_CTY_CN_ACCESS)), _lv(ci.get('base_cn_use')),
          ci.get('g_use_base'))),
        ("Largest run on domestic clusters", '#FF9896',
         (_lv(now.get(_DC_CTY_CN_DOMESTIC)), _lv(ci.get('cn_dom')),
          ci.get('g_dom')),
         (_lv(now.get(_DC_CTY_CN_DOMESTIC)), _lv(ci.get('cn_dom')),
          ci.get('g_dom_base'))),
    ]
    return dict(t_p=t_p, t_x=t_x, cross=cross, end_d=end_d, path=_path,
                us=_us, us_cap=_us_cap, series=series, g_us=g_us, pace=pace, buildup=bu)


def _pc_compute_lead(ci):
    """US over China in total installed compute (`_pc_us_installed` over
    `_pc_cn_installed`), at the crossing (or end of *Project through*):
    (ratio, date, crossed), or None."""
    rp = _pc_ratio_paths(ci)
    if rp is None:
        return None
    return (float(_pc_us_installed(ci['today'], rp['buildup'](rp['t_x']), ci.get('mix'))
                  / _pc_cn_installed(ci['today'], ci.get('mix'), rp['t_x'])),
            rp['end_d'], rp['cross'])


def _pc_compute_lead_band(ci, n=None):
    """The compute lead's 80% range (p10, p90) at `_pc_compute_lead`'s date,
    or None: the world identity at drawn CTS output and drawn domestic and
    smuggled stocks (`_wc_stocks`), the US its drawn share of the rest
    (`_wc_split_paths`), China's legal sales and remote access central.
    Seeded, and the generator's state put back, so no draw around it moves
    (`test_compute_lead_band_brackets_the_card_and_moves_no_draw`)."""
    lead = _pc_compute_lead(ci)
    if lead is None or ci.get('buildup'):    # the band's world has no freeze
        return None
    return _pc_lead_band_at(ci['today'], (lead[1] - ci['today']).days / 365.25,
                            ci.get('mix'), n)


def _pc_tk_read(run, day, slowed=False):
    """A Takeoff run (`_tk_run` or `_tk_run_cut`) as `_pc_takeoff_us` returns it."""
    eci, res = run["eci"], run["result"]
    years, paths = res["workflow_progress"]["years"], eci["paths"]
    ca = np.asarray(res["coding_at"], dtype=float)
    coder = np.where(np.isfinite(ca) & (ca <= years[-1]),
                     _tk_path_at(paths, years, ca), np.nan)
    return {"day": day, "years": years, "paths": paths, "ppy": eci["ppy"],
            "run": run if slowed else None, "coder": coder, "rsi": eci["at_rsi"], "ultra": eci["ultra_level"],
            "when": {"automated coder": ca, "RSI": np.asarray(res["events"]["RSI"], float),
                     "ultraintelligence": eci["ultra"]}}


# Years past the Pacing chart's end the cut US run still simulates.
_PC_CUT_RUN_PAST = 1.0

# Top of the Pacing chart's ECI axis, past the ultraintelligence threshold.
_PC_ECI_VIEW_PAST_ULTRA = 10

# Chart marks for each side's milestones.
_PC_MS_SYMBOL = {"automated coder": "star", "RSI": "hexagram"}


def _pc_tk_interp(tk, draw, u):
    """Each row's Takeoff path (`draw` picks the scenario per row) at `u`
    years from Takeoff's day, (n, m); linear inside a month, held flat past
    the end, and run back at today's trend before the day."""
    years, paths = tk["years"], tk["paths"]
    u = np.asarray(u, dtype=float)
    dt = years[1] - years[0]
    x = np.clip(u, 0.0, years[-1]) / dt
    i = np.minimum(x.astype(int), len(years) - 2)
    f = x - i
    rows = np.broadcast_to(np.asarray(draw)[:, None], u.shape)
    v = paths[rows, i] * (1 - f) + paths[rows, i + 1] * f
    return np.where(u < 0, paths[rows, 0] + tk["ppy"] * u, v)


def _pc_paced_clock(t, t_start, pace, windows=()):
    """Years of US progress made by `t` when, from `t_start`, the US runs at
    `pace` of its own speed: `t` before the start, then `pace` years a year.
    0 freezes the US at `t_start` (a pause); 1 leaves it unpaced.

    `windows` adds (start, end, pace) spans in `t`'s units: inside one the US
    runs at that pace whatever the main lever says, after it back at the main
    lever's. Where windows overlap, the slowest applies. With windows,
    `t_start` must be a scalar."""
    if not windows:
        return np.where(t <= t_start, t, t_start + pace * (t - t_start))
    t_start = float(t_start)
    br = sorted({t_start, *(x for a, b, _ in windows for x in (a, b))})

    def rate(x):
        w = [p for a, b, p in windows if a <= x < b]
        return min(w) if w else pace if x >= t_start else 1.0
    clk = [br[0]]
    for a, b in zip(br, br[1:]):
        clk.append(clk[-1] + rate(a) * (b - a))
    t = np.asarray(t, dtype=float)
    tail = clk[-1] + rate(br[-1]) * (t - br[-1])
    return np.where(t <= br[0], t, np.where(t >= br[-1], tail,
                                            np.interp(t, br, clk)))


_PC_PACE_COLOR = '#7B3FA0'   # the pacing rules on the catch-up chart


def _pc_pace_rule_label(p):
    """A pacing rule's label: "pause", "no pacing", or how many times slower
    the US runs ("2× slower", "1.8× slower")."""
    if p <= 0:
        return "pause"
    if p >= 1:
        return "no pacing"
    return f"{round(1 / p, 1):g}\u00d7 slower"


def _pc_pace_changes(start, pace, windows):
    """[(date, pace from then on)] for every date the US pace changes: the
    main lever's `pace` from `start`, and each (start, end, pace) window
    overriding it, the slowest winning where windows overlap (as
    `_pc_paced_clock`)."""
    dates = sorted({start, *(x for a, b, _ in windows for x in (a, b))})

    def rate(d):
        w = [p for a, b, p in windows if a <= d < b]
        return min(w) if w else pace if d >= start else 1.0
    out, last = [], 1.0
    for d in dates:
        if rate(d) != last:
            last = rate(d)
            out.append((d, last))
    return out


def _pc_plan_phases(today):
    """The phases the plan builder has set, as [(start date, end date, pace
    0–1, kept share of compute per use in `_PC_USES` order, RSI ban review
    months or 0)]; a phase ending on or before its start is left out."""
    out = []
    for i in range(1, int(st.session_state.get("pc_win_n", 0) or 0) + 1):
        a, b, p, uses, ban = _pc_phase_effect(i)
        if b > a:
            out.append((_pc_add_months(today, a), _pc_add_months(today, b), p, uses, ban))
    return out


def _pc_pace_plan(today):
    """(pace 0–1, windows): the plan's pace as `_pc_paced_clock` takes it.
    A lone pacing phase that starts the plan and has no end is the plan's
    pace for good, so a pause reads as a pause; otherwise no pacing plus
    each phase under 100% as a (start date, end date, pace) window, so a
    phase of another kind sets no pace."""
    wins = [(a, b, p) for a, b, p, _, _ in _pc_plan_phases(today) if p < 1]
    if (len(wins) == 1 and wins[0][1] >= _pc_add_months(today, _PC_PAUSE_MO_MAX)
            and wins[0][0] == _pc_add_months(today, _pc_first_phase_mo())):
        return wins[0][2], []
    return 1.0, wins


def _pc_pace_windows(today):
    """The plan's pacing windows, `_pc_pace_plan`'s second half."""
    return _pc_pace_plan(today)[1]


def _pc_ban_rule(today):
    """The plan's ban on runaway RSI, (start date, end date or None for
    good, review months), or None: one ban from the first banning phase's
    start to the last one's end, at the longest review."""
    bans = [(a, b, m) for a, b, _, _, m in _pc_plan_phases(today) if m]
    if not bans:
        return None
    end = max(b for _, b, _ in bans)
    return (min(a for a, _, _ in bans),
            None if end >= _pc_add_months(today, _PC_PAUSE_MO_MAX) else end,
            max(m for _, _, m in bans))


def _pc_lag_rule(today):
    """The plan's internal deployment lag, (start date, end date or None for
    good, lag months), or None: one lag from the first such phase's start to
    the last one's end, at the longest lag."""
    lags = []
    for i in range(1, int(st.session_state.get("pc_win_n", 0) or 0) + 1):
        a, b = _pc_phase_effect(i)[:2]
        if _pc_phase_kind(i) == "lag" and b > a:
            lags.append((a, b, float(st.session_state.get(
                f"pc_win{i}_lag", _PC_DEFAULTS[f"pc_win{i}_lag"]))))
    if not lags:
        return None
    end = max(b for _, b, _ in lags)
    return (_pc_add_months(today, min(a for a, _, _ in lags)),
            None if end >= _PC_PAUSE_MO_MAX else _pc_add_months(today, end),
            max(m for _, _, m in lags))


def _pc_ai_rule(today):
    """The plan's ban on AI in AI R&D, (start date, end date or None for
    good, highest ECI allowed or None for no AI), or None: one ban from the
    first such phase's start to the last one's end, at the strictest level."""
    bans = []
    for i in range(1, int(st.session_state.get("pc_win_n", 0) or 0) + 1):
        a, b = _pc_phase_effect(i)[:2]
        if _pc_phase_kind(i) == "noai" and b > a:
            bans.append((a, b, st.session_state.get(f"pc_win{i}_ai",
                                                    _PC_DEFAULTS[f"pc_win{i}_ai"])))
    if not bans:
        return None
    end = max(b for _, b, _ in bans)
    return (_pc_add_months(today, min(a for a, _, _ in bans)),
            None if end >= _PC_PAUSE_MO_MAX else _pc_add_months(today, end),
            min(e for _, _, e in bans) or None)


def _pc_cap_rule(today):
    """The plan's capability cap, (start date, end date or None for good,
    highest ECI with 0 today's frontier, lift: 0 at once or the multiple of
    today's pace it rises at), or None: one cap from the first such phase's
    start to the last one's end, at the lowest level and slowest lift."""
    caps = []
    for i in range(1, int(st.session_state.get("pc_win_n", 0) or 0) + 1):
        a, b = _pc_phase_effect(i)[:2]
        if _pc_phase_kind(i) == "cap" and b > a:
            caps.append((a, b, *(st.session_state.get(f"pc_win{i}_{f}",
                                                      _PC_DEFAULTS[f"pc_win{i}_{f}"])
                                 for f in ("capeci", "lift"))))
    if not caps:
        return None
    end = max(c[1] for c in caps)
    rising = [m for *_, m in caps if m]
    return (_pc_add_months(today, min(c[0] for c in caps)),
            None if end >= _PC_PAUSE_MO_MAX else _pc_add_months(today, end),
            min(c[2] for c in caps), min(rising) if rising else 0)


def _pc_slow_args(tk_free, sched, review, limit, horizon, cap=None, lag=None):
    """What `_pc_takeoff_us` takes for the plan's slowed run, (cut schedule,
    years to run, review rule, AI limit, capability cap, deployment lag) in
    years from Takeoff's day, from `_pc_cut_schedule`, `_pc_ban_rule`,
    `_pc_ai_rule`, `_pc_cap_rule` and `_pc_lag_rule`; None when the plan has
    none of them. An allowed or
    capped ECI becomes a gain over today's frontier, and the run stops
    `_PC_CUT_RUN_PAST` after the chart's end, past which nothing reads it."""
    if sched is None and review is None and limit is None and cap is None and lag is None:
        return None

    def yrs(d):
        return max((d - tk_free['day']).days, 0) / 365.25
    rule = review and (yrs(review[0]), float(review[2]),
                       None if review[1] is None else yrs(review[1]))
    lagr = lag and (yrs(lag[0]), float(lag[2]), None if lag[1] is None else yrs(lag[1]))
    lim = limit and (yrs(limit[0]),
                     None if limit[2] is None
                     else float(limit[2] - np.median(tk_free['paths'][:, 0])),
                     None if limit[1] is None else yrs(limit[1]))
    capr = cap and (yrs(cap[0]),
                    float(cap[2] - np.median(tk_free['paths'][:, 0])) if cap[2] else 0.0,
                    None if cap[1] is None else yrs(cap[1]),
                    float(cap[3] * tk_free['ppy']) if len(cap) > 3 and cap[3] else None)
    end = (None if horizon is None else float(np.ceil(
        max((horizon - tk_free['day']).days / 365.25, 1.0) + _PC_CUT_RUN_PAST)))
    return sched, end, rule, lim, capr, lagr


def _pc_time_bought(base, plan, after):
    """One milestone's readings from its per-scenario dates with no plan and
    under the plan (years, inf never) and a date `after` in the same years:
    {'base', 'plan' (median dates), 'bought' (10th, 50th, 90th percentile of
    each scenario's own delay, inf where the plan's run never gets there),
    'p_base', 'p_plan' (share of scenarios later than `after`)}. A scenario
    that never arrives without the plan has no delay to read and is left out
    of 'bought'."""
    ok = np.isfinite(base)
    # A percentile that lands between a delay and a never is itself a never.
    delay = np.where(np.isfinite(plan[ok]), plan[ok] - base[ok], 1e9)
    qs = np.percentile(delay, (10, 50, 90)) if ok.any() else (np.inf,) * 3
    return {"base": float(np.median(base)), "plan": float(np.median(plan)),
            "bought": tuple(float(q) if q < 1e6 else np.inf for q in qs),
            "p_base": float(np.mean(~(base <= after))),
            "p_plan": float(np.mean(~(plan <= after)))}


def _pc_even_odds_start(starts, chances):
    """The latest start date at which a falling `chances` (0–1, one per
    date in `starts`) is still at least a half, linear between dates: (date,
    None), or (None, 'all') when every start shown keeps it and (None,
    'none') when none does."""
    c = np.asarray(chances, float)
    if (c >= 0.5).all():
        return None, "all"
    if c[0] < 0.5:
        return None, "none"
    i = int(np.argmax(c < 0.5))
    f = (c[i - 1] - 0.5) / max(c[i - 1] - c[i], 1e-12)
    return starts[i - 1] + (starts[i] - starts[i - 1]) * f, None


def _pc_tb_layout(fig):
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      hovermode="closest")
    return fig


# The plan's lanes: compute buildup, research, internal AI use, training and pace.
_PC_PLAN_LANE_COLORS = ('#1450A3', '#3A9D5D', '#E8871E', '#7B3FA0')

# The breakdown's leftover row: the gap the per-source medians don't cover.
_PC_WHY_OTHER = "Other: spread across simulated runs"


def _pc_cn_on_grid(cn, draw, grid, t_day, cn_ship, anchor_eci, offset=None, ramp=0.5,
                   domestic=None):
    """China's takeoff (`_cn_tk_run`) as the pause panel's sim returns it: its
    release-dated ECI per Pacing sample (`draw`, the row of China's takeoff
    each sample takes, whose US twin it races) on `grid` (years from China's anchor), and the sim's channels.
    A model released at t finished training `cn_ship` earlier, `t_day` years
    after the anchor is today; before today each path runs back on its own
    slope. `offset` (per sample) is the release-step scatter, phased in over
    `ramp` years as the sim does it. Channels: compute, innovation (own
    research at today's rate), speedup (what AI adds to it), diffusion (US
    software leaked or stolen), distillation, theft (stolen weights), level
    (the rest, so they sum to the path less `anchor_eci`), and with
    `domestic` ((years, share of each draw's compute growth domestic clusters
    alone would have had, draws x months)) compute_domestic."""
    years = cn["years"]
    u = np.asarray(grid, dtype=float)[None, :] - t_day - cn_ship
    u = np.broadcast_to(u, (len(draw), u.shape[1]))
    rows = np.asarray(draw)

    # Each channel's rate over its first half year, to run it back before
    # today: a rate read at a pause today then reads today's, not nothing.
    k_half = max(int(np.searchsorted(years, 0.5)), 1)

    def at(paths, back=None):
        x = np.clip(u, 0.0, years[-1]) / (years[1] - years[0])
        i = np.minimum(x.astype(int), len(years) - 2)
        f = x - i
        v = paths[rows[:, None], i] * (1 - f) + paths[rows[:, None], i + 1] * f
        if back is None:
            back = (paths[:, k_half] - paths[:, 0]) / years[k_half]
            return np.where(u < 0, back[rows, None] * u, v)
        return np.where(u < 0, paths[rows, :1] + back[rows, None] * u, v)
    traj = at(cn["paths"], cn["slope"])
    if offset is not None:
        traj = traj + np.asarray(offset)[:, None] * np.minimum(
            np.asarray(grid, dtype=float)[None, :] / max(ramp, 1e-9), 1.0)
    src = dict(cn["sources"])
    # Models deploy in steps, so compute and China's own research land in
    # jumps; read over one training-plus-validation cycle, a rate at an
    # instant (the pause) reads what the cycle delivers, not 0 between models.
    cycle = max(int(round(cn.get("cycle_months", 4))), 1)
    for key in ("Compute", "Own research"):
        v = np.pad(src[key], ((0, 0), (cycle, cycle)), mode="edge")
        k = np.ones(2 * cycle + 1) / (2 * cycle + 1)
        src[key] = np.apply_along_axis(lambda r: np.convolve(r, k, mode="valid"), 1, v)
    own = at(src["Own research"])
    # Own research at today's rate is innovation; what AI adds past it is the
    # speed-up (a shortfall while models wait to deploy falls to `level`).
    base = u * cn["inputs"]["innovation"][rows, None]
    chan = {"compute": at(src["Compute"]), "innovation": base,
            "speedup": np.where(u < 0, 0.0, np.maximum(own - base, 0.0)),
            "diffusion": at(src["US software leaked"]) + at(src["US software stolen"]),
            "distillation": at(src["Distillation"]), "theft": at(src["Weights stolen"])}
    if domestic is not None:
        share = np.asarray(domestic[1], dtype=float)
        # Before today the share holds at today's.
        chan["compute_domestic"] = chan["compute"] * np.clip(
            at(share, back=np.zeros(len(share))), 0.0, 1.0)
    chan["level"] = traj - anchor_eci - sum(v for k, v in chan.items()
                                            if k != "compute_domestic")
    return traj, chan


_PC_LEAD = ("**If the US pauses, what does it buy, and when does China catch up?** "
            "A pause can stop three different things: compute buildup, algorithmic "
            "research, or the labs' own use of AI to do AI research. Pick one in the "
            "plan below; China's levers are in the sidebar.")

# Steps Pacing's loading pill walks through, each (share done, text).
_PC_LOADING_STEPS = (
    (0.15, "running the US through the Takeoff model"),
    (0.55, "running China's takeoff beside it"),
    (0.85, "drawing the cards and charts"),
)
def _pc_loading_start():
    """On a rerun whose Pacing settings differ from the last one drawn (a
    new plan, a lever, the first visit), a pill pinned over the page
    (`.st-key-pc_plan_pill`; the first load's own pill when that is up) that
    `_pc_loading` steps and the dispatch clears. A rerun that changes no
    setting, such as a section opening, draws none."""
    store = run_state.get()
    store["pc_loading"] = None     # this run's (slot, progress bar); the dispatch clears it
    sig = tuple(st.session_state.get(k, _PC_DEFAULTS[k]) for k in _PC_RESET_KEYS)
    if st.session_state.get("_pc_drawn") == sig:
        return
    st.session_state["_pc_drawn"] = sig
    if store.get("boot_pill") is not None:
        store["pc_loading"] = (None, store["boot_pill"])
    else:
        slot = st.empty()
        store["pc_loading"] = (slot, slot.container(key="pc_plan_pill").progress(0.0))
    _pc_loading(0)


def _pc_loading(step):
    """Move this rerun's loading pill, if it has one, to `_PC_LOADING_STEPS[step]`."""
    pill = run_state.get().get("pc_loading")
    if pill is not None:
        share, text = _PC_LOADING_STEPS[step]
        pill[1].progress(
            share, text=f"**Updating the pacing projection, step {step + 1} of "
                        f"{len(_PC_LOADING_STEPS)}:** {text}…")


def _pc_loading_done():
    """Clear this rerun's loading pill."""
    pill = run_state.get().pop("pc_loading", None)
    if pill is not None and pill[0] is not None:
        pill[0].empty()


# How much the crossing leans on the scale-dependent share (Takeoff, Advanced):
# China's crossing at the defaults with no pacing, at that share's median and
# its 80% edges. Measured, not computed live: `python scale_sens.py --write`
# rewrites the next line (a step of the data refresh, update_data.md).
_PC_SCALE_SENS_AT = {"measured": "Dec 2026", 22: "by end-2031 in 23% of samples", 50: "by end-2031 in 17% of samples", 78: "by end-2031 in 11% of samples"}
_PC_SCALE_SENS = (
    " The date leans on one judgment, the share of algorithm gains that pay off "
    "only at scale (Takeoff, Advanced; 50%): at the defaults with no pacing, "
    f"China catches the US {_PC_SCALE_SENS_AT[50]} at 50%, {_PC_SCALE_SENS_AT[22]} "
    f"at 22%, and {_PC_SCALE_SENS_AT[78]} at 78%, the edges of its 80% range "
    f"(set for both countries; measured {_PC_SCALE_SENS_AT['measured']}).")


# ── The pause panel's computation stages (`_pc_render_us_pause` draws them) ──
# Each keeps its random draws in the panel's order: the US pace (`_pc_us_climb`), the US
# start (`_PcUsPath`), the usable share of each site abroad and the domestic pace
# (`_pc_china_compute`), then the China sim.

def _pc_yrs_after(d, anchor):
    """Years from `anchor` to `d`, 0 for a date before it."""
    return max((d - anchor).days, 0) / 365.25


def _pc_pause_clocks(timing_label, run_days, pause_d):
    """The lockstep milestone offsets: each side's events move to the sidebar's *Date points
    at* together, so the US-China gap never depends on it. The pause is a run-finished
    date; China's ECI data are release dates; a release comes each side's own
    trained-to-release lag after its run."""
    shift = _dc_timing_shift(timing_label, run_days)
    us_lag_d, cn_lag_d = _ship_lag("us"), _ship_lag("cn")

    def to_ms(lag):
        return lag if timing_label == _PC_TIMING_RELEASE else shift - run_days
    off_us = timedelta(days=to_ms(us_lag_d))              # US trained events
    return SimpleNamespace(
        us_lag_d=us_lag_d, cn_lag_d=cn_lag_d, off_us=off_us,
        off_us_rel=off_us - timedelta(days=us_lag_d),     # US release dates
        off_cn=timedelta(days=to_ms(cn_lag_d) - cn_lag_d),  # China release dates
        d_pause_v=pause_d + off_us)


def _pc_plan_levers(today, pace, review, limit, cap, lag=None):
    """The plan's compute changes as chart rules [(date, label)], whether the plan does
    nothing at all, and what the Takeoff rerun is under, in words, or None."""
    spans = _pc_cut_spans(today)
    ends = {_PC_RESEARCH: "research resumes", _PC_FREEZE: "buildup resumes"}
    rules = [r for a, b, kept in spans for r in (
        [(a, _pc_uses_label(kept))]
        + ([(b, ends.get(kept, "R&D compute restored"))] if b else []))]
    no_pace = (pace >= 1 and not _pc_pace_windows(today) and not spans
               and review is None and limit is None and cap is None and lag is None)
    kinds = {k for _, _, k in spans}
    lever = (" and ".join(n for n, on in (
        ("compute freeze", _PC_FREEZE in kinds), ("research pause", _PC_RESEARCH in kinds),
        ("compute cut", kinds - {_PC_FREEZE, _PC_RESEARCH}), ("RSI ban", review),
        ("AI R&D ban", limit), ("deployment lag", lag), ("capability cap", cap))
        if on) or None)
    if lever and " and " in lever:      # two or more levers read as the plan
        lever = "plan"
    return SimpleNamespace(spans=spans, rules=rules, no_pace=no_pace, lever=lever)


def _pc_supply_cuts(today, lv, end):
    """Each lever's date, and the share of China's domestic compute growth to `end` each
    chip-supply lever removes; the DUVi policies and the slider compound."""
    duv_cut = (_duv_policy_cut(today, end, ban_imports=lv.duv_ban,
                               decay=(lv.duv_decay / 100.0 if lv.duv_service
                                      else 0.0), growth=lv.duv_growth,
                               wafer=lv.duv_wafer / 100.0) or 0.0)
    d_smug = _pc_when_date(lv.smug_when, today)
    d_legal = _pc_when_date(lv.legal_when, today)
    grow = dict(legal_growth=lv.legal_growth / 100.0,
                smug_growth=lv.smug_growth / 100.0)
    smug_cut = _cn_src_channel_cut(d_smug, end,
                                   {"smuggled": lv.cut_smuggling / 100.0},
                                   **grow)
    legal_cut = _cn_src_channel_cut(d_legal, end,
                                    {"legal": lv.cut_legal / 100.0}, **grow)
    d_hbm = _pc_when_date(lv.hbm_when, today)
    hbm_g = (_cn_src_channel_cut(d_hbm, end, {"domestic": _PC_HBM_CUT},
                                 **grow)
             if lv.hbm_ctl else 0.0)
    dom_slow_pct = int(round(100 * (1 - (1 - lv.dom_slow_user / 100.0)
                                    * (1 - duv_cut) * (1 - smug_cut)
                                    * (1 - legal_cut) * (1 - hbm_g))))
    duv_names = " and ".join(n for n, on in (("import", lv.duv_ban),
                                             ("servicing", lv.duv_service)) if on)
    supply = ([(f"the DUVi {duv_names} ban"
                + ("s" if lv.duv_ban and lv.duv_service else ""), duv_cut)]
              if duv_names else [])
    if lv.cut_smuggling:
        supply.append((f"a {lv.cut_smuggling}% smuggling cut", smug_cut))
    if lv.cut_legal:
        supply.append(("stopping legal sales" if lv.cut_legal >= 100
                       else f"a {lv.cut_legal}% legal-sales cut", legal_cut))
    if lv.hbm_ctl:
        supply.append(("the HBM controls", hbm_g))
    return SimpleNamespace(
        d_smug=d_smug, d_legal=d_legal, d_hbm=d_hbm, grow=grow,
        dom_slow_pct=dom_slow_pct, supply=supply,
        supply_txt=", ".join(f"{c:.0%} from {n}" for n, c in supply),
        d_dist=_pc_when_date(lv.dist_when, today),
        d_leak=_pc_when_date(lv.leak_when, today),
        d_sec=_pc_when_date(lv.sec_when, today),
        d_theft=_pc_when_date(lv.theft_when, today),
        d_wt=_pc_when_date(lv.wt_when, today),
        sec_dist=lv.sec_sched and lv.sec_on != "US software only",
        sec_leak=lv.sec_sched and lv.sec_on != "Distillation only",
        d_vendor=_pc_when_date(lv.vendor_when, today),
        d_remote=_pc_when_date(lv.remote_when, today))


def _pc_china_rates(cc_rows, cn_fr, inno, payoff_label, cn_run_mo, us_run_mo):
    """What compute buys (`a_partial`, ECI per 10x) and China's algorithmic band, sized as
    on the China tab (`_cc_cn_channels`, the measured bands the fallback).

    A longer Chinese run is a one-off level move, not a faster rate: x(L/L_us) the compute
    in one model lifts China's whole path by `cn_gain` and shifts it right by `cn_extra`
    years, read off the same sampled paths against a bar lowered by `cn_gain`."""
    a_fit, b_algo, us_rate24 = _pc_payoff_fit(cc_rows)
    a_partial = _pc_compute_payoff(a_fit, us_rate24,
                                   _PC_PAYOFF_OPTIONS[payoff_label])
    cn_gain = a_partial * float(np.log10(cn_run_mo / us_run_mo))
    cn_extra = (cn_run_mo - us_run_mo) * 30.44 / 365.25
    us_algo, _, _ = _cc_iso_compute_rate(cc_rows, 'United States of America')
    cn_algo, _, _ = _cc_iso_compute_rate(cc_rows, 'China')
    if us_algo is None or cn_algo is None:
        a_lo = a_mid = a_hi = b_algo
    else:
        a_lo, a_hi = min(us_algo, cn_algo), max(us_algo, cn_algo)
        a_mid = cn_algo
    ch = _cc_cn_channels(cc_rows, cn_fr, a_partial)
    if ch:
        a_lo, a_mid, a_hi = ch['algo']
        inno = ch['inno']
    return SimpleNamespace(b_algo=b_algo, a_partial=a_partial, cn_gain=cn_gain,
                           cn_extra=cn_extra, a_lo=a_lo, a_mid=a_mid, a_hi=a_hi,
                           ch=ch, inno=inno)


def _pc_us_climb(today, run_days, us_steps, us_fr, b_algo, a_partial, n_s):
    """The US compute-derived climb: (China tab's pace check, the US cluster fit, per-sample
    compute growth or None, ECI/yr, per-sample ECI/yr). The fit is the sidebar-pooled US
    series (`us_steps`), else the single-site country fit; its growth is sigma-sampled and
    scaled by the China tab's US calibration, so the climb fits the US frontier's history."""
    plan_end = today + timedelta(days=_DC_CTY_PLAN_HORIZON_DAYS)
    chk_pace = _cc_country_pace_check(today)
    us_fit = None
    if us_steps:
        us_fit = _dc_cty_fit(us_steps, since=_DC_DEFAULTS["dc_cty_since"],
                             t_end=plan_end)
    if us_fit is None:
        us_fit = chk_pace.get(_DC_CTY_US)
    if us_fit is not None:
        g_s = np.maximum(
            np.random.normal(us_fit['g'], us_fit['sigma_g'], n_s), 0.05)
        _, g_lo, g_hi = _cc_us_compute_band(
            today, datetime(2029, 12, 31),
            'train_flop_6mo' if run_days == _DAYS_6MO else 'train_flop',
            run_days)
        k_us = _cc_rate_calibration(
            us_fr, b_algo + a_partial * 0.5 * (g_lo + g_hi))
        us_rate = k_us * (b_algo + a_partial * us_fit['g'])
        us_rate_s = np.maximum(k_us * (b_algo + a_partial * g_s), 1.0)
    else:
        g_s = None
        us_rate = _cc_frontier_eci_slope(us_fr, datetime(2024, 1, 1)) or 15.0
        us_rate_s = np.full(n_s, us_rate)
    return chk_pace, us_fit, g_s, us_rate, us_rate_s


class _PcUsPath:
    """The US frontier China is raced against, per sample (n_s rows), at years from China's
    anchor on the plan's paced clock (`_pc_paced_clock`). With a Takeoff run (`tk`) each
    sample follows its scenario (`draw`), so automated coding and RSI speed the US up as on
    Takeoff; without one, the compute-derived straight climb from `us_best` at `us_rate_s`,
    each start drawn across `us_half`. `tk_free` is the run with no lever. The bar is the
    trained frontier (`us_dt` counts from `us_best`'s release plus the ship lag); the
    released one trails it by `ship`, and a China release at t meets the US as of `cn_ship`
    earlier, so every crossing is trained against trained."""

    def __init__(self, *, tk, tk_free, draw, t_day, us_best, us_half, us_rate_s, us_dt,
                 ship, cn_ship, t_pause_s, pace, pace_wins, n_s):
        self.tk, self.tk_free, self.draw, self.t_day = tk, tk_free, draw, t_day
        self.us_best, self.us_rate_s, self.us_dt = us_best, us_rate_s, us_dt
        self.ship, self.cn_ship, self.n_s = ship, cn_ship, n_s
        self.t_pause_s, self.pace, self.pace_wins = t_pause_s, pace, pace_wins
        self.start = (np.random.uniform(-us_half, us_half, n_s)
                      if tk is None and us_half > 0 else np.zeros(n_s))
        self._eci_memo = {}

    def clock(self, t):
        """Years of US progress made by `t` under the plan."""
        return _pc_paced_clock(t, float(self.t_pause_s[0]) if self.pace_wins
                               else self.t_pause_s[:, None], self.pace, self.pace_wins)

    def trained_unpaced(self, t):
        """Trained US frontier at `t` (n_s, m), unpaced."""
        t = np.asarray(t, dtype=float)
        if self.tk is None:
            return (self.us_best[1] + self.start[:, None]
                    + self.us_rate_s[:, None] * (t + self.us_dt))
        return _pc_tk_interp(self.tk, self.draw, t - self.t_day)

    def trained_free(self, t):
        """`trained_unpaced` with no R&D compute cut either."""
        if self.tk is self.tk_free:
            return self.trained_unpaced(t)
        return _pc_tk_interp(self.tk_free, self.draw,
                             np.asarray(t, dtype=float) - self.t_day)

    def path(self, grid):
        """(trained, released) US frontier on `grid`, paced."""
        t = np.broadcast_to(np.asarray(grid, dtype=float), (self.n_s, len(grid)))
        trained = self.trained_unpaced(self.clock(t))
        released = np.minimum(self.trained_unpaced(self.clock(t - self.ship)), trained)
        return trained, released

    def path_cn(self, grid):
        """`path` as a China release at `grid` meets it: the US as of that model's
        training run finishing."""
        return self.path(np.asarray(grid, dtype=float) - self.cn_ship)

    def path_free_cn(self, grid):
        """`path_cn` with the US unpaced and uncut."""
        t = np.broadcast_to(np.asarray(grid, dtype=float) - self.cn_ship,
                            (self.n_s, len(grid)))
        trained = self.trained_free(t)
        return trained, np.minimum(self.trained_free(t - self.ship), trained)

    def eci_cn(self, x):
        """The paced US's trained ECI at China's release time `x`, in years of Takeoff's
        trend (`tk['ppy']`), memoized by month."""
        k = round(x * 12.0)
        if k not in self._eci_memo:
            self._eci_memo[k] = self.trained_unpaced(self.clock(
                np.full((self.n_s, 1), k / 12.0 - self.cn_ship)))[:, 0] / self.tk['ppy']
        return self._eci_memo[k]


def _pc_diff_flow(us, leak_absorb, t_leak, leak_keep, sec, sec_leak, vend=None):
    """Diffusion at year t: the methods that reached China over the absorption window before
    it, each moment's US pace (a paced US makes fewer) times the share the leak (and, with
    `sec_leak`, the defenses `sec`, and a vendor cutoff `vend`) lets through, averaged
    over the window. One window for
    both, so a pause and a leak cut never stack into a faster drop than either alone. With
    a Takeoff path the pace is the US's own ECI/yr against its trend."""
    def flow(t):
        a = max(leak_absorb, 1.0 / 12.0)
        if us.tk is not None:
            e = np.linspace(t - a, t, max(int(round(a * 12)), 1) + 1)
            c = np.array([us.eci_cn(x) for x in e])
            mid = 0.5 * (e[1:] + e[:-1])
            w = (np.where(mid >= t_leak, leak_keep, 1.0)
                 * (sec(mid) if sec_leak else 1.0)
                 * (vend(mid) if vend is not None else 1.0))
            return np.maximum(np.sum(np.diff(c, axis=0) * w[:, None], axis=0)
                              / a, 0.0)
        clk = lambda x: float(_pc_paced_clock(
            x - us.cn_ship, float(us.t_pause_s[0]), us.pace, us.pace_wins))
        if not sec_leak and vend is None:
            lo, cut = t - a, min(max(t_leak, t - a), t)
            return ((clk(cut) - clk(lo))
                    + leak_keep * (clk(t) - clk(cut))) / a
        e = np.linspace(t - a, t, max(int(round(a * 12)), 1) + 1)
        c = np.array([clk(x) for x in e])
        mid = 0.5 * (e[1:] + e[:-1])
        w = (np.where(mid >= t_leak, leak_keep, 1.0) * (sec(mid) if sec_leak else 1.0)
             * (vend(mid) if vend is not None else 1.0))
        return float(np.sum(np.diff(c) * w)) / a
    return flow


def _pc_theft_terms(cap_now, b_algo, a_partial, g_s, us_rate, lv, cuts, anchor_d, sec):
    """(compute gap in OOM, US software share of its ECI growth, the sim's `theft_soft`,
    `theft_weights`). The software share is the algorithmic term of the US build-up rate;
    the gap is today's largest trainable runs, the US against all China can use."""
    us_c, cn_c = (cap_now.get(k) for k in (_DC_CTY_US, _DC_CTY_CN_ACCESS))
    gap_oom = (float(np.log10(us_c[1] / cn_c[1]))
               if us_c and cn_c and cn_c[1] > 0 else 0.0)
    theft_soft = theft_wt = None
    soft = np.clip(b_algo / np.maximum(b_algo + a_partial * g_s, 1e-9)
                   if g_s is not None else b_algo / max(us_rate, 1e-9),
                   0.0, 1.0)
    if lv.theft_soft:
        x = lv.theft_share / 100.0
        theft_soft = (_pc_yrs_after(cuts.d_theft, anchor_d), x,
                      a_partial * max(gap_oom, 0.0),
                      a_partial * float(np.log10(1.0 + x * (lv.theft_realloc
                                                            - 1.0))),
                      soft)
        if cuts.sec_leak:
            theft_soft = theft_soft + (sec,)
    if lv.theft_weights:
        theft_wt = (_pc_yrs_after(cuts.d_wt, anchor_d),
                    lv.wt_mode == "Ongoing")
    return gap_oom, soft, theft_soft, theft_wt


def _pc_china_compute(today, anchor_d, lv, cuts, chk_pace, a_partial, n_s, t_today, g_mid):
    """China's training-compute band under the chip levers: the band (`g_lo`, `g_hi`), its
    compute mix (`mix`) and the supply cut by year (`sup`), the remote-access cut's setback
    (`comp_dead`) or pace change (`comp_slow`), and the domestic-only shadow the breakdown
    prices access abroad by (`comp_shadow`).

    The domestic-growth slider comes off the domestic component of both bands, so the
    export-control band keeps the abroad excess; without a catalogued domestic pace the
    whole band takes it. The domestic counterfactual and its draws (each run's usable share
    of the Johor campus, `_DC_CN_USABLE`, and the domestic pace) are made whether or not
    remote access is cut, so the slider leaves the other draws unchanged. A cut never
    bites before its date.

    A cut of share s leaves each run the larger of (1 - s) of what it could use abroad and
    its domestic cluster: the setback is the smaller of -log10(1 - s) and the gap to
    domestic, over when whichever of the two regains the old level first, and a run that
    fell to domestic takes its place in the domestic band after. At s = 1 that is the fall to domestic
    alone (`test_part_remote_cut_sets_back_less_than_a_full_one`)."""
    g_lo_eff, g_hi_eff = _cc_cn_band()
    # The DUVi cuts go year by year, so a cut that binds in the 2030s costs nothing sooner.
    duv_path = _duv_cut_path(
        range(today.year, _CN_SRC_EXT_LAST + 1), lv.duv_ban,
        lv.duv_decay / 100.0 if lv.duv_service else 0.0, lv.duv_growth,
        lv.duv_wafer / 100.0)
    mix = dict(smug_cut=lv.cut_smuggling / 100.0, smug_start=cuts.d_smug,
               legal_cut=lv.cut_legal / 100.0, legal_start=cuts.d_legal,
               remote_cut=cuts.d_remote if lv.cut_remote else None,
               remote_share=lv.cut_remote / 100.0,
               dom_cut=lv.dom_slow_user / 100.0, dom_cut_path=duv_path,
               hbm_cut=_PC_HBM_CUT if lv.hbm_ctl else 0.0, hbm_start=cuts.d_hbm,
               **cuts.grow)
    sup = _cn_src_supply_cut(
        today, anchor_d,
        {k: v for k, v in mix.items()
         if k not in ("remote_cut", "remote_share", "dom_cut")})

    def regrow_end(t0, oom, g):
        """When a domestic buildout growing g x (1 - supply cut) OOM/yr has
        regrown `oom` (scalar or per run) from year `t0`."""
        ts = t0 + np.arange(1, 60 * 52 + 1) / 52.0
        lvl = np.cumsum([g * (1.0 - sup(t)) / 52.0 for t in ts])
        return ts[np.minimum(np.searchsorted(lvl, np.asarray(oom)),
                             len(ts) - 1)]

    dom_keep = 1.0 - lv.dom_slow_user / 100.0
    comp_dead, comp_slow, dlvl_oom, g_dom = None, None, 0.0, None
    g_dom_lo = g_dom_hi = None
    comp_shadow = None
    t_cut_r = _pc_yrs_after(cuts.d_remote, anchor_d)
    chk_dom = chk_pace.get(_DC_CTY_CN_DOMESTIC)
    if chk_dom is not None:
        ser = _dc_series_for_metric(datasets.dc_all(), 'train_flop')
        cty = {dc['name']: _dc_site_country(dc) for dc in datasets.dc_all()}
        grp = _dc_country_groups(ser, cty, 'abroad')

        def cur_level(names, share=None):
            vals = [v for d, v, *_ in
                    _dc_country_steps(ser, names, 'site', {}, share)
                    if d <= today and v > 0]
            return vals[-1] if vals else None

        acc_names = grp.get(_DC_CTY_CN_ACCESS, [])
        rest = cur_level([n for n in acc_names if n not in _DC_CN_USABLE])
        acc = np.full(n_s, rest or 0.0)
        for site, med in _DC_CN_USABLE.items():
            raw = cur_level([site], share=1.0) if site in acc_names else None
            if raw:
                f = 1.0 / (1.0 + np.exp(-(np.log(med / (1.0 - med))
                                          + _DC_CN_USABLE_LOGIT_SD
                                          * np.random.normal(size=n_s))))
                acc = np.maximum(acc, f * raw)
        dom = cur_level([n for n in ser if cty.get(n) == _DC_CTY_CN])
        g_dom = max(chk_dom['g'], 0.05)
        g_dom_hi = min(g_hi_eff, g_dom)
        g_dom_lo = min(g_lo_eff, g_dom_hi)
        if dom_keep < 1.0:
            g_hi_eff = max(g_hi_eff - g_dom_hi * (1.0 - dom_keep), 0.0)
            g_lo_eff = max(g_lo_eff - g_dom_lo * (1.0 - dom_keep), 0.0)
            g_dom_hi *= dom_keep
            g_dom_lo *= dom_keep
            # Floored so the regrowth window stays finite.
            g_dom = max(g_dom * dom_keep, 0.01)
        dlvl_today = (np.maximum(np.log10(np.maximum(acc, dom) / dom), 0.0)
                      if dom else np.zeros(n_s))
        comp_shadow = (a_partial * g_dom_hi,
                       (t_today, regrow_end(t_today, dlvl_today, g_dom))
                       if dlvl_today.any() else None)
        dom_draw = a_partial * _pc_tri(g_dom_lo, g_dom_hi, n_s)
        if lv.cut_remote:
            share = lv.cut_remote / 100.0
            t0 = max(t_cut_r, t_today)
            # OOM the cut takes off the run abroad; the gap to domestic is today's,
            # widened by how far the two paces diverge before the cut bites.
            lost = -np.log10(1.0 - share) if share < 1.0 else np.inf
            gap = np.maximum(dlvl_today + (g_mid - g_dom)
                             * max(t_cut_r - t_today, 0.0), 0.0)
            if share < 1.0:
                # Only the runs that fall to domestic change pace: each keeps its
                # place in the band, mapped onto the domestic one.
                width = g_hi_eff - g_lo_eff
                k = (g_dom_hi - g_dom_lo) / width if width > 1e-6 else 0.0
                at_lo = g_dom_lo if width > 1e-6 else 0.5 * (g_dom_lo + g_dom_hi)
                falls = lost >= gap
                comp_slow = (t_cut_r,
                             np.where(falls, a_partial * (at_lo - k * g_lo_eff), 0.0),
                             np.where(falls, k, 1.0))
            elif t_cut_r <= t_today:
                g_lo_eff, g_hi_eff = g_dom_lo, g_dom_hi
            else:
                # Export-control band until the cut, domestic band after.
                comp_slow = (t_cut_r, dom_draw)
            if dlvl_today.any():
                dlvl_oom = np.minimum(lost, gap)
                comp_dead = (t0, np.minimum(regrow_end(t0, gap, g_dom),
                                            t0 + lost / max(g_mid, 1e-9)))
    elif dom_keep < 1.0:
        g_lo_eff, g_hi_eff = g_lo_eff * dom_keep, g_hi_eff * dom_keep
    return SimpleNamespace(g_lo=g_lo_eff, g_hi=g_hi_eff, mix=mix, sup=sup,
                           comp_dead=comp_dead, comp_slow=comp_slow, dlvl_oom=dlvl_oom,
                           g_dom_lo=g_dom_lo, g_dom_hi=g_dom_hi, comp_shadow=comp_shadow,
                           t_cut_r=t_cut_r, chk_dom=chk_dom, g_regrow=g_dom)


def _pc_run_length_paths(years, traj, grid_yrs, level_s, us_path_cn, cn_gain, cn_extra,
                         longer):
    """The crossing with China's longer run (`longer`): its model lands `cn_extra` later and
    `cn_gain` higher, so its path at s meets the US bar at s + cn_extra; read off the same
    sampled paths, so the comparison is paired. Returns (years, paths, grid, bar)."""
    if not longer:
        return years, traj, grid_yrs, level_s
    years = _pc_cross_years(
        traj, grid_yrs, us_path_cn(grid_yrs + cn_extra)[0] - cn_gain) + cn_extra
    return years, traj + cn_gain, grid_yrs + cn_extra, level_s - cn_gain


def _pc_crossing_stats(years):
    """(share of samples crossing, whether the cards date a crossing, years with
    never-crossed as inf). Percentiles run over every sample, a never-crossed one past the
    window, so a moving bar some samples never catch does not bias dates early; the cards
    need half the samples to cross."""
    yr_ok = years[np.isfinite(years)]
    share_x = len(yr_ok) / len(years)
    return (share_x, share_x > 0.5 and len(yr_ok) >= 100,
            np.where(np.isfinite(years), years, np.inf))


def _pc_milestone_years(us, traj, grid_yrs, us_tr_grid):
    """Per milestone, (level per sample, US years, China years) from China's anchor, both
    trained models, inf when not in the window; and the medians the chart marks,
    {name: (years, ECI)} for the US and for China. The US takes its Takeoff scenario's own
    date run through the pacing clock, so unpaced it is Takeoff's date exactly
    (`test_unpaced_us_milestones_match_takeoff`); China first reaches the ECI that scenario
    had there; ultraintelligence is Takeoff's threshold (`_tk_ultra_eci`)."""
    tk, n_s = us.tk, us.n_s
    ms_levels = {}
    if tk is not None:
        ms_levels["automated coder"] = tk["coder"][us.draw]
        ms_levels["RSI"] = tk["rsi"][us.draw]
    ms_levels["ultraintelligence"] = np.full(n_s, tk["ultra"] if tk is not None
                                             else _tk_ultra_eci())
    ms_years = {}
    g0 = grid_yrs - grid_yrs[0]
    # Years of Takeoff progress each sample's paced US has made at each grid point.
    us_prog = (us.clock(np.broadcast_to(grid_yrs, (n_s, len(grid_yrs)))) - us.t_day
               if tk is not None else None)
    for name, lvl in ms_levels.items():
        lv_ = np.nan_to_num(lvl, nan=np.inf)
        yc = np.nan_to_num(_pc_cross_years(traj, g0, lv_) + grid_yrs[0], nan=np.inf)
        if tk is not None:
            w = np.nan_to_num(np.asarray(tk["when"][name], float)[us.draw], nan=np.inf)
            yu = _pc_cross_years(us_prog, g0, w) + grid_yrs[0]
        else:
            yu = _pc_cross_years(us_tr_grid, g0, lv_) + grid_yrs[0]
        ms_years[name] = (lvl, np.nan_to_num(yu, nan=np.inf), yc)
    us_ms, cn_ms = {}, {}
    for name in _PC_MS_SYMBOL:
        if name not in ms_years:
            continue
        lvl, yu, yc = ms_years[name]
        for out, y in ((us_ms, yu), (cn_ms, yc)):
            ym = float(np.percentile(y, 50))
            if np.isfinite(ym):
                out[name] = (ym, float(np.nanmedian(lvl)))
    return ms_years, us_ms, cn_ms


def _pc_compute_info(*, today, pause_d, horizon, caps, caps_now, cc, cr, lv, us_fit,
                     pace, pace_wins, anchor_d, t_pause_s, t_today, g_mid, g_dom_ref,
                     cross_label):
    """What the compute ratios, the compute mix and the lead card read
    (`_pc_ratio_paths`): levels at the pause, the paces after it with these levers and with
    none, the mix, and the plan's clock in years from today for the trained run."""
    cut_in = bool(lv.cut_remote) and cc.t_cut_r <= max(float(np.median(t_pause_s)),
                                                       t_today)
    use_dom = cut_in and lv.cut_remote >= 100

    def cn_use(at):
        """The largest run China can use among the readings `at`: what a remote cut
        already in force leaves abroad, or its domestic cluster if larger."""
        acc, dom = at.get(_DC_CTY_CN_ACCESS), at.get(_DC_CTY_CN_DOMESTIC)
        if not cut_in:
            return acc
        if use_dom or acc is None:
            return dom
        left = tuple(v * (1.0 - lv.cut_remote / 100.0) for v in acc)
        return left if dom is None else tuple(max(a, d) for a, d in zip(left, dom))
    # The domestic pace as the sim runs it, unslowed: capped by the export-control band,
    # mid-band.
    g_dom_base = None
    if cc.chk_dom is not None:
        lo, hi = _cc_cn_band()
        hi = min(hi, max(cc.chk_dom['g'], 0.05))
        g_dom_base = 0.5 * (min(lo, hi) + hi)
    # China's runs grow at one pace from the pause, so the supply cut is averaged from the
    # pause to the horizon.
    h = horizon if horizon is not None else _PC_HORIZON
    ts = np.linspace((pause_d - anchor_d).days / 365.25,
                     max((h - anchor_d).days / 365.25,
                         (pause_d - anchor_d).days / 365.25 + 0.1), 24)
    sup_avg = float(np.mean([cc.sup(t) for t in ts]))
    return {
        'us': caps.get(_DC_CTY_US),
        'cn_use': cn_use(caps), 'cn_use_now': cn_use(caps_now or {}),
        'cn_dom': caps.get(_DC_CTY_CN_DOMESTIC),
        'g_use': 0.5 * (cc.g_lo + cc.g_hi) - g_dom_ref * sup_avg,
        'g_dom': (0.5 * (cc.g_dom_lo + cc.g_dom_hi) * (1.0 - sup_avg)
                  if cc.g_dom_hi is not None else None),
        'g_use_base': g_mid,
        'g_dom_base': g_dom_base,
        'base_cn_use': caps.get(_DC_CTY_CN_ACCESS),
        'a_partial': cr.a_partial,
        'levers': bool(lv.cut_remote or lv.duv_ban or lv.duv_service
                       or lv.dom_slow_user or lv.cut_smuggling or lv.cut_legal
                       or lv.hbm_ctl),
        'mix': cc.mix,
        'now': caps_now or {},
        'today': today, 'pause_d': pause_d, 'use_dom': use_dom,
        'horizon': horizon if horizon is not None else _PC_HORIZON,
        # The US clusters' own pace (log10/yr): capacity keeps growing through a pause; the
        # run actually trained does not.
        'g_us': us_fit['g'] if us_fit else None, 'pace': pace,
        'windowed': bool(pace_wins),
        'clock': (lambda t: float(_pc_paced_clock(
            t, max((pause_d - today).days / 365.25, 0.0), pace,
            [((a - today).days / 365.25, (b - today).days / 365.25, p)
             for a, b, p in _pc_pace_windows(today)]))),
        'buildup': _pc_buildup_clock(today),
        # The crossing card's date, so the table's column names it alike.
        'cross_label': cross_label,
    }


def _pc_series_shift(series, days_of):
    """`series` with each site's points moved `days_of(name)` days later."""
    return {n: {**v, 'pts': [(d + timedelta(days=days_of(n)), val)
                             for d, val in v['pts']]}
            for n, v in series.items()}


def _pc_series_on_clock(series, shift_days, timing_label, run_days, country_of):
    """`series` on the sidebar's *Date points at*, as the Data Centers tab dates it; a
    release comes each side's own trained-to-release lag after the run, China's for
    mainland sites and the ones abroad its labs use."""
    if not shift_days:
        return series

    def days_of(n):
        if timing_label != _PC_TIMING_RELEASE:
            return shift_days
        cn = country_of.get(n) == _DC_CTY_CN or n in _DC_CN_ACCESS_ABROAD
        return run_days + _ship_lag("cn" if cn else "us")
    return _pc_series_shift(series, days_of)


def _pc_race_records(rows, grid, traj, threshold, today, years, horizon):
    """Per entity, when it first mounts a run of `threshold`: the plan's own crossing
    (`_pc_plan_crossing`), the projection's median and 80% range (`_pc_crossing_idx`), its
    chance by the horizon and by each year-end in `years`; already-crossed first, then by
    median date."""
    recs = []
    for label, kind, steps, names in rows:
        plan_d, plan_via = _pc_plan_crossing(steps, threshold)
        idx = _pc_crossing_idx(traj[label], threshold)
        recs.append({
            'label': label, 'kind': kind, 'plan': plan_d, 'via': plan_via,
            'crossed': plan_d is not None and plan_d <= today,
            'med': _pc_idx_date(idx, grid, 50),
            'lo': _pc_idx_date(idx, grid, 10),
            'hi': _pc_idx_date(idx, grid, 90),
            'share': float((idx < len(grid)).mean()),
            'p_by': {yr: float((idx <= bisect.bisect_right(
                         grid, datetime(yr, 12, 31)) - 1).mean())
                     for yr in years},
        })
    recs.sort(key=lambda r: (
        (0, r['plan']) if r['crossed'] else
        (1, r['med'] or horizon + timedelta(days=1)), -r['share']))
    return recs


def _pc_why_rates(chan, grid0, t_pause, t_cross, cn_run_mo, us_run_mo, cn_gain):
    """The breakdown's sources: (accumulated ECI paths, (rate at the pause, at the
    crossing), ECI closed between them), each by source (`_pc_rate_at`, `_pc_at_years`).
    With a domestic-only shadow compute splits into domestic and abroad, a counterfactual
    with no rate of its own; a speed-up China never reached is dropped; a longer Chinese
    run adds its one-off lift."""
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
        del after['speedup'], rates['speedup']
    if cn_run_mo != us_run_mo:
        after['run'] = cn_gain
    return cum, rates, after
