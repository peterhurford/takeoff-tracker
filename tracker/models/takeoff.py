"""The app's side of the Takeoff model: settings, calibration from the evidence, the ladder,
workforce and compute inputs (the simulation is `takeoff_model.py`; docs/takeoff.md)."""

from datetime import datetime, timedelta
from pathlib import Path
import calendar
import functools
import hashlib
import re
import statistics

import numpy as np
import streamlit as st

import takeoff_model as takeoff

from tracker import datasets
from tracker.config import N_SAMPLES
from tracker.dates import _today
from tracker.fmt import _pc_span
from tracker.stats import _inv_logit, _logit, fit_line
from tracker.data.eci import _eci_mtime, load_eci_compute, load_eci_frontier
from tracker.data.rsi import (
    _rsi_al5_gap_shape, _rsi_al5_lag, _RSI_AL5_TARGET, _rsi_auto_fit, _rsi_auto_level_fit,
    _rsi_auto_start, _RSI_DIR_TARGET, _rsi_experiment_window, _TASTEVAL_ECI_PER_DOUBLING,
    load_rsi_automation, load_rsi_by_fuzziness, load_rsi_by_type,
    load_rsi_experiments, load_rsi_survey,
)
from tracker.data.aeci import load_metr_aeci
from tracker.export_law import _EXPORT_LAW_DEFAULTS
from tracker.ship_lag import _ship_lag, _SHIP_LAG_DEFAULTS
from tracker.models.eci import (
    _eci_pace_frontier, _metr_on_eci, _oeci_internal_on_eci, _tk_trained_frontier,
)
from tracker.models.datacenters import (
    _dc_country_groups, _dc_country_steps, _dc_cty_fit, _DC_CTY_PLAN_HORIZON_DAYS, _DC_CTY_US,
    _DC_DEFAULTS, _dc_series_for_metric, _dc_site_country, _pc_projection,
)
from tracker.models.china import (
    _cc_country_frontier, _cc_decomp, _CC_FG_FLOP_MARGIN, _cc_frontier_anchor,
    _cc_frontier_grade_algo,
)
from tracker.models.rsi_evidence import (
    _metr_hinge, _metr_local_slope, _METR_PACE_BW_YEARS, _metr_pace_series, _rsi_dir_dt_ci,
    _rsi_dir_fit, _rsi_experiment_draws, _rsi_survey_fit,
)


# Streamlit reruns this script but Python may retain an older imported model.
# Refresh changed model code and include its fingerprint in the result cache.
_TK_SOURCE_DIGEST = hashlib.sha256(Path(takeoff.__file__).read_bytes()).hexdigest()


# The Takeoff jump bar's links, as (heading text, short label) per row. Each
# heading must exist on the tab (`test_jump_bar_targets_every_heading`).
_TK_JUMP_ROWS = (
    ("Evidence", (("R&D automation index", "R&D automation"),
                  ("CoBench", "CoBench"),
                  ("Anthropic internal staff survey on speedup", "Staff survey"),
                  ("Code merged per Anthropic engineer", "Code merged"),
                  ("Experiment velocity at OpenAI", "Experiments"),
                  ("OpenAI internal task horizon", "Internal horizon"),
                  ("Research direction", "Direction"),
                  ("Research taste (TasteVal)", "TasteVal"),
                  ("AI R&D tasks (Scale's RSI Bench)", "RSI Bench"),
                  ("Base-model perplexity (OpenAI, Anthropic)", "Perplexity"),
                  ("Anthropic vs OpenAI on ECI", "Lab race"),
                  ("Capabilities Milestones", "Milestones"),
                  ("Automated coder projection", "Coder projection"),
                  ("METR's acceleration assessment", "METR"))),
    ("Model", (("What the evidence feeds in", "Inputs"),
               ("1. Research speeds up", "1 Research speeds up"),
               ("2. People step out of the loop", "2 Out of the loop"),
               ("3. What it does to capability (ECI)", "3 Capability"),
               ("4. When it happens, and how fast", "4 When and how fast"),
               ("5. China's takeoff", "5 China"))),
)


# The baseline research pace is a multiple of: the US frontier's average ECI
# climb over these dates (from, to), less compute's share.
_TK_PACE_BASE = (datetime(2024, 1, 1), datetime(2026, 1, 1))


def _tk_start_draws(eci_today, n, seed, today=None):
    """Per scenario, today's trained-frontier ECI, where the takeoff model
    starts: (starts, from_internal). The higher of two candidates, each carried
    to today at `eci_today` points a year: the latest trained model
    (`_tk_trained_frontier`, e.g. Model 4 projected), normal over its
    projection's residual sd when projected; and the US release frontier's
    blended anchor (`_cc_frontier_anchor`, uniform over its spread, as China's
    start) plus the US ship lag of climb. `from_internal` marks the draws the
    first sets. Its own generator from `seed`."""
    today = today or _today()
    rng = np.random.default_rng(int(seed) + 11)
    last = _tk_trained_frontier()[-1]
    sd = next((p['sd'] for p in _metr_on_eci() + _oeci_internal_on_eci()
               if p['model'] == last['name']), 0.0)
    carried = (last['eci_score'] + rng.normal(0.0, sd, n) if sd > 0 else
               np.full(n, last['eci_score'])) + eci_today * max(
                   (today - last['date']).days, 0) / 365.25
    us_fr = _cc_country_frontier(load_eci_frontier(mtime=_eci_mtime()),
                                 'United States of America')
    d, mid, half, _name = _cc_frontier_anchor(us_fr)
    released = (rng.uniform(mid - half, mid + half, n)
                + eci_today * (max((today - d).days, 0) + _ship_lag("us")) / 365.25)
    return np.maximum(carried, released), carried >= released


def _tk_trained_now(eci_today, today=None):
    """The median of `_tk_start_draws` (20,000 draws, seed 0): the start every
    caption, marker and table quotes; each run's draws scatter around it."""
    return float(np.median(_tk_start_draws(eci_today, 20_000, 0, today)[0]))


def _tk_pace_comparison(eci_today):
    """Rows walking METR's ratio to this model's pace one change at a time,
    computed live: {'What is measured', 'Points a year', 'Ratio'}. Every
    *Points a year* cell is its ratio's numerator vs denominator; from the
    compute row on, compute's points come off both (`TestTkPaceComparison`)."""
    hist = _tk_hist_compute_rate()
    rates = _tk_eci_rates(takeoff.DEFAULTS, hist)
    c_pts, a_pts = rates['compute'] * hist, rates['algo_ppy']
    rows = load_metr_aeci()
    aeci = [r for r in rows if r['chart'] == 'anthropic' and r['kind'] != 'not_frontier']
    m = _metr_hinge([r['date'] for r in aeci], [r['aeci'] for r in aeci])
    on = [r for r in _metr_on_eci(rows) if r['kind'] != 'not_frontier']
    e = _metr_hinge([r['date'] for r in on], [r['eci'] for r in on])
    anth_now = _metr_local_slope([r['date'] for r in on], [r['eci'] for r in on],
                                 [on[-1]['date']])[0][0]
    e_pre = e['pre'] - c_pts
    out = [
        ("METR's AECI measure of Anthropic models (including internal) in 2026 divided by 2024-2025",
         f"{m['post']:.1f} vs {m['pre']:.1f}", m['ratio']),
        ("Change from AECI to ECI", f"{e['post']:.1f} vs {e['pre']:.1f}", e['ratio']),
        (f"Subtract compute's effect: the largest training run grows {np.exp(hist):.1f}× "
         f"each year, worth {c_pts:.1f} ECI a year with algorithms held fixed", f"{e['post'] - c_pts:.1f} vs {e_pre:.1f}",
         (e['post'] - c_pts) / e_pre),
        (f"Change from the average since Oct 2025 to the rate at the latest model "
         f"({on[-1]['model']}, {on[-1]['date']:%b %Y}), a slope weighted to the last ~6 months",
         f"{anth_now - c_pts:.1f} vs {e_pre:.1f}", (anth_now - c_pts) / e_pre),
        ("Change from just Anthropic to all US AI companies, then and now (the model's input)",
         f"{eci_today - c_pts:.1f} vs {a_pts:.1f}", (eci_today - c_pts) / a_pts),
    ]
    out = [(w, p, f"{r:.2f}×") for w, p, r in out]
    return {"What is measured": [r[0] for r in out], "Points a year": [r[1] for r in out],
            "Ratio": [r[2] for r in out]}


# A *Freeze training compute* phase's kept shares: training's is not a share
# but its level at the phase's start, which only the Takeoff rerun knows
# per scenario (`takeoff.simulate(train_hold=…)`).
_PC_HOLD = ("hold", 1.0, 1.0)
# A *Freeze compute buildup* phase's and a *Pause algorithmic research* phase's:
# rules for `takeoff.simulate`'s `compute_freeze` and `research_pause`, no shares.
_PC_FREEZE = ("freeze", 1.0, 1.0)
_PC_RESEARCH = ("research", 1.0, 1.0)
_PC_MARKERS = (_PC_HOLD, _PC_FREEZE, _PC_RESEARCH)


def _tk_ultra_min(today=None):
    """The lowest ultraintelligence threshold the input takes: the first multiple
    of 5 above today's trained frontier plus a year of today's ECI climb, so a
    threshold is never one the starting draws already sit at."""
    eci_today = st.session_state.get("tk_eci_today", _TK_ECI_TODAY)
    if not isinstance(eci_today, (int, float)) or not np.isfinite(eci_today) or eci_today <= 0:
        eci_today = _TK_ECI_TODAY
    level = _tk_trained_now(float(eci_today), today or _today()) + float(eci_today)
    return float(max(_TK_ULTRA_RANGE[0], 5.0 * (np.floor(level / 5.0) + 1)))


def _tk_ultra_eci():
    """The ECI level that counts as ultraintelligence (`tk_ultra_eci`), the
    default when unset or out of range."""
    value = st.session_state.get("tk_ultra_eci", _TK_ULTRA_ECI)
    lo, hi = _tk_ultra_min(), _TK_ULTRA_RANGE[1]
    return float(value) if isinstance(value, (int, float)) and np.isfinite(value) \
        and lo <= value <= hi else _TK_ULTRA_ECI


def _tk_seed():
    """The Takeoff tab's one seed, shared by the simulator and the coding
    dates it inherits."""
    value = st.session_state.get("tk_seed", takeoff.DEFAULTS["seed"])
    return int(value) if isinstance(value, (int, float)) and np.isfinite(value) \
        and 0 <= value < 2**32 else takeoff.DEFAULTS["seed"]


# Model settings the app sets itself rather than offering as widgets.
_TK_NOT_WIDGETS = ("onset_low", "onset_high", "years", "compute_slow_years",
                   "full_human_spread", "human_uplift_spread", "speed_slope_spread",
                   "exp_software_spread", "general_speedup_spread",
                   "frozen_then_share", "frozen_then_accel")

# The RSI bar's per-scenario spread, a factor either side of its median (`tk_full_human`).
_TK_BAR_SPREAD = takeoff.DEFAULTS["full_human_spread"]


def _tk_uplift_band(centre, spread=takeoff.DEFAULTS["human_uplift_spread"]):
    """The 90% range of the scenarios' human uplift around `centre`, as
    `takeoff.simulate` draws it (logit-normal; 0 and 1 hold)."""
    if not 0 < centre < 1 or spread <= 0:
        return float(centre), float(centre)
    z = statistics.NormalDist().inv_cdf(.95) * spread
    mid = np.log(centre / (1 - centre))
    return tuple(float(1 / (1 + np.exp(-(mid + d)))) for d in (-z, z))


# Compute growth slows from the end of this year, where the largest site's
# cost (~$340B in 2030 on the projected trend) outruns what lab revenue
# (`_REV_HALF_LIFE`'s ~$0.46T) and hyperscaler capex can fund;
# `tk_compute_slowdown` sets by how much.
_TK_COMPUTE_SLOW_YEAR = 2029

# Ultraintelligence, as an ECI level each scenario's capability path must reach:
# the default of `tk_ultra_eci`, and the range its input accepts.
_TK_ULTRA_ECI = 250.0
_TK_ULTRA_RANGE = (180.0, 500.0)

# Today's frontier ECI growth, points a year (`tk_eci_today`): the smoothed
# climb of the trained US frontier (any lab; Anthropic's and OpenAI's internal
# models projected onto Epoch's scale) at its latest model (`_metr_local_slope`), to
# the nearest half point. It sets
# today's research pace, `_tk_eci_today_pace`, the definition every pace on
# the tab uses.
_TK_ECI_TODAY = round(2 * _metr_local_slope(
    *_metr_pace_series(), [_metr_pace_series()[0][-1]])[0][0]) / 2
_TK_DEFAULTS = {"tk_" + k: v for k, v in takeoff.DEFAULTS.items()
                if k not in _TK_NOT_WIDGETS}
_TK_DEFAULTS.update({
    "tk_end_year": 2030, "tk_cal_weight": 0.0, "tk_cal_compute": 2.0,
    "tk_cal_capability": 2.0, "tk_cal_yield": 1.0, "tk_cal_validated": 0.0,
    "tk_measure_baseline": 0.0, "tk_measure_before": 0.0, "tk_measure_now": 0.0,
    "tk_eci_today": _TK_ECI_TODAY,
    "tk_returns": 1.0, "tk_dc_compute": True,
    # The Risk Update's reading (Dec 2026): without AI, the 2024-25 pace (0.46).
    "tk_frozen_pace_low": 0.46,
    "tk_coding_pairing": 0.9, "tk_mult_at": "",
    # Staff growth to RSI: Anthropic's headcount grew ~170% in the year to Sep
    # 2026 (S-1), all functions; 100% is a research-staff reading of it.
    "tk_hiring_growth": 100.0,
    "tk_wf_humans": 3_000,
    "tk_wf_copies": 45_000, "tk_ultra_eci": _TK_ULTRA_ECI,
    # China's takeoff (section 5): its compute band, and the inflow channels as
    # shares of today's measured rates (theft as a share of US algorithmic progress).
    "tk_cn_compute": "Export-control band",
    # Distillation: US labs' late-2026 defenses, which the rate measured since 2024
    # mostly predates (CHINA_COMPUTE_JUDGMENTS.md, 17).
    "tk_cn_distill": 75.0, "tk_cn_leak": 100.0, "tk_cn_theft": 0.0,
    # Share of a Chinese breakthrough's novel part (1 - `jump_corr`) the US
    # gains, `tk_cn_jump_lag` months after China finds it (`_tk_inbound`):
    # publication and replication, as DeepSeek-R1 (Jan 2025) spread, a judgment.
    "tk_cn_jump_leak": 100.0, "tk_cn_jump_lag": 6.0,
})
_TK_DEFAULTS["tk_rsi_autopilot"] = bool(takeoff.DEFAULTS["rsi_autopilot"])
_TK_DEFAULTS["tk_serial_speedup"] = bool(takeoff.DEFAULTS["serial_speedup"])
_TK_DEFAULTS["tk_reallocate_compute"] = bool(takeoff.DEFAULTS["reallocate_compute"])
# The frozen-AI pace from the 2024-25 trend (`_tk_frozen_then`), not the drawn range.
_TK_DEFAULTS["tk_frozen_from_history"] = True

# The model file keeps these at 0 (today's model); the app turns them on:
# copies proportional to inference compute, half of algorithms cheapening experiments.
# `speed_slope` is the elasticity of useful work per unit of inference compute to
# effective training compute, 0.7 (Trammell & Carey, Epoch, Dec 2026). It already holds
# what better algorithms give through more copies, so the app turns `ai_copies` off.
_TK_DEFAULTS.update({"tk_speed_slope": 0.7, "tk_ai_copies": 0.0, "tk_copies_compute": 1.0,
                     "tk_exp_software": 0.5})

# Labs ship RL post-training about monthly beside pretraining every ~3 months
# (the fast channel's share), and use a finished run internally at once.
# RL needs compute, so the fast gains' scale-dependent share waits for it as trained gains do.
_TK_DEFAULTS.update({"tk_fast_share": 60.0, "tk_internal_validation": 0.0,
                     "tk_fast_at_scale": 1.0})

# Breakthroughs (`jump_share`): half of algorithmic progress as 10x+ jumps, a
# reset chance and a judgment power that are judgments, not fits.
_TK_DEFAULTS.update({"tk_jump_share": 35.0, "tk_jump_taste": 1.0, "tk_reset_chance": 60.0})

# China's copied ideas count toward its own difficulty and ceiling (`copied_difficulty`).
_TK_DEFAULTS["tk_copied_difficulty"] = 1.0

# `takeoff.DEFAULTS` at the app's defaults, for fits that read "the defaults".
_TK_MODEL_DEFAULTS = dict(takeoff.DEFAULTS, **{
    k[3:]: v for k, v in _TK_DEFAULTS.items() if k[3:] in takeoff.DEFAULTS})

# Display only: off `_tk_run_seeded`'s memo key, so toggling never reruns the model.
_TK_DEFAULTS["tk_single_futures"] = False
_TK_VIEW_KEYS = {"tk_single_futures"}

# Research work by activity: (activity, the model's stage it belongs to, human
# hours at each automation level AL0..AL5 as a share of an unassisted
# researcher's total). The AL0 column is how researchers split their time; no
# study measures it, so it triangulates Epoch's researcher interviews (2024:
# direction takes "relatively little dedicated time, but crucial", engineering
# and debugging the time-consuming part) and Microsoft's developer time study
# (about half the day on development, the rest coordination). The other columns
# follow Anthropic's level definitions and reallocate time, not just shrink it:
# at AL3 Claude writes the code "under close human direction", so people write
# none and spend more directing and reviewing it (Anthropic: engineers direct
# and review, and review is becoming a bottleneck); at AL4 AI works "from a
# high-level prompt, while the human supervises" and the person decides what
# ships, so direction and coordination stay mostly human until AL5.
_TK_ACTIVITIES = (
    ("High-level direction", "direction", (0.10, 0.10, 0.10, 0.095, 0.08, 0.0)),
    ("Coordination and communication", "direction", (0.10, 0.10, 0.10, 0.10, 0.09, 0.0)),
    ("Detailed planning and design", "experiments", (0.10, 0.10, 0.09, 0.08, 0.04, 0.0)),
    ("Writing code", "experiments", (0.25, 0.20, 0.10, 0.0, 0.0, 0.0)),
    ("Debugging", "experiments", (0.10, 0.09, 0.06, 0.02, 0.005, 0.0)),
    ("Directing and reviewing AI's work", "experiments", (0.0, 0.03, 0.08, 0.13, 0.05, 0.0)),
    ("Running and monitoring runs", "experiments", (0.10, 0.09, 0.07, 0.04, 0.01, 0.0)),
    ("Analyzing results", "experiments", (0.15, 0.14, 0.13, 0.10, 0.06, 0.0)),
    ("Review, verification and merging", "verification", (0.10, 0.10, 0.10, 0.09, 0.05, 0.0)),
)

# OpenAI's zero-intervention success by O*NET work category (Dec 23 update, Aug 1-Nov 24
# 2026), (midpoint, 95% CI) in percent, and the category the time table sets beside each
# activity: a cross-check the model never reads (`test_time_table_sets_openai_beside_its_activities`).
_OPENAI_ONET_SUCCESS = {
    "Decide": (61.0, 43.3, 77.7), "Communicate": (68.4, 62.3, 74.4),
    "Design": (49.9, 40.6, 59.2), "Build": (43.9, 39.7, 48.3),
    "Run": (48.9, 43.7, 54.1), "Analyze": (54.3, 43.5, 65.0),
}
_OPENAI_ONET_FOR_ACTIVITY = {
    "High-level direction": "Decide", "Coordination and communication": "Communicate",
    "Detailed planning and design": "Design", "Writing code": "Build", "Debugging": "Build",
    "Running and monitoring runs": "Run", "Analyzing results": "Analyze",
}

# OpenAI's researcher survey (n=101, late Aug-early Sep 2026): without coding agents,
# three months to match one month's work. Set beside step 8's implied speedup.
_OPENAI_SURVEY_X = 3.0


def _openai_onet_cell(activity):
    """The time table's OpenAI cell for one activity, or a dash."""
    cat = _OPENAI_ONET_FOR_ACTIVITY.get(activity)
    if cat is None:
        return "\u2014"
    mid, lo, hi = _OPENAI_ONET_SUCCESS[cat]
    return f"{cat}: {mid:.0f}% ({lo:.0f}\u2013{hi:.0f}%)"


def _tk_stage_prior(activities=_TK_ACTIVITIES):
    """Each stage's human time per level as a share of its own unassisted
    time: its activities' hours summed, over their AL0 total (the stage's
    weight, `takeoff.WORKFLOW_WEIGHTS`)."""
    out = []
    for key in takeoff.WORKFLOW_KEYS:
        total = sum(np.array(h) for _n, k, h in activities if k == key)
        out.append(tuple(float(v) for v in total / total[0]))
    return tuple(out)


_TK_AL_STAGE_HOURS_PRIOR = _tk_stage_prior()


def _tk_al_hours(prior=_TK_AL_STAGE_HOURS_PRIOR):
    """`prior` (stages, or activities, x levels) as the hours each level still
    takes, AL5 at 0. Used as they stand: no speed-up target rescales them
    (`test_hours_are_the_priors_as_they_stand`)."""
    return tuple(tuple(float(v) for v in r[:5]) + (0.0,) for r in prior)


def _tk_overall_hours(hours):
    """Per-level human time across stages, at the stages' weights."""
    return tuple(float(v) for v in takeoff.WORKFLOW_WEIGHTS @ np.array(hours))


def _tk_al_bands(row):
    """Share of tasks (0-1) at exactly AL0..AL4 in one month of the ladder."""
    cum = [100.0, row['al1'], row['al2'], row['al3'], row['al4'], row.get('al5', 0.0)]
    return [(cum[i] - cum[i + 1]) / 100 for i in range(5)]


def _tk_ladder_start(when=None):
    """(date, AL4's log-odds) on the R&D automation index's trend at `when`,
    default today: the last labelled reading's place on the fit, carried
    forward at the fitted rate, never before that reading."""
    rows = load_rsi_automation()
    cur, centre, _sigma = _rsi_auto_start(rows)
    when = max(when or _today(), cur['date'])
    return when, centre + _rsi_auto_fit(rows)[2] * (when - cur['date']).total_seconds() / 86400


def _tk_ladder_start_row(when=None):
    """Today (or `when`) on the R&D automation index's projection: where
    `_tk_ladder_curve` starts (AL2 and AL3 on their fits, AL4 on its trend
    via `_tk_ladder_start`, nested), as a row `_tk_al_bands` reads.
    Every "today" the Takeoff model takes from the ladder is this row, so the
    hours fitted to it put the curve's start at the speed-up setting
    (`test_activity_readout_sums_to_the_model_and_ends_with_al5`)."""
    rows = load_rsi_automation()
    date, centre = _tk_ladder_start(when)
    al4 = float(_inv_logit(centre))
    cum = {}
    for k in ('al2', 'al3'):
        b, icpt, sl = _rsi_auto_level_fit(rows, k)
        cum[k] = float(_inv_logit(icpt + sl * (date - b).total_seconds() / 86400))
    al3 = max(cum['al3'], al4)
    al2 = max(cum['al2'], al3)
    # AL5 trails AL4 by the card's median gap, as on the curve.
    lag = _rsi_al5_lag(rows)
    al5 = (float(_inv_logit(centre - _rsi_auto_fit(rows)[2] * lag['lag']))
           if lag is not None else 0.0)
    return {'date': date, 'al1': 100.0, 'al2': 100 * al2, 'al3': 100 * al3,
            'al4': 100 * al4, 'al5': 100 * al5}


_TK_AL_HUMAN_HOURS = _tk_al_hours()


def _tk_stage_shares(row, hours=None):
    """Human share of each stage's hours (direction, experiments,
    verification) implied by one month of the AL ladder, at `hours` per stage
    and level (default `_TK_AL_HUMAN_HOURS`)."""
    hours = _TK_AL_HUMAN_HOURS if hours is None else hours
    return np.array(hours)[:, :5] @ np.array(_tk_al_bands(row))


def _tk_ladder_human_share(row, hours=None):
    """Human share of R&D hours implied by one month of the AL ladder, the
    stages weighted."""
    return float(takeoff.WORKFLOW_WEIGHTS @ _tk_stage_shares(row, hours))


def _tk_ladder_stage_starts(rows, hours=None):
    """Today's human share per stage, from the ladder's projection today
    (`_tk_ladder_start_row`)."""
    return {f"tk_human_{k}": round(float(100 * v), 1)
            for k, v in zip(takeoff.WORKFLOW_KEYS,
                            _tk_stage_shares(_tk_ladder_start_row(), hours))}


def _tk_ladder_stage_halvings(rows, floor, hours=None):
    """Stage halving times (months), all at how fast the ladder-implied human
    share has fallen toward `floor` (%), so each stage moves along its own
    ladder curve at the curve's pace. Calendar months over the past year stand
    in for months of capability progress at today's rate."""
    months = np.array([(r['date'] - rows[0]['date']).days / 30.44 for r in rows])
    share = np.array([100 * _tk_ladder_human_share(r, hours) for r in rows])
    _icpt, slope = fit_line(months, np.log(np.maximum(share - floor, 1e-6)))
    keys = [f"half_{k}" for k in takeoff.WORKFLOW_KEYS]
    if slope >= 0:
        return {f"tk_{k}": float(takeoff.DEFAULTS[k]) for k in keys}
    return {f"tk_{k}": round(float(-np.log(2) / slope), 1) for k in keys}


def _tk_elasticity(yearly_growth, experiments, capability_growth, transfer, fallback):
    """Elasticity to capability of a quantity growing `yearly_growth`x a year,
    through the transfer form `takeoff.calibrate_feedback` uses, against the
    experiment calibration's assumed effective-capability growth."""
    years = (experiments[-1]['date'] - experiments[0]['date']).days / 365.25
    cap = capability_growth ** (1 / years)
    if yearly_growth <= 1 or cap <= 1:
        return fallback
    return round(float(np.log((yearly_growth - 1 + transfer) / transfer) / np.log(cap)), 2)


# The highest coding elasticity the uplift-aware survey fit returns: past it
# the survey's growth is out of reach at that uplift.
_TK_CODING_FIT_MAX = 10.0


def _tk_survey_coding(rows, experiments, capability_growth, copies_yearly=1.0,
                      uplift=1.0, amdahl=None, transfer=None):
    """Coding-labor elasticity implied by the staff survey: the yearly growth
    of its gain over no AI (`_rsi_survey_fit`), less the
    part `copies_yearly` (more AI copies) already explains, against
    capability's: e1 = ln(growth) / ln(capability growth). The gain is
    transfer x (raw AI speedup - 1), so transfer cancels from its growth.

    That reading assumes every hour speeds up alike (uplift 1). Given the
    `uplift` draws and the window's `amdahl` (h0, h1, s0, s1), it is instead
    the one slope at which the window's coding labor multiple (coding over
    none, `takeoff.coding_labor`), averaged over the draws, matches what e1
    gives at uplift 1, 1 - T + T cap^e1; at uplift 1 that is e1
    (`test_coding_fit_follows_uplift`)."""
    _base, _icpt, slope = _rsi_survey_fit(rows)
    years = (experiments[-1]['date'] - experiments[0]['date']).days / 365.25
    growth, cap = np.exp(slope * 365.25) / copies_yearly, capability_growth ** (1 / years)
    if growth <= 1 or cap <= 1:
        return takeoff.DEFAULTS["coding_slope"]
    e1 = float(np.log(growth) / np.log(cap))
    theta = np.atleast_1d(np.asarray(uplift, dtype=float))
    if amdahl is None or not transfer or (theta >= 1).all():
        return round(e1, 2)
    target = 1 - transfer + transfer * capability_growth ** e1
    none = takeoff.coding_labor(capability_growth, 0.0, transfer, theta, amdahl)

    def short(e):
        return np.mean(takeoff.coding_labor(capability_growth, e, transfer, theta, amdahl)
                       / none) < target

    lo, hi = e1, _TK_CODING_FIT_MAX
    if short(hi):
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if short(mid) else (lo, mid)
    return round(hi, 2)


def _tk_uplift_draws(centre):
    """The scenarios' human uplift draws around `centre`, as quantiles."""
    return takeoff.uplift_draws(centre, takeoff.DEFAULTS["human_uplift_spread"])


def _tk_nextstep_taste(frontier, experiments, capability_growth, transfer):
    """Research-judgment elasticity implied by the next-step study.

    Its win odds grow as a strength ratio against the researcher would
    (Bradley-Terry), but picking the better step more often is not research
    that much more productive: judgment is taken to grow as the odds raised to
    `_TK_ODDS_TO_JUDGMENT`. Divided by the yearly effective-capability growth,
    through the same transfer form `takeoff.calibrate_feedback` uses.
    """
    _base, _icpt, slope = _rsi_dir_fit(frontier)
    return _tk_elasticity(np.exp(_TK_ODDS_TO_JUDGMENT * slope * 365.25), experiments,
                          capability_growth, transfer, takeoff.DEFAULTS["taste_slope"])


# Research value grows as the square root of the next-step study's win odds:
# a hedge between reading the odds as productivity (1) and ignoring them (0).
_TK_ODDS_TO_JUDGMENT = 0.5

# TasteVal's multiplier saves serial GPU time, so the parallelization penalty
# does not apply; it speeds the experiment input, which carries half the
# research CES at today's balanced point whatever rho is.
_TK_TASTEVAL_TO_QUALITY = 0.5


def _tk_tasteval_taste(experiments, capability_growth, transfer, eci_ppy=None):
    """Research-judgment elasticities implied by TasteVal's compute multiplier,
    one per regime of `_TASTEVAL_ECI_PER_DOUBLING` (before, after its break).

    Per ECI point, so it is read at today's ECI climb (`_TK_ECI_TODAY`, the
    evidence window's own pace, not the 2024-25 average); the multiplier's
    growth becomes quality growth at `_TK_TASTEVAL_TO_QUALITY`, then goes
    through the same transfer form as the next-step study."""
    ppy = _TK_ECI_TODAY if eci_ppy is None else eci_ppy
    return tuple(_tk_elasticity(2 ** (_TK_TASTEVAL_TO_QUALITY * ppy / per_doubling),
                                experiments, capability_growth, transfer,
                                takeoff.DEFAULTS["taste_slope"])
                 for per_doubling in _TASTEVAL_ECI_PER_DOUBLING)


def _tk_taste_default(frontier, experiments, capability_growth, transfer, eci_ppy=None):
    """The judgment elasticity default: the geometric mean of the next-step
    study's and TasteVal's two regimes, so the post-break rate carries a third
    of the weight, about the odds its curvature carries over to frontier R&D."""
    estimates = (_tk_nextstep_taste(frontier, experiments, capability_growth, transfer),
                 *_tk_tasteval_taste(experiments, capability_growth, transfer, eci_ppy))
    return round(float(np.exp(np.mean(np.log(np.maximum(estimates, 1e-3))))), 2)


def _tk_hist_compute_rate():
    """Log growth a year of the US largest training run, the Data Centers
    tab's own fit: the compute growth behind today's trends."""
    series = _dc_series_for_metric(datasets.dc_all(), 'train_flop')
    country_of = {dc['name']: _dc_site_country(dc) for dc in datasets.dc_all()}
    names = _dc_country_groups(series, country_of, 'abroad').get(_DC_CTY_US, [])
    fit = _dc_cty_fit(_dc_country_steps(series, names, 'site', {}),
                      since=_DC_DEFAULTS["dc_cty_since"],
                      t_end=datetime.now() + timedelta(days=_DC_CTY_PLAN_HORIZON_DAYS))
    return fit['g'] * np.log(10) if fit else np.log(takeoff.DEFAULTS["compute_growth"])


def _tk_evidence_window_growth(experiments, eci_today=None, software_months=None):
    """(compute, effective capability) growth over the experiment evidence
    window, from evidence: the data-center compute fit, and that times the
    software trend (baseline doubling `software_months`) at today's pace (the
    window is 2026, after the speed-up: `_tk_eci_today_pace` at `_TK_ECI_TODAY`)."""
    years = (experiments[-1]['date'] - experiments[0]['date']).days / 365.25
    compute = _tk_hist_compute_rate()
    months = software_months or takeoff.DEFAULTS["software_months"]
    pace = _tk_eci_today_pace(dict(takeoff.DEFAULTS, software_months=months), compute,
                              _TK_ECI_TODAY if eci_today is None else eci_today) or 1.0
    software = np.log(2) * 12 / months * pace
    # The product of the two shown factors, so the math section multiplies out.
    comp = round(float(np.exp(compute * years)), 2)
    return comp, round(comp * round(float(np.exp(software * years)), 2), 2)


def _tk_window_human_shares(rows, experiments, hours=None):
    """The automation index's human share at the experiment window's two ends
    (the nearest ladder month to each)."""
    def share(d):
        return _tk_ladder_human_share(min(rows, key=lambda r: abs((r['date'] - d).days)), hours)
    return share(experiments[0]['date']), share(experiments[-1]['date'])


def _tk_window_amdahl(rows, experiments, ai_speed, copies_growth=1.0, hours=None):
    """(h0, h1, s0, s1) over the experiment evidence window, for
    `takeoff.coding_labor`: the automation index's human share at its two
    ends, and AI's speed at each, sped up `copies_growth`x by the end (more
    copies as algorithms improved)."""
    h0, h1 = _tk_window_human_shares(rows, experiments, hours)
    return h0, h1, float(ai_speed), float(ai_speed * copies_growth)


def _tk_window_speedup(params, capability, compute):
    """AI's speed-up over the calibration window as `simulate` has it: more
    copies (algorithms to `ai_copies`, inference compute to `copies_compute`)
    and faster AI (capability to the centre `speed_slope`)."""
    capability, compute = float(capability), float(compute)
    return ((capability / compute) ** params["ai_copies"]
            * compute ** params["copies_compute"] * capability ** params["speed_slope"])


def _tk_automation_growth(rows, experiments, ai_speed, copies_growth=1.0, hours=None):
    """The Amdahl labor gain over the experiment evidence window
    (`_tk_window_amdahl`), coding aside."""
    h0, h1, s0, s1 = _tk_window_amdahl(rows, experiments, ai_speed, copies_growth, hours)
    return float((h0 + (1 - h0) / s0) / (h1 + (1 - h1) / s1))


def _tk_speedup_yearly(params):
    """AI's yearly speed-up today apart from coding: a year of algorithms at the
    software doubling to `ai_copies` (cheaper copies), of compute to
    `copies_compute` (more inference compute) and of capability to `speed_slope`
    (faster AI), as `simulate`'s log_speed has them."""
    sw = 2 ** (12 / params["software_months"])
    comp = params["compute_growth"]
    return float(sw ** params["ai_copies"] * comp ** params["copies_compute"]
                 * (sw * comp) ** params["speed_slope"])


def _tk_copies_yearly(rows, params=None, uplift=1.0, coding_gain=1.0):
    """The yearly research-labor gain more and faster AI alone give today
    (`_tk_speedup_yearly`), speeding only AI's share of the work at the
    automation index's latest human share (Amdahl). It is netted out of the
    survey's coding fit. With
    `uplift` draws and a year's coding gain K (`coding_gain`), it is the
    copies' gain on top of coding, which already speeds AI's share
    K^(1 - uplift)x, averaged over the draws."""
    params = params or _TK_MODEL_DEFAULTS
    h = _tk_ladder_human_share(_tk_ladder_start_row())
    s = params["ai_speed"] * coding_gain ** (1 - np.asarray(uplift, dtype=float))
    g = _tk_speedup_yearly(params)
    return float(np.mean((h + (1 - h) / s) / (h + (1 - h) / (s * g))))


@functools.lru_cache(maxsize=64)
def _tk_coding_fit(uplift, capability, compute, software_months):
    """The coding elasticity default at human uplift `uplift`: the survey fit
    (`_tk_survey_coding`) over the scenarios' uplift draws, at the window's
    `capability` and `compute` growth and the model defaults' transfer, AI
    speed and copies, as the run's experiment calibration reads the window."""
    d, rows, ex = _TK_MODEL_DEFAULTS, load_rsi_automation(), load_rsi_experiments()
    copies = _tk_copies_yearly(rows, dict(d, software_months=software_months))
    amdahl = _tk_window_amdahl(rows, ex, d["ai_speed"],
                               _tk_window_speedup(d, capability, compute), _TK_AL_HUMAN_HOURS)
    return _tk_survey_coding(load_rsi_survey(), ex, capability, copies,
                             _tk_uplift_draws(uplift), amdahl,
                             _TK_DEFAULTS["tk_transfer"] / 100)


def _tk_coding_fit_now():
    """`_tk_coding_fit` at the session's settings (defaults for any not there)."""
    ss = lambda k: float(st.session_state.get(k, _TK_DEFAULTS[k]))
    return _tk_coding_fit(ss("tk_human_uplift"), ss("tk_cal_capability"),
                          ss("tk_cal_compute"), ss("tk_software_months"))


def _tk_follow_uplift():
    """Re-fit the coding elasticity at the session's human uplift (and
    evidence) unless hand-set: a value off the last fit stays. The fit is the
    URL's default, so a link carries the slope only when hand-set
    (`test_coding_slope_follows_human_uplift`). Runs before the sidebar's
    widgets."""
    ss = st.session_state
    fit = _tk_coding_fit_now()
    last = ss.get("_tk_coding_auto", _TK_DEFAULTS["tk_coding_slope"])
    if ss.get("tk_coding_slope", last) == last:
        ss["tk_coding_slope"] = fit
    ss["_tk_coding_auto"] = fit
    ss.setdefault("_url_auto_defaults", {})["tk_coding_slope"] = fit
    return fit


def _tk_human_calibration():
    """Each stage's starting human share and halving time, read off the
    automation index through the hours per level (`_TK_AL_HUMAN_HOURS`)."""
    rows = load_rsi_automation()
    hours = _TK_AL_HUMAN_HOURS
    out = _tk_ladder_stage_starts(rows, hours)
    out.update(_tk_ladder_stage_halvings(rows, takeoff.DEFAULTS["human_floor"], hours))
    return out


def _tk_ladder_curve(hours=None, years=40.0, lag_days=None, monotone=True):
    """(years ahead, human share) the R&D automation index's own projection
    implies, from today (`_tk_ladder_start`): the share of tasks at each level,
    times `hours` per level. AL4 climbs from the projection's start at the
    milestone card's median rate, AL5 is AL4 shifted by the card's median
    lag, and AL2 and AL3 follow their own logit fits, kept nested above AL4,
    so the curve reaches the "AL4 reaches 90%" and "AL5 reaches 90%" cards'
    medians. `lag_days`, an array, gives one curve per AL5 gap (rows) instead
    of the median's. `hours` per stage and level gives the stages' weighted
    curve. Non-increasing unless `monotone` is False (an activity people take
    up as AI arrives rises first); None if the ladder will not fit."""
    rows = load_rsi_automation()
    hours = _TK_AL_HUMAN_HOURS if hours is None else hours
    if np.ndim(hours) == 2:
        hours = _tk_overall_hours(hours)
    base4, _icpt4, slope4 = _rsi_auto_fit(rows)
    lag = _rsi_al5_lag(rows)
    if slope4 <= 0 or lag is None:
        return None
    slope = slope4                                           # per day, median: the fit
    if lag_days is None:
        lag_days = lag['lag']
    lag_days = np.asarray(lag_days, dtype=float)
    start, centre = _tk_ladder_start()
    fits = {k: _rsi_auto_level_fit(rows, k) for k in ('al2', 'al3')}
    t = np.linspace(0, years, int(years * 24) + 1)
    days = t * 365.25
    al4 = _inv_logit(centre + slope * days)
    al5 = _inv_logit(centre + slope * (days - lag_days[..., None]))
    cum = {}
    for k in ('al2', 'al3'):
        b, icpt, sl = fits[k]
        cum[k] = _inv_logit(icpt + sl * ((start - b).total_seconds() / 86400 + days))
    al3 = np.maximum(cum['al3'], al4)
    al2 = np.maximum(cum['al2'], al3)
    cum_levels = [np.ones_like(t), np.ones_like(t), al2, al3, al4, al5]
    share = sum((cum_levels[i] - cum_levels[i + 1]) * hours[i] for i in range(5))
    return t, np.minimum.accumulate(share, axis=-1) if monotone else share


_TK_STAFF_SURVEY_AI_SHARE = (("in August 2026", "2026-08-15", 51), ("end-2027", "2027-12-31", 80),
                             ("end-2030", "2030-12-31", 95))


def _tk_staff_al5_check(hours=None):
    """The AL4-to-AL5 gaps Anthropic's staff survey implies: for its end-2027
    and end-2030 medians of AI's share of the work, the gap that makes this
    ladder's AI share of hours (at `hours`) equal it on that date, and the
    date AL5 then reaches `_RSI_AL5_TARGET`, with the ladder's own median gap.
    A gap of None means the survey's share is beyond any gap from 0 to 20
    years ('sooner': above the ladder even with AL5 right behind AL4). None if
    the ladder will not fit."""
    rows = load_rsi_automation()
    base = _tk_ladder_curve(hours)
    if base is None:
        return None
    start, centre = _tk_ladder_start()
    _b, _i, slope4 = _rsi_auto_fit(rows)
    slope = slope4                       # the median rate is the fit's
    lag = _rsi_al5_lag(rows)
    median_gap = lag['lag']
    to_target = (_logit(_RSI_AL5_TARGET / 100) - centre) / slope

    def human_at(gap, when):
        t, share = _tk_ladder_curve(hours, lag_days=np.array([gap]))
        return float(np.interp((when - start).days / 365.25, t, share[0]))
    out = []
    for label, d, staff in _TK_STAFF_SURVEY_AI_SHARE[1:]:
        when = datetime.strptime(d, '%Y-%m-%d')
        target = 1 - staff / 100
        lo, hi = 0.0, 20 * 365.25
        if human_at(lo, when) > target:
            out.append((label, staff, "sooner", None))
            continue
        if human_at(hi, when) < target:
            out.append((label, staff, None, None))
            continue
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if human_at(mid, when) < target else (lo, mid)
        gap = (lo + hi) / 2
        out.append((label, staff, gap, start + timedelta(days=to_target + gap)))
    return {"median_gap": median_gap,
            "median_date": start + timedelta(days=to_target + median_gap), "survey": out}


def _tk_staff_al5_note():
    """Hover text for the AL5 card: the gaps and dates the staff survey implies."""
    check = _tk_staff_al5_check()
    if check is None:
        return ""
    shares, gaps = [], []
    for label, staff, gap, date in check["survey"]:
        shares.append(f"{staff}% of the work by {label}")
        if gap == "sooner":
            gaps.append(f"the {label} figure needs AL5 right behind AL4")
        elif gap is None:
            gaps.append(f"the {label} figure is out of this ladder's reach")
        else:
            gaps.append(f"the {label} figure implies a {gap / 30.44:.0f}-month AL4-to-AL5 gap "
                        f"(AL5 at {_RSI_AL5_TARGET:.0f}% around {date:%b %Y})")
    return (" Cross-check: Anthropic Staff (August 2026 poll, 1,334 respondents, median) expect AI "
            "to do " + " and ".join(shares) + ". Through the Takeoff tab's human hours per "
            "level, " + " and ".join(gaps) + ", against the "
            f"ladder's median {check['median_gap'] / 30.44:.0f}-month gap "
            f"({check['median_date']:%b %Y}). Self-reported, and a share of work, not of hours.")


def _tk_activity_path():
    """Each activity's human hours per level, as a share of an unassisted
    researcher's total: its stage's hours
    split among the stage's activities in proportion to their priors at that
    level, so the activities sum to the model's stages exactly. Returns
    (hours, years, shares), shares one row per activity over the coming years
    on the automation index's projection (median AL4->AL5 gap), or None if
    the ladder will not fit."""
    stage_hours = _TK_AL_HUMAN_HOURS
    stage_of = dict(zip(takeoff.WORKFLOW_KEYS, range(3)))
    prior = {k: sum(np.array(h) for _n, s, h in _TK_ACTIVITIES if s == k)
             for k in takeoff.WORKFLOW_KEYS}
    hours = []
    for _n, key, h in _TK_ACTIVITIES:
        stage = np.array(stage_hours[stage_of[key]]) * prior[key][0]
        hours.append(tuple(float(v) for v in np.divide(
            stage * np.array(h), prior[key], out=np.zeros(6), where=prior[key] > 0)))
    curves = [_tk_ladder_curve(h, monotone=False) for h in hours]
    if any(c is None for c in curves):
        return None
    return hours, curves[0][0], np.array([c[1] for c in curves])


# Weight of the next-step study, against the automation index's ladder, in
# research direction's human-hours curve (an average of the dates each gives).
_TK_NEXTSTEP_WEIGHT = 0.5


def _tk_nextstep_curves(n, seed, years=40.0, today=None):
    """(years ahead, one research-direction curve per draw) from the next-step
    study: the researcher's odds of picking the better step, in excess of the
    odds left at the study's own ceiling (`_RSI_DIR_TARGET`, what a judge shown
    the finished session reaches), so direction still needs people in
    proportion to what they add past that ceiling. Each draw climbs from the
    fit's value today at its own rate, lognormal around the fit over the "next-step reaches
    90%" card's range, from a fixed seed. None if the fit is flat."""
    frontier = datasets.rsi_dir_frontier_all()
    base, icpt, slope = _rsi_dir_fit(frontier)
    if slope <= 0:
        return None
    dt_lo, dt_hi = _rsi_dir_dt_ci(frontier, round(np.log(2) / slope))
    rng = np.random.default_rng(int(seed) + 11)
    rate = np.log(2) / np.exp(rng.normal(np.log(np.log(2) / slope),
                                         (np.log(dt_hi) - np.log(dt_lo)) / (2 * 1.282), n))
    today = today or datetime.now()
    start = icpt + slope * (today - base).days
    t = np.linspace(0, years, int(years * 24) + 1)
    p = _inv_logit(start + rate[:, None] * t[None, :] * 365.25)
    ceiling = _RSI_DIR_TARGET / 100
    floor_odds = (1 - ceiling) / ceiling
    excess = np.maximum((1 - p) / p - floor_odds, 0)
    return t, np.maximum(excess / excess[:, :1], 1e-6)


# How research stages share the automation index's climb (`tk_stage_trend`).
_TK_TREND_SAME = "Same trend for all work"
_TK_TREND_SCALED = "By type of work, scaled to the index"
_TK_TREND_OWN = "By type of work, each at its own rate"
_TK_TREND_MIX = "By type of work, weighing both speeds"
_TK_STAGE_TRENDS = (_TK_TREND_MIX, _TK_TREND_SAME, _TK_TREND_SCALED, _TK_TREND_OWN)
_TK_DEFAULTS["tk_stage_trend"] = _TK_TREND_MIX
# `_TK_TREND_MIX`: the odds, before Anthropic's October readings, that every type
# moves at the index's speed (%), and the spread (half-normal scale, log-odds) of the
# shock all types share in a quarter. Judgments.
_TK_DEFAULTS["tk_index_speed_prior"] = 50.0
_TK_SPLIT_SHOCK = 0.5


def _tk_blend_in_time(t, a, b, weight):
    """Per draw, the curve that reaches each level at `weight` of the way from
    when curve `a` reaches it to when `b` does (both relative to their start,
    non-increasing, rows per draw): an average of dates, not of values, so the
    blend's crossing of any bar lies between the two curves' crossings."""
    levels = np.geomspace(1.0, 1e-6, 600)
    out = np.empty_like(a)
    for i in range(len(a)):
        ta = np.interp(-np.log(levels), -np.log(np.maximum(a[i] / a[i, 0], 1e-6)), t)
        tb = np.interp(-np.log(levels), -np.log(np.maximum(b[i] / b[i, 0], 1e-6)), t)
        when = np.maximum.accumulate((1 - weight) * ta + weight * tb)
        out[i] = np.interp(t, when, levels, right=levels[-1])
    return out


def _tk_ladder_curves(hours, n, seed, trend=_TK_TREND_SAME,
                      prior=_TK_DEFAULTS["tk_index_speed_prior"] / 100):
    """(years, the stages' weighted curve, [one curve per stage]), each one
    row per draw: `_tk_ladder_curve` at `hours` (stages x levels) with each
    draw's own AL4->AL5 gap, the AL5 card's floored lognormal
    (`_rsi_al5_gap_shape`), from a fixed seed so reruns pair. A split `trend`
    puts each activity on its own path (`_tk_split_shares`). None if the ladder
    will not fit."""
    gaps = _tk_gap_draws(n, seed)
    if gaps is None:
        return None
    overall = _tk_ladder_curve(hours, lag_days=gaps)
    if overall is None:
        return None
    if trend != _TK_TREND_SAME:
        t = overall[0]
        stages = np.minimum.accumulate(_tk_split_shares(
            t * 365.25, gaps, *_tk_split_draws(trend, n, seed, prior)), axis=-1)
        return t, np.tensordot(takeoff.WORKFLOW_WEIGHTS, stages, axes=1), list(stages)
    return (*overall, [_tk_ladder_curve(h, lag_days=gaps)[1] for h in hours])


def _tk_type_weights(names):
    """Each task type's share of the typed work, by unassisted hours."""
    w = dict.fromkeys(names, 0.0)
    for name, _s, hours in _TK_ACTIVITIES:
        if name in _OPENAI_ONET_FOR_ACTIVITY:
            w[_OPENAI_ONET_FOR_ACTIVITY[name]] += hours[0]
    return np.array(list(w.values())) / sum(w.values())


def _tk_type_points():
    """(type names, days from today, log-odds types x months) of the AL4+ shares
    over the months where every type has left zero."""
    return _tk_logit_points(*load_rsi_by_type())


def _tk_logit_points(dates, shares):
    """`_tk_type_points` for any {group: monthly shares}."""
    keep = np.all([v > 0 for v in shares.values()], axis=0)
    days = np.array([(d - _tk_ladder_start()[0]).total_seconds() / 86400
                     for d, k in zip(dates, keep) if k])
    return list(shares), days, np.array([_logit(v[keep]) for v in shares.values()])


def _tk_type_fits():
    """{task type: (log-odds today, slope per day)}: OLS over `_tk_type_points`."""
    names, days, y = _tk_type_points()
    return {k: fit_line(days, row) for k, row in zip(names, y)}


def _tk_type_draws(n, seed):
    """(log-odds today, slope per day), each types x draws: the posterior of
    each type's line under a flat prior, slopes kept positive, one noise
    variance pooled across types (three points each leave one degree of freedom)."""
    _names, days, y = _tk_type_points()
    icpt, slope = np.array(list(_tk_type_fits().values())).T
    mid, sxx = days.mean(), ((days - days.mean()) ** 2).sum()
    dof = y.shape[0] * (len(days) - 2)
    sse = ((y - icpt[:, None] - slope[:, None] * days) ** 2).sum()
    rng = np.random.default_rng(int(seed) + 13)
    sd = np.sqrt(sse / rng.chisquare(dof, n))
    level = (icpt + slope * mid)[:, None] + sd / np.sqrt(len(days)) * rng.normal(size=(len(y), n))
    z = rng.normal(size=(len(y), n))
    for _ in range(50):
        slopes = slope[:, None] + sd / np.sqrt(sxx) * z
        bad = slopes <= 0
        if not bad.any():
            break
        z[bad] = rng.normal(size=int(bad.sum()))
    slopes = np.maximum(slopes, 1e-6)
    return level - slopes * mid, slopes


def _tk_speed_evidence():
    """[(miss at the index's speed, miss at the types' own, noise variance)], in
    log-odds, for two readings of the last quarter: the split's tasks, and whole
    workstreams by how fuzzy they are (`load_rsi_by_fuzziness`). Either speed is one
    constant across a reading's groups, so each reading's evidence is its weighted
    mean miss, and the noise is its groups' scatter about their own earlier pace."""
    names, days, y = _tk_type_points()
    w = _tk_type_weights(names)
    _names, days_w, y_w = _tk_logit_points(*load_rsi_by_fuzziness())
    rows, start = load_rsi_automation(), _tk_ladder_start()[0]
    at = lambda d: _logit(min(rows, key=lambda r: abs(
        (r["date"] - start).total_seconds() / 86400 - d))["al4"] / 100)
    own_rate = float(w @ (y[:, -2] - y[:, -3])) / (days[-2] - days[-3])
    out = []
    # The workstream fifths hold equal numbers of workstreams.
    for v, d, k in ((y, days, w), (y_w, days_w, np.full(len(y_w), 1 / len(y_w)))):
        moved, gap = v[:, -1] - v[:, -2], d[-1] - d[-2]
        turn = moved - (v[:, -2] - v[:, -3]) / (d[-2] - d[-3]) * gap
        out.append((float(k @ moved) - (at(d[-1]) - at(d[-2])),
                    float(k @ moved) - own_rate * gap,
                    float(np.var(turn, ddof=1) * (k @ k))))
    return out


def _tk_index_speed_odds(prior):
    """P (0-1) that the types move at the index's speed, not their own, from
    `prior` and how well each speed forecasts the last quarter (`_tk_speed_evidence`).
    Misses are normal: the reading's noise plus a shock all its groups share, drawn
    apart for each reading, its half-normal scale `_TK_SPLIT_SHOCK` common and
    integrated out."""
    tau = np.linspace(0, 6 * _TK_SPLIT_SHOCK, 2001)
    logs = np.zeros((2, len(tau))) - tau ** 2 / 2 / _TK_SPLIT_SHOCK ** 2
    for *misses, noise in _tk_speed_evidence():
        var = tau ** 2 + noise
        for i, m in enumerate(misses):
            logs[i] -= m ** 2 / 2 / var + np.log(var) / 2
    like = np.exp(logs).sum(axis=1)
    p = float(np.clip(prior, 0, 1))
    return float(p * like[0] / (p * like[0] + (1 - p) * like[1]))


def _tk_split_al4(days, shared, lines=None):
    """AL4's log-odds at `days` from today, activities (`_TK_ACTIVITIES`) x draws x
    days, each on its task type's line (`lines`, types x draws; default the
    fit). In a draw whose `shared` is true, one shift a day, common to every type,
    makes their average (weighted by unassisted hours) the index's own share, so
    the types set only who leads and who trails. An activity with no type (work
    AI created, and verification) stays on the index."""
    days = np.asarray(days, dtype=float)
    names = _tk_type_points()[0]
    index = _tk_ladder_start()[1] + _rsi_auto_fit(load_rsi_automation())[2] * days
    if lines is None:
        lines = [np.array(v)[:, None] for v in zip(*_tk_type_fits().values())]
    shared = np.broadcast_to(np.atleast_1d(shared), (lines[0].shape[1],))
    y = lines[0][..., None] + lines[1][..., None] * days
    if shared.any():
        base, w = y[:, shared], _tk_type_weights(names)[:, None, None]
        # Newton on the smaller side of the share, in logs, so both tails resolve;
        # the shift lies between the index less the highest and the lowest line.
        sign = np.where(index > 0, -1.0, 1.0)
        goal = -np.logaddexp(0, -sign * index)
        lo, hi = index - base.max(axis=0), index - base.min(axis=0)
        shift = (lo + hi) / 2
        for _ in range(12):
            p = _inv_logit(sign * (base + shift))
            total = (w * p).sum(axis=0)
            step = (np.log(total) - goal) * total / (w * p * (1 - p)).sum(axis=0)
            shift = np.clip(shift - sign * step, lo, hi)
            if np.abs(step).max() < 1e-7:
                break
        y[:, shared] = base + shift
    flat = np.broadcast_to(index, y.shape[1:])
    return np.array([y[names.index(_OPENAI_ONET_FOR_ACTIVITY[a[0]])]
                     if a[0] in _OPENAI_ONET_FOR_ACTIVITY else flat for a in _TK_ACTIVITIES])


def _tk_split_draws(trend, n, seed, prior):
    """(shared, lines) for `n` scenarios under a split `trend`: which draws run at
    the index's speed, all, none or, weighing both, each with the odds
    `_tk_index_speed_odds` leaves, and each draw's line per type."""
    odds = {_TK_TREND_SCALED: 1.0, _TK_TREND_OWN: 0.0}.get(trend)
    if odds is None:
        odds = _tk_index_speed_odds(prior)
    # An even spread shuffled, so the share of scenarios is the odds, not a draw of them.
    u = np.random.default_rng(int(seed) + 17).permutation((np.arange(n) + 0.5) / n)
    return u < odds, _tk_type_draws(n, seed)


def _tk_even_interp(x, start, step, y):
    """Linear interpolation of `y` (draws x grid) at `x` (draws x points) on an even
    grid from `start`, held past its ends."""
    at = np.clip((x - start) / step, 0, y.shape[1] - 1.000001)
    i = at.astype(int)
    f = at - i
    return np.take_along_axis(y, i, 1) * (1 - f) + np.take_along_axis(y, i + 1, 1) * f


# The split paths' grid, days from today: before it AL4 is ~0, after it ~100%.
_TK_SPLIT_GRID = np.arange(-8 * 365.0, 12 * 365.0, 15.0)


def _tk_split_levels(days, gaps, shared, lines=None):
    """Per activity, (AL4, AL5) shares, draws x days, AL5 trailing by each draw's `gaps`."""
    days = np.asarray(days, dtype=float)
    grid, step = _TK_SPLIT_GRID, _TK_SPLIT_GRID[1] - _TK_SPLIT_GRID[0]
    done = {}
    for (name, _s, _h), path in zip(_TK_ACTIVITIES, _tk_split_al4(grid, shared, lines)):
        kind = _OPENAI_ONET_FOR_ACTIVITY.get(name)
        if kind not in done:
            path = np.broadcast_to(path, (len(gaps), len(grid)))
            done[kind] = tuple(_inv_logit(_tk_even_interp(
                np.broadcast_to(x, (len(gaps), len(days))), grid[0], step, path))
                for x in (days, days - gaps[:, None]))
        yield done[kind]


def _tk_split_shares(days, gaps, shared, lines=None):
    """Human share of each stage's hours (stages x draws x days) with each
    activity on its own path (`_tk_split_levels`). AL2 and AL3, unpublished by
    type, stay on the index's fits, nested above AL4."""
    rows = load_rsi_automation()
    days, gaps = np.asarray(days, dtype=float), np.atleast_1d(gaps)
    start = _tk_ladder_start()[0]
    cum = {}
    for k in ("al2", "al3"):
        b, icpt, sl = _rsi_auto_level_fit(rows, k)
        cum[k] = _inv_logit(icpt + sl * ((start - b).total_seconds() / 86400 + days))
    out = np.zeros((len(takeoff.WORKFLOW_KEYS), len(gaps), len(days)))
    for (_n, stage, h), (al4, al5) in zip(_TK_ACTIVITIES,
                                          _tk_split_levels(days, gaps, shared, lines)):
        al3 = np.maximum(cum["al3"], al4)
        al2 = np.maximum(cum["al2"], al3)
        out[takeoff.WORKFLOW_KEYS.index(stage)] += (
            (1 - al2) * h[1] + (al2 - al3) * h[2] + (al3 - al4) * h[3] + (al4 - al5) * h[4])
    return out / np.array(takeoff.WORKFLOW_WEIGHTS)[:, None, None]


def _tk_split_path(trend, days, prior):
    """Human share per stage (stages x days, 0-1) on the fitted lines at the index's
    median AL5 gap; weighing both speeds, their average at the odds."""
    odds = {_TK_TREND_SCALED: 1.0, _TK_TREND_OWN: 0.0}.get(trend)
    odds = _tk_index_speed_odds(prior) if odds is None else odds
    gap = np.array([_rsi_al5_lag(load_rsi_automation())["lag"]])
    return sum(w * _tk_split_shares(days, gap, which)[:, 0]
               for w, which in ((odds, True), (1 - odds, False)) if w)


def _tk_gap_draws(n, seed):
    """Each scenario's AL4-to-AL5 gap in days, from a fixed seed so reruns pair;
    None if the ladder will not fit."""
    lag = _rsi_al5_lag(load_rsi_automation())
    if lag is None:
        return None
    floor, mu, sigma = _rsi_al5_gap_shape(lag['lag'], lag['slow'], lag['floor'])
    return floor + np.exp(np.random.default_rng(int(seed) + 7).normal(mu, sigma, n))


def _tk_al5_years(n, seed, trend, prior, target=_RSI_AL5_TARGET):
    """Years of progress at today's pace until AL5 covers `target`% of all work, one
    per scenario on the same gaps and lines as its human hours; None if the
    ladder will not fit."""
    gaps = _tk_gap_draws(n, seed)
    slope = _rsi_auto_fit(load_rsi_automation())[2]
    if gaps is None or slope <= 0:
        return None
    if trend == _TK_TREND_SAME:
        return np.maximum((_logit(target / 100) - _tk_ladder_start()[1]) / slope + gaps, 0) / 365.25
    days = np.arange(0.0, 40 * 365.25, 15.0)
    w = np.array([h[0] for _n, _s, h in _TK_ACTIVITIES])
    share = sum(k * al5 for k, (_a, al5) in zip(w / w.sum(), _tk_split_levels(
        days, gaps, *_tk_split_draws(trend, n, seed, prior))) if k)
    hit = share >= target / 100
    return np.where(hit.any(axis=1), days[np.argmax(hit, axis=1)] / 365.25, np.inf)


def _tk_stage_starts(trend, prior):
    """Each stage's human share today (%) under `trend`, keyed like its setting."""
    if trend == _TK_TREND_SAME:
        return _tk_ladder_stage_starts(load_rsi_automation())
    return {f"tk_human_{k}": round(float(100 * v), 1)
            for k, v in zip(takeoff.WORKFLOW_KEYS, _tk_split_path(trend, [0.0], prior)[:, 0])}


_TK_DEFAULTS.update(_tk_human_calibration())
_TK_DEFAULTS.update(_tk_stage_starts(_TK_DEFAULTS["tk_stage_trend"],
                                     _TK_DEFAULTS["tk_index_speed_prior"] / 100))

# Today's pace (METR's assessment): its own grey, not Compute's blue.
_TK_PACE_COLOR = "#7f8c8d"

# The input exponent r is defined against; difficulty = this / r.
_TK_R_REF_PARALLEL = takeoff.DEFAULTS["parallelization"]


def _tk_reset():
    st.session_state.update(_TK_DEFAULTS)
    st.session_state.pop("_tk_coding_auto", None)
    st.session_state["us_ship_lag"] = _SHIP_LAG_DEFAULTS["us_ship_lag"]
    st.session_state["cn_ship_lag"] = _SHIP_LAG_DEFAULTS["cn_ship_lag"]
    st.session_state.update(_EXPORT_LAW_DEFAULTS)
    st.session_state.pop("_tk_fit_message", None)


def _tk_fit_workflow(stage):
    try:
        rate = np.log(2) * 12 / st.session_state["tk_software_months"] \
            + np.log(st.session_state["tk_compute_growth"])
        fit = takeoff.calibrate_workflow(
            st.session_state["tk_measure_baseline"], st.session_state["tk_measure_before"],
            st.session_state["tk_measure_now"], st.session_state["tk_cal_capability"],
            rate, st.session_state["tk_human_floor"])
        if not 1 <= fit["half_months"] <= 60:
            raise ValueError("The fitted halving time is outside the supported 1–60 month range.")
        st.session_state["tk_human_" + stage] = fit["human_now"]
        st.session_state["tk_half_" + stage] = fit["half_months"]
        st.session_state["_tk_fit_message"] = (
            f"Applied matched hours: {fit['human_now']:.1f}% human work today; "
            f"{fit['half_months']:.1f} months per halving at today’s capability pace.")
    except ValueError as exc:
        st.session_state["_tk_fit_message"] = str(exc)


_TK_LOOP_HTML = (
    '<div class="vp-loop">'
    '<span class="vp-loop-box">Today’s AI<small>helps write code, run and '
    'judge experiments</small></span>'
    '<span class="vp-loop-arrow">→</span>'
    '<span class="vp-loop-box">Faster research<small>more ideas tested per month'
    '</small></span>'
    '<span class="vp-loop-arrow">→</span>'
    '<span class="vp-loop-box">Better algorithms<small>same compute, more '
    'capability</small></span>'
    '<span class="vp-loop-arrow">→ trained into →</span>'
    '<span class="vp-loop-box">The next model<small>which helps more, and needs '
    'people less</small></span>'
    '<span class="vp-loop-arrow">↺ repeat</span></div>')

# Pace levels a reader can hold onto; drawn as guides on the pace chart.
_TK_PACE_GUIDES = (2, 5, 10)

# Top of the pace chart's view; FOOM scenarios run off it.
_TK_PACE_VIEW = 1000

# The capability chart's: with difficulty held, judgment alone runs thousands-fold.
_TK_CAPABILITY_VIEW = 1e6

# Chart 1 opens a year back. Nothing is simulated before today, so the past
# is reconstructed: each scenario's pace runs log-linearly from 1x at the
# middle of 2025 (the baseline year, 1x by definition) to its own value today.
_TK_HISTORY_DAYS = 365
_TK_BASELINE_MID = datetime(2025, 7, 2)


def _tk_pace_history(today_draws, today):
    """(dates, [10, 50, 90] quantiles) of the reconstructed past pace."""
    span = (today - _TK_BASELINE_MID).days
    days = np.arange(-_TK_HISTORY_DAYS, 1, 7, dtype=float)
    days[-1] = 0.0
    frac = np.clip((days + span) / span, 0.0, None)
    paths = np.exp(np.log(today_draws)[:, None] * frac[None, :])
    return ([today + timedelta(days=float(d)) for d in days],
            np.quantile(paths, [.1, .5, .9], axis=0).T)


def _tk_dates(result, today):
    return [today + timedelta(days=float(y * 365.25))
            for y in result["workflow_progress"]["years"]]


# Judgment and difficulty both run to thousands-fold and largely cancel; the
# view stops at this multiple either way so the product stays readable.
_TK_FACTOR_VIEW = 100


def _tk_mult_stops(today, last_year, rsi_t):
    """The dates the multiplication can be read at, as (label, years from today):
    today and every month's end through 2030 inside the charts' `last_year`; and the
    default pick, the month-end nearest the median RSI `rsi_t` (else the last)."""
    stops = [("Today", 0.0)]
    m = datetime(today.year, today.month, 1)
    while m.year <= 2030:
        nxt = datetime(m.year + (m.month == 12), m.month % 12 + 1, 1)
        end_of = nxt - timedelta(days=1)
        t = (end_of - today).days / 365.25
        if 0 < t <= last_year:
            stops.append((f"{end_of:%b %Y}", t))
        m = nxt
    auto = min(stops, key=lambda x: abs(x[1] - rsi_t))[0] \
        if np.isfinite(rsi_t) else stops[-1][0]
    return stops, auto


def _tk_pace_labor(pace, parallel, rho, transfer):
    """(labor, raw AI speedup) that would give research `pace`× its 2024–25
    level through the model's research mean, experiment compute on trend:
    pace = CES_rho(labor^parallel, 1), labor = 1 − T + T × raw. (None, None)
    where labor alone cannot reach `pace` (rho < 0 caps it at 2^(−1/rho))."""
    if pace <= 1:
        return 1.0, 1.0
    if abs(rho) < 1e-9:
        labor = pace ** (2 / parallel)
    else:
        inner = 2 * pace ** rho - 1
        if inner <= 0:
            return None, None
        labor = inner ** (1 / (parallel * rho))
    return labor, (labor - 1 + transfer) / transfer


def _tk_evidence_chain(params):
    """Every number on the way from the evidence to the pace, live: today's pace
    from ECI growth, the capability yardstick, each judgment reading, the coding
    reading and the experiment calibration. `params` is the run's (its
    `taste_slope` is the value used, after the calibration blend)."""
    ss = st.session_state.get
    E = float(ss("tk_eci_today", _TK_ECI_TODAY))
    hist = _tk_hist_compute_rate()
    rates = _tk_eci_rates(takeoff.DEFAULTS, hist)
    c_pts, a_pts = rates["compute"] * hist, rates["algo_ppy"]
    pace_d, pace_v = _metr_pace_series()
    e_raw = _metr_local_slope(pace_d, pace_v, [pace_d[-1]])[0][0]
    pace_fr = _tk_trained_frontier()
    base_rows = [m for m in _eci_pace_frontier("US best")
                 if _TK_PACE_BASE[0] <= m['date'] < _TK_PACE_BASE[1]]
    ex = load_rsi_experiments()
    yrs = (ex[-1]['date'] - ex[0]['date']).days / 365.25
    h0, h1 = _tk_window_human_shares(load_rsi_automation(), ex, _TK_AL_HUMAN_HOURS)
    comp = float(ss("tk_cal_compute", _TK_DEFAULTS["tk_cal_compute"]))
    cap = float(ss("tk_cal_capability", _TK_DEFAULTS["tk_cal_capability"]))
    T_set = float(ss("tk_transfer", _TK_DEFAULTS["tk_transfer"])) / 100
    # The readings are shown, not used, when transfer is off; read them at 1.
    T = T_set if T_set > 0 else 1.0
    _b, _i, slope = _rsi_dir_fit(datasets.rsi_dir_frontier_all())
    odds_y = float(np.exp(slope * 365.25))
    e_tv = _tk_tasteval_taste(ex, cap, T, E)
    c_ns = _tk_nextstep_taste(datasets.rsi_dir_frontier_all(), ex, cap, T)
    tv = [(per, 2 ** (E / per), 2 ** (_TK_TASTEVAL_TO_QUALITY * E / per), e)
          for per, e in zip(_TASTEVAL_ECI_PER_DOUBLING, e_tv)]
    rows = load_rsi_survey()
    _sbase, s_icpt, s_slope = _rsi_survey_fit(rows)
    survey_y = float(np.exp(s_slope * 365.25))            # growth of the gain over no AI
    survey_now = 1 + float(np.exp(s_icpt + s_slope * (datetime.now() - rows[0]['date']).days))
    sw0 = float(ss("tk_software_months", _TK_DEFAULTS["tk_software_months"]))
    copies_y = _tk_copies_yearly(load_rsi_automation(),
                                 dict(_TK_MODEL_DEFAULTS, software_months=sw0))
    # The parts `_tk_copies_yearly` combines, for the math section.
    cp_h = _tk_ladder_human_share(_tk_ladder_start_row())
    cp_s = _TK_MODEL_DEFAULTS["ai_speed"]
    cp_g = _tk_speedup_yearly(dict(_TK_MODEL_DEFAULTS, software_months=sw0))
    eg = ex[-1]['mult'] / ex[0]['mult']
    speedup = _tk_window_speedup(params, cap, comp)
    exp_sw = (cap / comp) ** params["exp_software"]
    auto = _tk_automation_growth(load_rsi_automation(), ex, params["ai_speed"], speedup,
                                 _TK_AL_HUMAN_HOURS)
    uplift = float(params["human_uplift"])
    draws = _tk_uplift_draws(uplift)
    cal = takeoff.calibrate_feedback(
        eg, comp, cap, float(ss("tk_cal_yield", 1.0)), float(ss("tk_cal_validated", 0)) or None,
        transfer=T, coding_slope=params["coding_slope"], parallel=params["parallelization"],
        substitution=params["substitution"], uplift=draws,
        amdahl=_tk_window_amdahl(load_rsi_automation(), ex, params["ai_speed"], speedup,
                                 _TK_AL_HUMAN_HOURS),
        experiment_software=exp_sw) if T_set > 0 else None
    coding_fit = _tk_coding_fit(uplift, cap, comp, sw0)
    coding_e1 = float(np.log(survey_y / copies_y) / np.log(cap ** (1 / yrs)))
    labor_need, raw_need = _tk_pace_labor(
        (E - c_pts) / a_pts, params["parallelization"], params["substitution"], T)
    return {
        "labor_need": labor_need, "raw_need": raw_need,
        "E": E, "c_pts": c_pts, "a_pts": a_pts, "pace": (E - c_pts) / a_pts,
        "years": yrs, "compute": comp, "cap": cap, "cap_y": cap ** (1 / yrs), "T": T,
        "compute_y": comp ** (1 / yrs), "software": cap / comp,
        "sw_base_months": sw0, "sw_default": takeoff.DEFAULTS["software_months"],
        "pt_per_dbl": rates["compute"] * np.log(2),
        "ce_months": 12 * rates["compute"] * np.log(2) / rates["algo_ppy"],
        "sw_months": sw0 / ((E - c_pts) / a_pts),
        "transfer_off": T_set <= 0,
        "odds_y": odds_y, "value_y": odds_y ** _TK_ODDS_TO_JUDGMENT,
        "odds_power": _TK_ODDS_TO_JUDGMENT,
        "e_ns": c_ns,
        "tv": tv, "tv_power": _TK_TASTEVAL_TO_QUALITY,
        "judgment_set": float(ss("tk_taste_slope", _TK_DEFAULTS["tk_taste_slope"])),
        "judgment_used": float(params["taste_slope"]),
        "survey_y": survey_y, "copies_y": copies_y, "coding": float(params["coding_slope"]),
        "survey_now": survey_now, "survey_last": rows[-1]['uplift'],
        "survey_last_name": rows[-1]['name'], "survey_n": len(rows),
        "cp_h": cp_h, "cp_s": cp_s, "cp_g": cp_g,
        "cp_months": sw0,
        "cp_copies": _TK_MODEL_DEFAULTS["ai_copies"],
        "cp_copies_compute": _TK_MODEL_DEFAULTS["copies_compute"],
        "cp_speed_slope": _TK_MODEL_DEFAULTS["speed_slope"],
        "cp_compute_y": _TK_MODEL_DEFAULTS["compute_growth"],
        "coding_e1": coding_e1, "coding_ev": coding_fit,
        "coding_target": 1 - T + T * cap ** coding_e1,
        "uplift": uplift, "uplift_band": _tk_uplift_band(uplift),
        "copies_fit": _tk_copies_yearly(load_rsi_automation(),
                                        dict(_TK_MODEL_DEFAULTS, software_months=sw0), draws,
                                        1 - T + T * cap ** (coding_fit / yrs)),
        "cp_before": 1 / (cp_h + (1 - cp_h) / cp_s),
        "cp_after": 1 / (cp_h + (1 - cp_h) / (cp_s * cp_g)),
        "exp_growth": eg, "parallel": params["parallelization"],
        "compute_part": (comp * exp_sw) ** params["parallelization"],
        "exp_sw": exp_sw, "exp_software": float(params["exp_software"]),
        "residual": cal["resource_adjusted_growth"] if cal else None,
        "automation": auto, "fitted": cal["quality_slope"] if cal else None,
        "cal_weight": float(ss("tk_cal_weight", _TK_DEFAULTS["tk_cal_weight"])),
        # Where each input above comes from, for the math section.
        "E_default": _TK_ECI_TODAY, "E_raw": e_raw, "E_last": pace_fr[-1],
        "E_bw_months": 12 * _METR_PACE_BW_YEARS,
        "hist_oom": hist / np.log(10), "hist_y": float(np.exp(hist)),
        "dc_since": _DC_DEFAULTS["dc_cty_since"],
        "dc_horizon_months": round(_DC_CTY_PLAN_HORIZON_DAYS / 30.44),
        "per_oom": rates["compute"] * np.log(10), "fit_n": rates["fit_n"],
        "fit_margin": rates["fit_margin"], "flop_margin": _CC_FG_FLOP_MARGIN,
        "base_ppy": rates["ppy"], "base_n": len(base_rows),
        "base_from": _TK_PACE_BASE[0], "base_to": _TK_PACE_BASE[1],
        "ex_from": ex[0]['date'], "ex_to": ex[-1]['date'],
        "ex_m0": ex[0]['mult'], "ex_m1": ex[-1]['mult'],
        "ns_n": len(datasets.rsi_dir_frontier_all()), "ns_from": datasets.rsi_dir_frontier_all()[0]['date'],
        "ns_to": datasets.rsi_dir_frontier_all()[-1]['date'],
        "ns_first": datasets.rsi_dir_frontier_all()[0]['better'],
        "ns_last": datasets.rsi_dir_frontier_all()[-1]['better'],
        "judgment_mean": float(np.exp(np.mean(np.log(np.maximum(
            [c_ns, *e_tv], 1e-3))))),
        "survey_from": rows[0]['date'],
        "h0": h0, "h1": h1, "ai_speed": float(params["ai_speed"]),
        "ai_copies": float(params["ai_copies"]),
        "copies_growth": speedup,
        "copies_compute": float(params["copies_compute"]),
        "speed_slope": float(params["speed_slope"]),
        "coding_factor": cal["coding_factor"] if cal else None,
        "labor_part": cal["labor_part"] if cal else None,
        "quality": cal["quality"] if cal else None,
        "substitution": float(params["substitution"]),
        "yield": float(ss("tk_cal_yield", 1.0)),
        "stage_w": tuple(float(w) for w in takeoff.WORKFLOW_WEIGHTS),
    }


def _tk_math_mon(d):
    """A date as *Mon YYYY*, for the math section."""
    return d.strftime("%b %Y")


def _tk_math_day(d):
    """A date as *Mon D, YYYY*, for the math section."""
    return f"{d:%b} {d.day}, {d:%Y}"


def _tk_math_elas(c, g, e):
    """The LaTeX line solving g = 1 − T + T·cᵉ for the elasticity e (step 3)."""
    T, cy = c["T"], c["cap_y"]
    return (rf"$$e = \frac{{\ln(({g:.2f} - 1 + {T:g})/{T:g})}}{{\ln {cy:.1f}}} = "
            rf"\frac{{\ln {(g - 1 + T) / T:.2f}}}{{\ln {cy:.1f}}} = {e:.2f}$$")


def _tk_math_per_oom_src(c):
    """Where step 1's ECI points per OOM of compute come from."""
    if c["fit_n"] is None:
        per_oom_src = ("No compute regression gave a usable positive coefficient, so compute "
                       "and algorithms are credited alike per unit of log effective compute: "
                       f"{c['per_oom']:.2f} points per OOM.")
    else:
        sample = (f"{c['fit_n']} frontier-grade models (within {c['fit_margin']:g} ECI of the "
                  f"frontier at release and {c['flop_margin']:g} OOM of the largest training "
                  "run then)" if c["fit_margin"] else f"all {c['fit_n']} models with a known "
                  "training compute (no frontier-grade subset was large enough)")
        per_oom_src = ("the China tab's regression of ECI on log₁₀ training FLOP and release "
                       f"date, fitted on {sample}, gives {c['per_oom']:.2f} ECI points per "
                       "OOM. Release date is held fixed, so algorithms' gains go to the date "
                       "term, not this one.")
    return per_oom_src


def _tk_math_pace(c):
    """Steps 1 and 2: today's pace from ECI, and the effective-compute yardstick."""
    cy, yrs = c["cap_y"], c["years"]
    per_oom_src = _tk_math_per_oom_src(c)
    return [
        "**1. Today's pace, from ECI.** Pace is today's algorithmic ECI growth over "
        "2024–25's.",
        f"*Today's ECI growth, E = {c['E']:g} points a year.* The trained US frontier is "
        "the running best of every US lab's public models at release, plus METR's Anthropic "
        "rows and OpenAI's internal models on Epoch's scale (internal models at first "
        "internal use). Its climb is "
        f"smoothed by a local-linear fit with a {c['E_bw_months']:g}-month Gaussian kernel, "
        f"read at the latest model ({c['E_last']['name']}, {_tk_math_day(c['E_last']['date'])}): "
        f"{c['E_raw']:.2f} points a year, rounded to the nearest 0.5: {c['E_default']:g}."
        + (f" The sidebar sets {c['E']:g} instead." if c['E'] != c['E_default'] else ""),
        f"*Compute's share, {c['c_pts']:.1f} points a year,* is two fits multiplied. "
        "Compute growth: the Data Centers tab's fit to the largest US training run "
        f"(sites from {c['dc_since']}, announced plans through {c['dc_horizon_months']} "
        f"months ahead) grows ×{c['hist_y']:.2f} a year, {c['hist_oom']:.2f} orders of "
        f"magnitude (OOM). Points per OOM: {per_oom_src}",
        rf"$${c['hist_oom']:.3f} \text{{ OOM a year}} \times {c['per_oom']:.2f} \text{{ points per OOM}} = {c['c_pts']:.2f} \text{{ points a year}}$$",
        f"*The 2024–25 baseline, {c['a_pts']:.1f} points a year.* A straight line through "
        f"the US frontier's {c['base_n']} ECI records from {_tk_math_mon(c['base_from'])} to "
        f"{_tk_math_mon(c['base_to'] - timedelta(days=1))} climbs {c['base_ppy']:.2f} points a year. "
        "Less compute's share at the same compute growth (no separate 2024–25 compute rate "
        f"is fitted): {c['base_ppy']:.2f} − {c['c_pts']:.2f} = {c['a_pts']:.2f}.",
        rf"$$\text{{pace}} = \frac{{{c['E']:g} - {c['c_pts']:.2f}}}{{{c['a_pts']:.2f}}} = {c['pace']:.2f}\times$$",
        "Chart 1 starts here. The model's software doubling time at the 2024–25 pace, "
        f"{c['sw_base_months']:g} months ("
        + ("a published figure: Epoch's estimate, Ho et al. 2024, 95% CI 4.5–14.3, "
           "from pretraining alone over 2012–2023; sidebar *Baseline software doubling "
           "time*; step 2 gives the other end"
           if c['sw_base_months'] == c['sw_default'] else
           "sidebar *Baseline software doubling time*; the default is Epoch's published "
           f"{c['sw_default']:g}") + "), becomes "
        f"{c['sw_base_months']:g} ÷ {c['pace']:.2f} = {c['sw_months']:.1f} "
        "months today.",
        "**2. Effective compute, the yardstick.** Effective compute is training compute "
        "times algorithmic efficiency. The evidence window is OpenAI's experiment series, "
        f"{_tk_math_day(c['ex_from'])} to {_tk_math_day(c['ex_to'])}: {yrs:.2f} years. Over it, training "
        "compute grows at step 1's Data Centers rate, and algorithms double every "
        f"{c['sw_months']:.1f} months:",
        rf"$$\text{{compute}} = {c['hist_y']:.2f}^{{{yrs:.2f}}} = {c['compute']:.2f}\times \qquad \text{{algorithms}} = 2^{{{yrs:.2f} \times 12/{c['sw_months']:.1f}}} = {c['software']:.2f}\times$$",
        rf"$$c = ({c['compute']:.2f} \times {c['software']:.2f})^{{1/{yrs:.2f}}} = {c['cap']:.2f}^{{1/{yrs:.2f}}} = {cy:.1f}\times \text{{ a year}}$$",
        "*The baseline doubling is the yardstick's softest input.* ECI history fixes "
        f"algorithms' {c['a_pts']:.2f} points a year, not how many doublings they are. "
        "Read as compute-equivalent, as the definition above says, each doubling would "
        f"buy what a compute doubling buys, {c['pt_per_dbl']:.2f} points ({c['per_oom']:.2f} "
        f"per OOM × log₁₀ 2): {c['a_pts']:.2f} ÷ {c['pt_per_dbl']:.2f} = "
        f"{c['a_pts'] / c['pt_per_dbl']:.1f} doublings a year, one every "
        f"{c['ce_months']:.1f} months. The {c['sw_base_months']:g}-month baseline instead makes "
        f"each algorithmic doubling worth {c['a_pts'] * c['sw_base_months'] / 12:.1f} points, "
        f"{c['a_pts'] * c['sw_base_months'] / 12 / c['pt_per_dbl']:.1f}× a compute doubling: "
        "it treats much of what ECI credits to release date (post-training, RL, data, "
        "inference compute) as something other than efficiency. A faster baseline shrinks "
        "every elasticity below, and faster effective compute ahead largely offsets that "
        "for the RSI date, but not for ultraintelligence, which a faster baseline delays.",
    ]


def _tk_math_judgment(c):
    """Steps 3 and 4: from a growth rate to an elasticity, and judgment's three
    readings."""
    (pre, pre_m, pre_q, pre_e), (post, post_m, post_q, post_e) = c["tv"]
    T = c["T"]
    return [
        f"**3. From a growth rate to an elasticity.** T = {T:.0%} is the share of AI's "
        "gains that carries into research, a prior (sidebar *Extra AI research output that "
        "transfers*); nothing measures it. The model makes a quantity AI drives equal to "
        "1 − T + T·Xᵉ when effective compute is X× today's. A year on, X = c, so a quantity "
        "seen growing g× a year satisfies g = 1 − T + T·cᵉ, which solves to",
        r"$$e = \frac{\ln\left((g - 1 + T)/T\right)}{\ln c}$$",
        "and 10× more effective compute makes that quantity about $10^e$ times bigger.",
        "**4. Judgment, three readings.**",
        f"- *Next-step study (Anthropic):* at moments where a researcher's session went "
        "off-track, a judge compared each model's next step with the researcher's. Over "
        f"{c['ns_n']} frontier models, from winning {c['ns_first']:g}% of comparisons "
        f"({_tk_math_mon(c['ns_from'])}) to {c['ns_last']:g}% ({_tk_math_mon(c['ns_to'])}), a line through the log-odds of that win "
        f"rate against release date grows the odds ×{c['odds_y']:.2f} a year. Picking the "
        "better step more often is not proportionally more research, so judgment is taken "
        f"to grow as the odds to the power {c['odds_power']:g}, a prior halfway between "
        "counting the odds in full (1) and ignoring them (0): "
        f"{c['odds_y']:.2f}^{c['odds_power']:g} = ×{c['value_y']:.2f}.",
        _tk_math_elas(c, c['value_y'], c['e_ns']),
        "- *TasteVal (P-Zero Research, arXiv 2610.06824):* the compute multiplier, the "
        "GPU hours the best human expert needs to reach a score over the hours the model "
        f"needs, doubles every {pre:g} ECI points before GPT-5.2 and every {post:g} after "
        "(the paper's Figure 11; the break is its Chow test). At E = "
        f"{c['E']:g} points a year: $2^{{{c['E']:g}/{pre:g}}}$ = ×{pre_m:.2f} and "
        f"$2^{{{c['E']:g}/{post:g}}}$ = ×{post_m:.1f} a year. The multiplier saves "
        "experiment compute, which carries half the research input at today's balanced "
        f"point, so take the power {c['tv_power']:g}: ×{pre_q:.2f} and ×{post_q:.2f}.",
        _tk_math_elas(c, pre_q, pre_e),
        _tk_math_elas(c, post_q, post_e),
        "The three are combined by geometric mean with equal weights, so the steeper "
        "post-break regime carries a third:",
        rf"$$\text{{judgment}} = \sqrt[3]{{{c['e_ns']:.2f} \times {pre_e:.2f} \times {post_e:.2f}}} = {c['judgment_mean']:.2f}$$",
        (f"With 10× the effective compute, AI picks experiments about "
         f"{10 ** c['judgment_set']:.1f}× more valuable."
         + (f" The sidebar sets {c['judgment_set']:.2f} instead."
            if abs(c['judgment_set'] - c['judgment_mean']) > 0.005 else "")),
    ]


def _tk_math_experiments(c):
    """Step 5: the experiment check, empty when the calibration is off."""
    if c["fitted"] is None:
        return []
    T = c["T"]
    par, w = c["parallel"], c["cal_weight"]
    rho = c["substitution"]
    return [
        "**5. The experiment check.** OpenAI's weekly experiments per active "
        f"experimenter (four-week average) went from {c['ex_m0']:g}× the 2025 level to "
        f"{c['ex_m1']:g}× over the window: ×{c['exp_growth']:.2f}"
        + (f", times a yield change of ×{c['yield']:g}" if c["yield"] != 1 else "")
        + ". The model's research equation splits that growth into compute, AI labor "
        "and judgment, and judgment gets what the other two leave.",
        "*Compute.* Experiment compute grows with training compute, ×"
        f"{c['compute']:.2f} over the window, at returns set by the parallelization "
        f"exponent ({par:g}, a prior: sidebar *Parallelization exponent*)"
        + (f", and each experiment gets cheaper with algorithms: the window's "
           f"algorithmic gain, {c['cap'] / c['compute']:.2f}, to the power "
           f"{c['exp_software']:g} (sidebar *Experiments cheaper with algorithms*), "
           f"×{c['exp_sw']:.2f}" if c["exp_software"] else "") + ":",
        (rf"$$\text{{left after compute}} = \frac{{{c['exp_growth']:.2f}}}{{({c['compute']:.2f} \times {c['exp_sw']:.2f})^{{{par:g}}}}} = \frac{{{c['exp_growth']:.2f}}}{{{c['compute_part']:.2f}}} = {c['residual']:.2f}\times$$"
         if c["exp_software"] else
         rf"$$\text{{left after compute}} = \frac{{{c['exp_growth']:.2f}}}{{{c['compute']:.2f}^{{{par:g}}}}} = \frac{{{c['exp_growth']:.2f}}}{{{c['compute_part']:.2f}}} = {c['residual']:.2f}\times$$"),
        "*AI labor*, two parts, each through transfer T. Coding help grows with "
        f"capability at step 6's elasticity, {c['coding']:.2f}: "
        f"1 − T + T × {c['cap']:.2f}^{c['coding']:.2f}. People's falling share of the "
        f"work: the automation index puts them at {c['h0']:.1%} of research hours at the "
        f"window's start and {c['h1']:.1%} at its end. AI does its share "
        f"{c['ai_speed']:g}× faster (a prior: sidebar *AI speed on automated work*), "
        f"and by the end ×{c['copies_growth']:.2f} as fast in all: more copies from "
        f"algorithms (the window's algorithmic gain, {c['cap'] / c['compute']:.2f}, to "
        f"the power {c['ai_copies']:g}, a prior: sidebar *More AI researchers as "
        f"algorithms improve*) and from inference compute ({c['compute']:.2f} to "
        f"{c['copies_compute']:g}, a prior: sidebar *AI researchers from inference "
        f"compute*), and faster AI (capability, {c['cap']:.2f}, to {c['speed_slope']:g}, "
        "a prior: sidebar *AI work rises with capability*). By Amdahl's law:",
        rf"$$\text{{automation}} = \frac{{{c['h0']:.3f} + {1 - c['h0']:.3f}/{c['ai_speed']:g}}}{{{c['h1']:.3f} + {1 - c['h1']:.3f}/({c['ai_speed']:g} \times {c['copies_growth']:.2f})}} = {c['automation']:.2f}\times$$",
        f"Coding's gain, K = 1 − T + T × {c['cap']:.2f}^{c['coding']:.2f}, reaches "
        f"people's hours at its share θ (sidebar *Human uplift from AI coding*, "
        f"{c['uplift']:g}) and speeds AI's share K^(1−θ)× on top of its copies, so "
        "the automation gain becomes A_θ, with AI's speed at the end that much "
        "higher. Averaged over the scenarios' draws of θ (step 6):",
        rf"$$\text{{labor}} = \left[\operatorname{{mean}}_\theta\, K^{{\theta}} \left(1 - {T:g} + {T:g} \times A_\theta\right)\right]^{{{par:g}}} = {c['coding_factor']:.2f}\times$$",
        "Labor and experiment compute combine as a CES mean with ρ = "
        f"{rho:g} (a prior: sidebar *Labor–compute substitutability*); compute's part "
        "was taken out above, so it enters at 1:",
        (rf"$$\left(\frac{{{c['coding_factor']:.2f}^{{{rho:g}}} + 1}}{{2}}\right)^{{1/({rho:g})}} = {c['labor_part']:.2f}\times$$"
         if abs(rho) > 1e-9 else
         rf"$$\sqrt{{{c['coding_factor']:.2f} \times 1}} = {c['labor_part']:.2f}\times$$"),
        "*Judgment* is the rest, read through T against the window's effective compute "
        "growth (0 if the rest is below 1):",
        rf"$$q = \frac{{{c['residual']:.2f}}}{{{c['labor_part']:.2f}}} = {c['quality']:.2f}\times, \qquad e = \frac{{\ln(({c['quality']:.2f} - 1 + {T:g})/{T:g})}}{{\ln {c['cap']:.2f}}} = {c['fitted']:.2f}$$",
        ("Not used by default: the check counts experiments and holds the use of each "
         "unchanged, so it cannot see better-chosen ones. Step 4's reading stands (sidebar "
         "*Weight on empirical feedback estimate*):" if w == 0 else
         f"Blended with step 4's reading at {w:g}% on this fit (sidebar *Weight on "
         "empirical feedback estimate*):"),
        rf"$${1 - w / 100:g} \times {c['judgment_set']:.2f} + {w / 100:g} \times {c['fitted']:.2f} = \mathbf{{{c['judgment_used']:.2f}}}$$",
    ]


def _tk_math_coding(c):
    """Steps 6 and 7: coding labor from the staff surveys, and what the settings do."""
    cy = c["cap_y"]
    return [
        f"**6. Coding labor.** Anthropic staff surveys put their speedup with AI at "
        f"~{c['survey_now']:.0f}× today on the trend through all {c['survey_n']} readings "
        f"since {_tk_math_mon(c['survey_from'])} (the latest, {c['survey_last_name']}, "
        f"{c['survey_last']:g}×). What compounds is the gain over no AI (1× is no help), so "
        "the line is through ln(speedup − 1) against date: that gain grows "
        f"×{c['survey_y']:.2f} a year, so a year on the trend reads "
        f"~{1 + (c['survey_now'] - 1) * c['survey_y']:.0f}×; ×{c['survey_y']:.2f} is the growth, not "
        "the speedup.",
        "Part of that growth is just running more and faster AI. The automation index, "
        "projected to today, puts people at "
        f"{c['cp_h']:.0%} of the work (its three stages weighted "
        f"{c['stage_w'][0]:g}/{c['stage_w'][1]:g}/{c['stage_w'][2]:g}: direction, "
        "experiments, verification; the hours each automation level leaves people are "
        f"priors, in the human-share tables). AI does the rest {c['cp_s']:g}× faster (the default "
        "of the sidebar's *AI speed on automated work*), and a year of algorithmic "
        f"progress at the baseline doubling ({c['cp_months']:g} months) and of compute "
        f"(×{c['cp_compute_y']:g}) makes AI ×{c['cp_g']:.2f} as fast: algorithms to the "
        f"power {c['cp_copies']:g} and compute to {c['cp_copies_compute']:g} (more copies), "
        f"and effective compute to {c['cp_speed_slope']:g} (faster AI), the defaults under "
        "Advanced. By Amdahl's law the speedup is one over the time the work still takes:",
        rf"$$\frac{{1}}{{{c['cp_h']:.3f} + {1 - c['cp_h']:.3f}/{c['cp_s']:g}}} = {c['cp_before']:.3f}\times \;\to\; \frac{{1}}{{{c['cp_h']:.3f} + {1 - c['cp_h']:.3f}/({c['cp_s']:g} \times {c['cp_g']:.2f})}} = {c['cp_after']:.3f}\times$$",
        f"so more and faster AI adds ×{c['copies_y']:.3f} ({100 * (c['copies_y'] - 1):+.1f}%) a "
        f"year: AI's part is already fast, so people's {c['cp_h']:.0%} sets the pace. "
        "Taking it out leaves "
        f"{c['survey_y']:.2f} ÷ {c['copies_y']:.3f} = ×{c['survey_y'] / c['copies_y']:.2f} a "
        "year for better AI. The gain is T × (AI's raw speedup − 1), so T cancels from its "
        "growth, which is the raw speedup's once that is well past 1. Against effective "
        f"compute's ×{cy:.1f} a year:",
        rf"$$e_1 = \frac{{\ln {c['survey_y'] / c['copies_y']:.2f}}}{{\ln {cy:.1f}}} = \frac{{{np.log(c['survey_y'] / c['copies_y']):.3f}}}{{{np.log(cy):.3f}}} = {c['coding_e1']:.2f}$$",
        "That reads the gain as speeding every hour alike. In the model a share θ of "
        "the coding gain K = 1 − T + T × (effective compute growth)^e speeds people's "
        "hours and the rest speeds only AI's, already fast (sidebar *Human uplift from "
        f"AI coding*, θ = {c['uplift']:g}, each scenario drawing its own, 90% between "
        f"{c['uplift_band'][0]:.2f} and {c['uplift_band'][1]:.2f}). So e is the one "
        "elasticity at which the window's coding labor multiple, K^θ × (1 − T + T × "
        "Amdahl gain with AI's share also sped K^(1−θ)×) over the same without coding "
        "(step 5's parts), averaged over the scenarios' draws, matches what e₁ gives "
        f"at θ = 1, 1 − {c['T']:g} + {c['T']:g} × {c['cap']:.2f}^{c['coding_e1']:.2f} = "
        f"×{c['coding_target']:.2f} over the window:",
        rf"$$e = {c['coding_ev']:.2f}$$",
        (f"With 10× the effective compute, AI's coding help is about "
         f"{10 ** c['coding_ev']:.1f}× bigger. At this e, more and faster AI adds "
         f"×{c['copies_fit']:.3f} a year on top of coding, whose share sped only AI's "
         "work already."
         + (f" The run uses {c['coding']:.2f}, set in the sidebar."
            if abs(c['coding'] - c['coding_ev']) > 0.005 else "")),
        "**7. What they do.** Each month the model's research pace is today's pace × "
        "(people and AI labor, combined with experiment compute) × (judgment) ÷ "
        "(harder ideas). Judgment multiplies everything, so it moves dates most; coding "
        "enters through labor, which buys little when compute is the scarcer input, and "
        "the experiment check partly offsets it (a higher coding number leaves less to "
        "credit to judgment).",
    ]


def _tk_math_labor(c):
    """Step 8: the labor and raw AI speedup today's pace implies, run backwards."""
    T = c["T"]
    lines = []
    par, rho = c["parallel"], c["substitution"]
    if c["labor_need"] is None:
        lines.append(
            f"**8. The labor today's pace implies.** With ρ = {rho:g}, labor alone "
            f"cannot make research {c['pace']:.2f}× faster against experiment compute on "
            "trend, so today's pace needs more than AI labor.")
    elif c["pace"] > 1:
        solve = (rf"$$\text{{labor}} = {c['pace']:.2f}^{{2/{par:g}}} = {c['labor_need']:.1f}\times$$"
                 if abs(rho) < 1e-9 else
                 rf"$$\text{{labor}} = \left(2 \times {c['pace']:.2f}^{{{rho:g}}} - 1\right)^{{1/({par:g} \times {rho:g})}} = {c['labor_need']:.1f}\times$$")
        lines += [
            "**8. The labor today's pace implies.** Run step 7 backwards: if all of "
            f"today's {c['pace']:.2f}× came from AI labor, experiment compute on its trend, "
            f"the research mean (ρ = {rho:g}, parallelization {par:g}) needs labor at",
            solve,
            f"its 2024–25 level, which through T = {T:.0%} is a raw AI speedup of "
            f"({c['labor_need']:.1f} − 1 + {T:g}) ÷ {T:g} = {c['raw_need']:.1f}×. Anthropic's "
            f"staff surveys read ~{c['survey_now']:.0f}× today (step 6) and OpenAI's "
            f"researchers ~{_OPENAI_SURVEY_X:g}× (three months without coding agents to "
            "match one month's work, a survey of 101 in Aug–Sep 2026), so the implied "
            "speedup "
            + ("sits between the two labs' reports"
               if _OPENAI_SURVEY_X <= c['raw_need'] <= c['survey_now'] else
               "falls outside both labs' reports")
            + ". Partly by construction: step 6's elasticity is fitted to Anthropic's "
            "surveys; OpenAI's is not used.",
        ]
    return lines


def _tk_evidence_math(c):
    """Markdown with LaTeX: each step of `_tk_evidence_chain`, numbers filled in,
    every input traced to its fit, source or sidebar prior, and what the result
    means (`test_every_input_is_derived_or_named_as_a_prior`)."""
    lines = (["*AI transfer is 0, so none of these readings reach the dynamics; they are "
              "shown at full transfer.*"] if c.get("transfer_off") else []) + [
        "*Every number below is a fit to named data, a published figure, or a prior, named "
        "by its sidebar setting where it enters. Priors have no measurement behind them.*",
    ]
    lines += _tk_math_pace(c) + _tk_math_judgment(c) + _tk_math_experiments(c)
    lines += _tk_math_coding(c) + _tk_math_labor(c)
    return "\n\n".join(lines)


def _tk_flow_dot(v):
    """Graphviz DOT for evidence -> measured rate -> conversion -> setting ->
    pace factor -> net pace, every step showing its live number
    (`_tk_evidence_chain`, in `v["chain"]`), each row coloured as its factor."""
    def tint(color, keep=0.18):
        # Opaque: a translucent fill would show the page through.
        rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{round(255 - (255 - c) * keep):02x}" for c in rgb)

    def node(key, label, color, shape="box"):
        return (f'{key} [label="{label}", shape={shape}, style="rounded,filled", '
                f'fillcolor="{tint(color)}", color="{color}", fontcolor="#333"];')

    def edge(a, b, label="", dashed=False):
        attrs = [f'label="{label}"'] if label else []
        if dashed:
            attrs.append('style=dashed')
        return f'{a} -> {b} [{", ".join(attrs)}];'

    c = v["chain"]
    p = _TK_PACE_COLOR
    pur, ora, grn, blu, red = "#8e44ad", "#d68910", "#16a085", "#2980b9", "#c0392b"
    ln = f"per ×{c['cap_y']:.1f}/yr of\\neffective compute"
    (pre, pre_m, pre_q, pre_e), (post, post_m, post_q, post_e) = c["tv"]
    lines = [
        'digraph { rankdir=LR; bgcolor="transparent"; nodesep=0.12; ranksep=0.35;',
        'node [fontname="sans-serif", fontsize=10, margin="0.10,0.04"];',
        'edge [color="#999", fontcolor="#777", fontname="sans-serif", fontsize=9];',
        'node [shape=plaintext, style="", fontcolor="#999", fontsize=10];',
        'h1 [label="EVIDENCE"]; h2 [label="MEASURED"]; h3 [label="CONVERTED"]; '
        'h4 [label="SETTING"]; h5 [label="PACE FACTOR"]; h6 [label="RESULT"];',
        'h1 -> h2 -> h3 -> h4 -> h5 -> h6 [style=invis];',
        # Today's pace from ECI.
        node("e_ev", "Trained US frontier\\n(ECI, any lab)", p),
        node("e_me", f"+{c['E']:g} ECI a year\\ntoday", p),
        node("e_cv", f"less compute's {c['c_pts']:.1f},\\n÷ 2024–25's {c['a_pts']:.1f}", p),
        node("pt", f"Today's pace\\n{c['pace']:.2f}×", p),
        # The yardstick every elasticity divides by.
        node("y_ev", f"Training compute ×{c['compute']:.2f}\\nover {_rsi_experiment_window()}\\n(Data Centers trend,\\n×{c['compute_y']:.1f}/yr)", blu),
        node("y_sw", f"Algorithms ×{c['software']:.2f}\\nover {_rsi_experiment_window()}\\n(doubling every\\n{c['sw_base_months']:g} ÷ {c['pace']:.2f} = {c['sw_months']:.1f} mo)", blu),
        node("y_me", f"Effective compute\\n×{c['compute']:.2f} × {c['software']:.2f}\\n= ×{c['cap']:.2f} over the window", blu),
        node("y_cv", f"= ×{c['cap_y']:.1f}/yr\\n(×{c['cap']:.2f} over {c['years']:.2f} yr):\\nwhat each reading\\nis measured against", blu),
        # Judgment readings.
        node("n_ev", "Next-step study\\nwin odds vs researcher", pur),
        node("n_me", f"odds ×{c['odds_y']:.2f}\\na year", pur),
        node("n_cv", f"^{c['odds_power']:g} → ×{c['value_y']:.2f}\\n→ reading {c['e_ns']:.2f}", pur),
        node("t_ev", "TasteVal compute\\nmultiplier", pur),
        node("t_me", f"multiplier grows ×{pre_m:.1f}/yr\\n(rate before GPT-5.2) or\\n×{post_m:.0f}/yr (rate since)", pur),
        node("t_cv", f"^{c['tv_power']:g} → ×{pre_q:.1f}, ×{post_q:.1f}\\n→ {pre_e:.2f}, {post_e:.2f}", pur),
        node("pj", f"Judgment from evidence\\n{c['judgment_set']:.2f} = geometric mean\\nof {c['e_ns']:.2f}, {pre_e:.2f}, {post_e:.2f}", pur),
        node("pb", (f"Judgment used {c['judgment_used']:.2f}\\n= {100 - c['cal_weight']:g}% × {c['judgment_set']:.2f}\\n+ {c['cal_weight']:g}% × {c['fitted']:.2f}"
                    if c["fitted"] is not None and c["cal_weight"] > 0
                    else f"Judgment used {c['judgment_used']:.2f}"), pur),
        # Experiment calibration.
        node("x_ev", "OpenAI experiments\\nper researcher", p),
        node("x_me", f"×{c['exp_growth']:.2f}\\n{_rsi_experiment_window()}", p),
        node("x_cv", (f"÷ compute ×{c['compute_part']:.2f}\\n÷ labor → fit {c['fitted']:.2f}"
                      if c["fitted"] is not None else "calibration off"), p),
        # Coding labor.
        node("s_ev", "Staff speedup\\nsurvey", ora),
        node("s_me", f"speedup ~{c['survey_now']:.0f}× today,\\nits gain over no AI\\ngrowing ×{c['survey_y']:.2f} a year", ora),
        node("s_cv", f"less what more and\\nfaster AI adds (+{100 * (c['copies_y'] - 1):.1f}%/yr)\\n→ ×{c['survey_y'] / c['copies_y']:.2f}", ora),
        node("pc", f"Coding labor {c['coding']:.2f}\\nat uplift {c['uplift']:g}", ora),
        # Other inputs.
        node("ix", "R&D automation index\\n(AL4 / AL5)", grn),
        node("ph", "People's share\\nof the work", grn),
        node("pk", f"Compute ×{v['compute_growth']:.1f}\\nin year one", blu),
        node("pn", f"Staff +{v['hiring']:g}%/yr", grn),
        node("pr", f"Returns to research\\nr = {v['returns']:g}", red),
        node("fj", "Research judgment", pur, "ellipse"),
        node("fa", "AI capabilities", ora, "ellipse"),
        node("fh", "Human researchers", grn, "ellipse"),
        node("fk", "Compute", blu, "ellipse"),
        node("fd", "Harder ideas (÷)", red, "ellipse"),
        node("net", f"Net research pace\\n{c['pace']:.2f}× today ×\\nthe five factors", p,
             "doubleoctagon"),
        '{rank=same; h1; e_ev; y_ev; y_sw; n_ev; t_ev; x_ev; s_ev; ix;}',
        '{rank=same; h2; e_me; y_me; n_me; t_me; x_me; s_me;}',
        '{rank=same; h3; e_cv; y_cv; n_cv; t_cv; x_cv; s_cv;}',
        '{rank=same; h4; pt; pj; pc; ph; pk; pn; pr;}',
        '{rank=same; h5; pb; fj; fa; fh; fk; fd;}',
        '{rank=same; h6; net;}',
        edge("e_ev", "e_me"), edge("e_me", "e_cv"), edge("e_cv", "pt"),
        edge("y_ev", "y_me", "×"), edge("y_sw", "y_me", "×"), edge("y_me", "y_cv"),
        edge("pt", "y_sw", "today's pace\\nsets it", dashed=True),
        edge("n_ev", "n_me"), edge("n_me", "n_cv"), edge("n_cv", "pj"),
        edge("t_ev", "t_me", f"at {c['E']:g} ECI/yr"), edge("t_me", "t_cv"), edge("t_cv", "pj"),
        edge("x_ev", "x_me"), edge("x_me", "x_cv"),
        edge("s_ev", "s_me"), edge("s_me", "s_cv"), edge("s_cv", "pc", ln),
        edge("y_cv", "n_cv", ln, dashed=True), edge("y_cv", "t_cv", ln, dashed=True),
        edge("ix", "ph"), edge("pj", "pb"), edge("pb", "fj"), edge("pc", "fa"),
        edge("ph", "fa", "Amdahl"),
        edge("ph", "fh"), edge("pk", "fk"), edge("pn", "fh"),
        edge("pr", "fd", f"difficulty = {_TK_R_REF_PARALLEL:g} / r"),
        edge("fj", "net", "×"), edge("fa", "net", "×"), edge("fh", "net", "×"),
        edge("fk", "net", "×"), edge("fd", "net", "÷"),
        edge("pt", "net", "starting level"),
    ]
    if c["fitted"] is not None and c["cal_weight"] > 0:
        lines.append(edge("x_cv", "pb", f"{c['cal_weight']:g}% weight", dashed=True))
    return "\n".join(lines + ["}"])


def _tk_density(samples, edges):
    """Share of all draws per year of x in each bin of `edges`, lightly
    smoothed; draws outside the edges (never arriving included) count in the
    denominator, so the curve's area is the share arriving inside."""
    counts = np.histogram(samples[np.isfinite(samples)], edges)[0]
    # Zero-padded "valid" keeps len(counts) even under three bins, where "same"
    # would return the kernel's length.
    counts = np.convolve(np.pad(counts, 1), [0.25, 0.5, 0.25], mode="valid")
    return counts / len(samples) / np.diff(edges)


def _tk_eci_scale(params, hist=None, lead_years=0.0, ppy=None):
    """(US-best frontier rows, today's ECI, its fitted points a year, today's
    modeled capability growth): ECI = now + ppy / base_rate * capability.

    `now` is the best *trained* model: the latest release plus `lead_years`
    (the US trained-to-release lag) of the climb. `ppy`, when given, is that
    climb (today's rate, `tk_eci_today`); else the US frontier's 2024-25
    average (`_TK_PACE_BASE`), the pace baseline."""
    frontier = _eci_pace_frontier("US best")
    if ppy is None:
        # The 2024-25 average: the baseline every pace on the tab is a multiple of.
        base = [m for m in frontier if _TK_PACE_BASE[0] <= m['date'] < _TK_PACE_BASE[1]]
        days = np.array([(m['date'] - base[0]['date']).days for m in base], dtype=float)
        ppy = fit_line(days, np.array([m['eci_score'] for m in base]))[1] * 365.25
    base_rate = (np.log(2) * 12 / params["software_months"]
                 + (hist if hist is not None else np.log(params["compute_growth"])))
    return frontier, frontier[-1]['eci_score'] + ppy * lead_years, ppy, base_rate


def _tk_eci_rates(params, hist=None, ppy=None):
    """How the ECI reading credits each part of a model: {'compute', 'software'}
    (ECI points per unit log training compute, per unit log algorithmic
    efficiency), plus the algorithm rate's cross-checks. Compute earns the
    Compute/capabilities tab's frontier-grade exchange rate (margin 3, then
    5, then the pooled fit: the fallback its innovation bands use);
    algorithms earn the rest of the climb (`ppy`, else the ECI frontier's
    fitted line), so today's modeled growth reproduces it. `algo_ppy` is that
    rest in points a year, beside the tab's own fixed-compute fits
    (`fg_b_time`, `pooled_b_time`)."""
    _, _, ppy, base_rate = _tk_eci_scale(params, hist, ppy=ppy)
    compute_rate = hist if hist is not None else np.log(params["compute_growth"])
    software_rate = np.log(2) * 12 / params["software_months"]
    rows = load_eci_compute(mtime=_eci_mtime())
    full = load_eci_frontier(mtime=_eci_mtime(), full_window=True)
    pooled = _cc_decomp(rows)
    fg3 = _cc_frontier_grade_algo(rows, full, margin=3.0)
    fg = fg3 or _cc_frontier_grade_algo(rows, full)
    fit = fg or pooled
    fit_margin = (3.0 if fg3 else 5.0) if fg else None
    per_compute = fit['a_partial'] / np.log(10) if fit and fit['a_partial'] > 0 else None
    algo_ppy = ppy - per_compute * compute_rate if per_compute is not None else None
    if algo_ppy is None or algo_ppy <= 0:
        # No usable fit: credit both parts alike, which still fits the climb.
        per_compute, algo_ppy = ppy / base_rate, ppy * software_rate / base_rate
        fit = fit_margin = None
    return {"compute": per_compute, "software": algo_ppy / software_rate,
            "algo_ppy": algo_ppy, "ppy": ppy, "fit_n": fit['n'] if fit else None,
            "fit_margin": fit_margin, "fg_b_time": fg['b_time'] if fg else None,
            "pooled_b_time": pooled['b_time'] if pooled else None}


# The 2024-25 window `_tk_frozen_then` reads the trained frontier's pace over.
_TK_FROZEN_THEN = (datetime(2024, 7, 1), datetime(2025, 1, 1), datetime(2025, 7, 1))


def _tk_frozen_then(eci_today, hist):
    """What 2024-25's inputs sustain, in software terms, for `frozen_from_history`:
    {'share': the software part of the trained US frontier's pace in Jan 2025 over
    today's (`eci_today` less compute's points at `hist`), 'accel': that pace's log
    growth a year, Jul 2024 to Jul 2025, scaled from ECI to software terms}, plus
    the readings behind them. None if compute alone exceeds either pace."""
    d, v = _metr_pace_series()
    s = [x[0] for x in _metr_local_slope(d, v, list(_TK_FROZEN_THEN))]
    c = _tk_eci_rates(takeoff.DEFAULTS, hist)["compute"] * hist
    then, now = s[1] - c, float(eci_today) - c
    if then <= 0 or now <= 0 or s[0] <= 0 or s[2] <= 0:
        return None
    span = (_TK_FROZEN_THEN[2] - _TK_FROZEN_THEN[0]).days / 365.25
    accel_eci = float(np.log(s[2] / s[0]) / span)
    return {"share": then / now, "accel": accel_eci * s[1] / then, "accel_eci": accel_eci,
            "pace_then": s[1], "compute_ppy": c}


def _tk_pace_base_parts():
    """The 1x research pace's ECI climb at the historical compute growth:
    {'ppy' (the US frontier's 2024-25 fit, points a year), 'compute' (the
    points compute adds), 'algo' (the rest)}, as `_tk_eci_today_pace` divides."""
    r = _tk_eci_rates(takeoff.DEFAULTS, _tk_hist_compute_rate())
    return {"ppy": r["ppy"], "compute": r["ppy"] - r["algo_ppy"], "algo": r["algo_ppy"]}


def _tk_eci_today_pace(params, hist, eci_today):
    """Today's software pace over the fitted ECI line's: today's algorithmic
    points a year (`eci_today` less compute's share) over the fit's. Software
    sped up by it, at the fit's ECI per unit of efficiency, makes today's
    modeled ECI growth `eci_today` (`TestTakeoffEciToday`); None if compute
    alone already exceeds `eci_today`."""
    r = _tk_eci_rates(params, hist)
    compute_rate = hist if hist is not None else np.log(params["compute_growth"])
    algo_today = eci_today - r["compute"] * compute_rate
    return algo_today / r["algo_ppy"] if algo_today > 0 else None


def _tk_evidence_settings(eci_today, software_months=None, uplift=None):
    """The evidence-read settings at `eci_today` ECI points a year and a
    baseline software doubling of `software_months`: the window's compute and
    capability growth, and the judgment and coding elasticities read against
    them, coding's at human uplift `uplift`. Both set the yardstick, so
    changing either re-reads the evidence."""
    months = software_months or takeoff.DEFAULTS["software_months"]
    ex = load_rsi_experiments()
    tr = _TK_DEFAULTS["tk_transfer"] / 100
    comp, cap = _tk_evidence_window_growth(ex, eci_today, months)
    up = _TK_DEFAULTS["tk_human_uplift"] if uplift is None else uplift
    return {"tk_cal_compute": comp, "tk_cal_capability": cap,
            "tk_taste_slope": _tk_taste_default(datasets.rsi_dir_frontier_all(), ex, cap, tr, eci_today),
            "tk_coding_slope": _tk_coding_fit(float(up), cap, comp, float(months))}


def _tk_reread_evidence():
    """A new ECI growth or baseline software doubling re-reads the evidence
    against the yardstick they set."""
    ss = st.session_state.get
    st.session_state.update(_tk_evidence_settings(
        float(ss("tk_eci_today", _TK_ECI_TODAY)),
        float(ss("tk_software_months", _TK_DEFAULTS["tk_software_months"])),
        float(ss("tk_human_uplift", _TK_DEFAULTS["tk_human_uplift"]))))


# Evidence-calibrated defaults: read at today's pace, so after the ECI and
# pace machinery they need is defined.
_TK_DEFAULTS.update(_tk_evidence_settings(_TK_ECI_TODAY))


def _tk_eci_floor(now, ppy, years, pace_median, lag_years, compute_pts, holds=None):
    """Today's trend continued, sped up as research speeds up: ECI grows at
    `compute_pts` plus the rest of `ppy` times the median research pace
    relative to today's, read `lag_years` earlier (a new model's training and
    validation). The same for every scenario. `holds` = (research pause,
    compute freeze), each (start, end or None) in years or None: inside one,
    read the same `lag_years` late, that share of the trend is zero, since a
    paused run has no trend to continue
    (`test_the_eci_floor_stops_for_a_pause`)."""
    research, freeze = holds or (None, None)

    def held(span):
        if span is None:
            return np.zeros(np.size(years), dtype=bool)
        at = years - lag_years
        return (at >= span[0] - 1e-9) & (at < (np.inf if span[1] is None else span[1]) - 1e-9)

    base_compute = compute_pts
    compute_pts = np.where(held(freeze), 0.0, compute_pts)
    med = np.asarray(pace_median, dtype=float)
    if med.size != np.size(years) or not np.isfinite(med[0]) or med[0] <= 0:
        rel = np.ones(np.size(years))    # no pace to read: today's, still held
    else:
        rel = np.clip(np.interp(years - lag_years, years, med / med[0], left=1.0), 0.0, 1e3)
    rate = compute_pts + (ppy - base_compute) * np.where(held(research), 0.0, rel)
    return now + np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(years))])


def _tk_eci(result, params, ultra=_TK_ULTRA_ECI):
    """Each scenario's capability path read as ECI, anchored on the US frontier
    as trained (`result['eci_lead']` years of climb past the latest release).

    Today's modeled capability growth (software doubling plus compute growth)
    is mapped to the ECI tab's own fitted frontier rate, crediting compute and
    algorithms at `result['eci_rates']` (`_tk_eci_rates`), so a scenario growing
    faster than today shows as faster ECI growth, floored at today's trend
    continued for `_TK_ECI_FLOOR_YEARS`. Returns {'now' (trained), 'released'
    (the latest release's score), 'ppy', 'paths' (draws x months), 'at_rsi'
    (per draw, NaN if not reached), 'frontier' (US-best frontier rows),
    'ultra' (per draw, the first year its path reaches ECI `ultra`),
    'ultra_level' (`ultra`)}.
    """
    frontier, now, ppy, base_rate = _tk_eci_scale(params, result.get("hist_compute"),
                                                  result.get("eci_lead", 0.0),
                                                  ppy=result.get("eci_today"))
    wp = result["workflow_progress"]
    years = wp["years"]
    w_compute, w_software = result["eci_rates"]["compute"], result["eci_rates"]["software"]
    software = wp["software_realized_log"]
    # Today's trend is a floor for `_TK_ECI_FLOOR_YEARS`, covering the months before
    # the next model ships. The lift it gives a scenario then fades out over
    # the next `_TK_ECI_FLOOR_FADE_YEARS`, so the scenario returns to its own
    # dynamics (and can fall behind the trend) without a step.
    trend = now + ppy * years
    # The floor follows research pace: ECI grows at compute's share plus
    # algorithms' share times the median scenario's research pace (relative to
    # today's), delayed by a new model's training and validation, so early
    # growth rises with the pace chart instead of holding at today's rate
    # (`test_the_eci_floor_follows_research_pace`).
    pq = wp.get("pace_2025_quantiles")
    if pq is not None:
        hist = result.get("hist_compute")
        trend = _tk_eci_floor(
            now, ppy, years, np.asarray(pq, dtype=float)[:, 1],
            _tk_cycle_years(params),
            w_compute * (hist if hist is not None else np.log(params["compute_growth"])),
            result.get("floor_holds"))
    model = now + w_compute * (wp["capability_log"] - software) + w_software * software
    floored = np.maximum(model, trend[None, :])
    j = min(np.searchsorted(years, _TK_ECI_FLOOR_YEARS), len(years) - 1)
    fade = np.clip(1 - (years - years[j]) / _TK_ECI_FLOOR_FADE_YEARS, 0, 1)
    paths = np.where(years[None, :] <= years[j], floored,
                     model + (floored[:, j] - model[:, j])[:, None] * fade[None, :])
    # Each scenario's own start (`_tk_start_draws`) shifts its whole path.
    dev = result.get("eci_start_dev")
    if dev is not None:
        paths = paths + dev[:, None]
        model = model + dev[:, None]
    paths = np.maximum.accumulate(paths, axis=1)
    rsi = result["events"]["RSI"]
    at_rsi = np.where(np.isfinite(rsi) & (rsi <= years[-1]),
                      _tk_path_at(paths, years, rsi), np.nan)
    return {"now": now, "released": frontier[-1]['eci_score'], "ppy": ppy,
            "now_draws": now + (dev if dev is not None else 0.0),
            "trained": _tk_trained_frontier(),
            "paths": paths, "at_rsi": at_rsi, "model": model, "frontier": frontier,
            "ultra": _tk_first_reach(paths, years, ultra), "ultra_level": ultra}


# Years from today during which projected ECI is floored at today's trend, and
# the years over which that lift then fades out. The floor lasts only until the
# first new model ships: the lift is handed back as it fades, so a longer floor
# shows as a slow following year (`test_the_floor_ends_when_the_first_model_ships`).
_TK_ECI_FLOOR_YEARS = 0.5
_TK_ECI_FLOOR_FADE_YEARS = 1.0

# GPT-4 (Mar 2023) to GPT-6 Astra on Epoch's ECI, the "jump" the explainer counts in.
_TK_ULTRA_JUMP = ("GPT-4", 125.7, "GPT-6 Astra", 168.8)


def _tk_ultra_explainer(level):
    """The *What "ultraintelligence" means* expander's text, at threshold `level`."""
    lo_name, lo, hi_name, hi = _TK_ULTRA_JUMP
    jump = hi - lo
    setting = ("" if level == _TK_ULTRA_ECI else
               f" This view uses ECI {level:g}, about {(level - hi) / jump:.1f} such jumps "
               f"past {hi_name}.")
    return (
        "Ultraintelligence is I. J. Good's 1965 term for \"a machine that can far surpass "
        "all the intellectual activities of any man however clever.\" We use it because "
        "\"superintelligence\" is now used in different ways. Here it means a model whose "
        f"ECI reaches {level:g}.\n\n"
        f"The default, {_TK_ULTRA_ECI:g}, is a judgment call, not something measured. One "
        f"way to read it: {lo_name} scored {lo:.1f} and {hi_name} scores {hi:.1f}, a jump of "
        f"{jump:.0f} points. Two more jumps of that size reach about {hi + 2 * jump:.0f}. "
        "People who think it takes more jumps should set it higher, under *Ultraintelligence "
        f"threshold* in the sidebar.{setting}\n\n"
        "For scale: a straight line through METR's 80%-success time horizon against ECI, "
        "for the 20 models scored on both, puts ECI 250 at tasks that take a person about "
        "1,000 work-years; fitting only the 13 at ECI 140 or above gives about 20. Either "
        "way that is beyond any one person's career, and it extrapolates from horizons now "
        "measured in hours.")


def _tk_path_at(paths, years, t):
    """Each row of `paths` (draws x months on `years`) at its own time `t`,
    linear inside a month, so a level read at an event is reached at the
    event, not at the start of its month; NaN where `t` is not finite."""
    t = np.asarray(t, dtype=float)
    x = np.clip(np.nan_to_num(t, nan=0.0, posinf=0.0), years[0], years[-1])
    i = np.clip(np.searchsorted(years, x, side="right") - 1, 0, len(years) - 2)
    f = (x - years[i]) / (years[i + 1] - years[i])
    rows = np.arange(len(paths))
    v = paths[rows, i] * (1 - f) + paths[rows, i + 1] * f
    return np.where(np.isfinite(t), v, np.nan)


def _tk_first_reach(paths, years, level):
    """Per draw, when its path first reaches `level` (one for all, or one per
    draw), linear inside the month as Pacing's `_pc_cross_years` reads it
    (+inf if never; the grid's start if already there)."""
    level = np.broadcast_to(np.asarray(level, dtype=float), (len(paths),))
    hit = paths >= level[:, None]
    idx = np.argmax(hit, axis=1)
    rows = np.arange(len(paths))
    lo, hi = paths[rows, np.maximum(idx - 1, 0)], paths[rows, idx]
    f = np.clip((level - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
    t = years[np.maximum(idx - 1, 0)] + f * (years[1] - years[0])
    return np.where(hit.any(axis=1), np.where(idx == 0, years[0], t), np.inf)


# Past RSI some scenarios' efficiency compounds without limit, and ECI (linear
# in log effective compute) runs into the thousands; the chart's view stops
# this far past the ultraintelligence threshold so the range around it stays readable.
_TK_ECI_VIEW_PAST_ULTRA = 50

# Single futures on the Projected ECI chart: the RSI-date percentiles they stand
# for, and how many scenarios nearest each in RSI rank one is picked from.
_TK_FUTURE_PCTS = (10, 50, 90)
_TK_FUTURE_NEIGHBORS = 50


def _tk_single_futures(paths, rsi):
    """[(percentile, scenario)]: for each of `_TK_FUTURE_PCTS`, the scenario
    with the middle ECI at the chart's end among the `_TK_FUTURE_NEIGHBORS`
    nearest that percentile in RSI rank (never-reached RSI ranks last)."""
    paths = np.asarray(paths, dtype=float)
    n = len(paths)
    k = min(_TK_FUTURE_NEIGHBORS, n)
    order = np.argsort(np.asarray(rsi, dtype=float), kind="stable")
    out = []
    for pct in _TK_FUTURE_PCTS:
        lo = min(max(int(round(pct / 100 * (n - 1))) - k // 2, 0), n - k)
        near = order[lo:lo + k]
        out.append((pct, int(near[np.argsort(paths[near, -1], kind="stable")[k // 2]])))
    return out


# ECI growth is read over this centred window (years): models ship in steps,
# so a shorter one spikes at each release.
_TK_ECI_RATE_WINDOW = 0.5

# The rate chart's view stops at this many points a year; runaways go higher.
_TK_ECI_RATE_VIEW = 400.0


def _tk_eci_rate_quantiles(eci, years, window=_TK_ECI_RATE_WINDOW):
    """(dates' year offsets, [10, 50, 90] quantiles of ECI points a year): each
    scenario's ECI change over a centred `window`, per year, then quantiles
    across scenarios. Ends half a window in from the simulation's ends."""
    paths = np.asarray(eci["paths"], dtype=float)
    h = window / 2
    mid = years[(years >= years[0] + h) & (years <= years[-1] - h)]
    lo = np.searchsorted(years, mid - h)
    hi = np.minimum(np.searchsorted(years, mid + h), len(years) - 1)
    rate = (paths[:, hi] - paths[:, lo]) / (years[hi] - years[lo])
    return mid, np.quantile(rate, [.1, .5, .9], axis=0).T


# Years of 2025-level progress made in one calendar year: the chart's view
# stops here, since a runaway year's count is unbounded.
_TK_YEARLY_VIEW = 100

# The calendar year whose measured ECI gain is the yearly chart's unit.
_TK_YEARLY_BASE_YEAR = 2025


def _tk_year_gain(frontier, year):
    """ECI points the US-best frontier gained over calendar `year` (its
    running maximum at each Jan 1), or None without a reading at both ends."""
    def at(when):
        scores = [m['eci_score'] for m in frontier if m['date'] <= when]
        return scores[-1] if scores else None
    lo, hi = at(datetime(year, 1, 1)), at(datetime(year + 1, 1, 1))
    return None if lo is None or hi is None else hi - lo


def _tk_first_burst(result, eci, multiples, window=1.0):
    """({multiple: per draw, the year offset where the first `window`-long
    stretch gaining at least `multiple` x the frontier's `_TK_YEARLY_BASE_YEAR`
    ECI gain begins, +inf if none begins on the grid}, the last offset a
    stretch can begin and still end on the grid). A draw that has run away
    gains without bound from its stop on."""
    fr = eci.get("trained") or eci["frontier"]
    unit = _tk_year_gain(fr, _TK_YEARLY_BASE_YEAR) or eci["ppy"]
    years = result["workflow_progress"]["years"]
    stop = np.asarray(result["stopped_at"], dtype=float)
    level = np.where(years[None, :] >= stop[:, None], np.inf,
                     np.asarray(eci["paths"], dtype=float))
    ends = np.searchsorted(years, years + window - 1e-9)
    starts = np.flatnonzero(ends < len(years))
    if not starts.size:
        return {m: np.full(len(level), np.inf) for m in multiples}, -np.inf
    with np.errstate(invalid="ignore"):
        gain = level[:, ends[starts]] - level[:, starts]
    out = {}
    for m in multiples:
        # inf - inf: both ends past the stop, where an earlier stretch already hit.
        hit = (gain >= m * unit) | np.isnan(gain)
        out[m] = np.where(hit.any(axis=1), years[starts][hit.argmax(axis=1)], np.inf)
    return out, float(years[starts[-1]])


def _tk_yearly_progress(result, eci, today, last_year):
    """[(year, per-draw years of 2025-level ECI progress made that year, kind)]
    from the last full measured year to `last_year`; kind is 'measured',
    'partly' (this year: measured to today, projected after) or 'projected'.

    2025-level progress is the ECI points the US frontier gained over
    calendar `_TK_YEARLY_BASE_YEAR` (`_tk_year_gain`; the fitted trend if it
    cannot be read), so that year is 1 by construction and a year adding
    twice those points made two. Measured gains read the frontier's running
    maximum at each Jan 1. A draw that runs away numerically by the end of a
    year made unboundedly many (+inf)."""
    fr = eci.get("trained") or eci["frontier"]
    unit = _tk_year_gain(fr, _TK_YEARLY_BASE_YEAR) or eci["ppy"]
    years = result["workflow_progress"]["years"]
    paths = eci["paths"]
    n = paths.shape[0]

    def measured(when):
        scores = [m['eci_score'] for m in fr if m['date'] <= when]
        return scores[-1] if scores else None

    def at(when):
        t = (when - today).total_seconds() / (365.25 * 86400)
        j = int(np.clip(np.searchsorted(years, t), 1, len(years) - 1))
        w = np.clip((t - years[j - 1]) / (years[j] - years[j - 1]), 0, 1)
        return paths[:, j - 1] * (1 - w) + paths[:, j] * w, t

    out = []
    last_full = today.year - 1
    lo, hi = measured(datetime(last_full, 1, 1)), measured(datetime(today.year, 1, 1))
    if lo is not None and hi is not None:
        out.append((last_full, np.full(n, (hi - lo) / unit), "measured"))
    if hi is not None:
        rest, _ = at(datetime(today.year + 1, 1, 1))
        # The trained frontier's gain to today, then the trained path's gain
        # after it. (Public releases alone would drop the lead the trained
        # frontier holds over them, which no year would then count.)
        so_far = (measured(today) if eci.get("trained")
                  else eci.get("released", eci["now"]))
        out.append((today.year, (so_far - hi + rest - paths[:, 0]) / unit,
                    "partly"))
    for year in range(today.year + 1, last_year + 1):
        start, _ = at(datetime(year, 1, 1))
        end, t_end = at(datetime(year + 1, 1, 1))
        # A grid clipped at Dec 31 can end a day short of Jan 1; `at` holds
        # the last point for that day rather than dropping the year.
        if t_end > years[-1] + 1.5 / 365.25:
            break
        made = (end - start) / unit
        out.append((year, np.where(result["stopped_at"] <= t_end, np.inf, made), "projected"))
    return out


# Bar colour per kind of year on the yearly-progress chart.
# The US and China, as on Pacing (`_DC_CTY_COLORS`): blue and red, a darker
# shade for the trained frontier, a lighter one for releases.
_TK_US = {"line": "#1F77B4", "dark": "#1450A3", "light": "#9DC3E6",
          "band": "rgba(31,119,180,0.15)"}
_TK_CN = {"line": "#D62728", "light": "#F1A3A3", "band": "rgba(214,39,40,0.15)"}
_TK_ULTRA_COLOR = "#555555"

_TK_YEARLY_COLORS = {"measured": "#7f8c8d", "partly": _TK_US["light"], "projected": _TK_US["line"]}


def _tk_yrs(v):
    """Years of progress for a label: 'runaway' when unbounded."""
    return "runaway" if not np.isfinite(v) else f"{v:.1f} yr"


# Anthropic's research staff today: the S-1/A puts ~5,300 employees at Sep 30,
# 2026, "a majority" in research, engineering and product, so ~3,000. Their
# yearly growth while hiring (until RSI) and after it, as autopilot makes them
# unneeded. For the workforce chart only; the model tracks shares of hours.
_TK_HUMAN_RESEARCHERS = 3_000
_TK_HIRING_GROWTH = 2.0
_TK_POST_RSI_DECLINE = 0.7

# AI research-agent copies running today (an estimate).
_TK_AI_COPIES_TODAY = 45_000   # a reported figure for Anthropic, unconfirmed


def _tk_workforce_settings():
    """The workforce chart's assumptions from the sidebar (*Advanced*):
    (humans today, yearly growth to RSI, yearly change after, AI copies
    today)."""
    g = st.session_state.get
    return (float(g("tk_wf_humans", _TK_HUMAN_RESEARCHERS)),
            1 + float(g("tk_hiring_growth", takeoff.DEFAULTS["hiring_growth"])) / 100,
            1 + float(g("tk_staff_after_rsi", takeoff.DEFAULTS["staff_after_rsi"])) / 100,
            float(g("tk_wf_copies", _TK_AI_COPIES_TODAY)))


def _tk_workforce(result, humans=_TK_HUMAN_RESEARCHERS, copies0=_TK_AI_COPIES_TODAY,
                  hiring=_TK_HIRING_GROWTH, decline=_TK_POST_RSI_DECLINE):
    """(humans, AIs, FTE) per draw and month. Humans start at `humans`, grow
    `_TK_HIRING_GROWTH` a year until the draw's RSI and shrink by
    `_TK_POST_RSI_DECLINE` a year after it. AI copies start at `copies0` and
    grow with agent compute and with algorithms to the power `ai_copies`. Each
    copy is worth, today, the automation index's share of today's research
    work spread over those copies, and more as effective training compute rises,
    to the draw's own `speed_slope`, as in the research equations. FTE = humans + copies x worth."""
    wp = result["workflow_progress"]
    years = wp["years"][None, :]
    rsi = np.minimum(result["events"]["RSI"], 1e3)[:, None]
    people = humans * np.exp(np.log(hiring) * np.minimum(years, rsi)
                             + np.log(decline) * np.maximum(years - rsi, 0))
    h0 = np.clip(result["outcomes"]["Today"]["human_mean"], 1e-3, 1 - 1e-3)
    worth0 = humans * (1 - h0) / h0 / copies0
    copies = result["params"]["ai_copies"] * np.maximum(wp["software_realized_log"], 0)
    # Copies run on the agents' share of compute, which labs re-split away
    # from as AI labor gets abundant (today's share is 1).
    split = (wp["agent_share"] / wp["agent_share"][:, :1]) if "agent_share" in wp else 1.0
    ais = copies0 * np.exp(wp["compute_log"] + copies) * split
    slope = np.asarray(result["draws"]["speed_slope"])[:, None]
    worth = worth0[:, None] * np.exp(slope * np.maximum(wp["capability_log"], 0))
    return people, ais, people + ais * worth


def _tk_copy_worth_today(result, humans=_TK_HUMAN_RESEARCHERS, copies0=_TK_AI_COPIES_TODAY):
    """Median human FTEs one AI copy is worth today, from the automation
    index's share of today's work spread over `copies0` copies."""
    h0 = np.clip(result["outcomes"]["Today"]["human_mean"], 1e-3, 1 - 1e-3)
    return float(np.median(humans * (1 - h0) / h0 / copies0))


def _tk_count(v):
    """A head or FTE count with k, M, B or T."""
    for div, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= div:
            return f"{v / div:.3g}{unit}"
    return f"{v:.3g}"


_TK_DC_AVG_YEARS = 5


@st.cache_data(show_spinner=False, max_entries=8)
def _tk_dc_compute(today, n):
    """Compute growth from the Data Centers tab's US projection.

    Returns (per-draw log growth a year, the historical log growth a year).
    Each draw is one sampled US largest-training-run trajectory, projected
    exactly as the Pacing tab does it (recorded steps, plans under slip, then
    the fitted trend), averaged over `_TK_DC_AVG_YEARS` from today. The historical rate
    is that series' own fit: the compute growth today's ECI trend reflects.
    """
    series = _dc_series_for_metric(datasets.dc_all(), 'train_flop')
    country_of = {dc['name']: _dc_site_country(dc) for dc in datasets.dc_all()}
    names = _dc_country_groups(series, country_of, 'abroad').get(_DC_CTY_US, [])
    steps = _dc_country_steps(series, names, 'site', {})
    if not steps:
        return None
    end = today + timedelta(days=round(_TK_DC_AVG_YEARS * 365.25))
    grid, paths = _pc_projection([(_DC_CTY_US, 'country', steps, names)], datasets.dc_all(), today,
                                 since=_DC_DEFAULTS["dc_cty_since"], horizon=end)
    sampled = np.asarray(paths[_DC_CTY_US], dtype=float)
    years = (grid[-1] - grid[0]).days / 365.25
    rates = np.log(sampled[:, -1] / sampled[:, 0]) / years
    fit = _dc_cty_fit(steps, since=_DC_DEFAULTS["dc_cty_since"],
                      t_end=today + timedelta(days=_DC_CTY_PLAN_HORIZON_DAYS))
    hist = fit['g'] * np.log(10) if fit else float(np.median(rates))
    rng = np.random.default_rng(20261012)
    return np.maximum(rng.choice(rates, n), 0.0), float(hist)


def _tk_rsi_activity(rows, today, n):
    draws = _rsi_experiment_draws(rows, n=n)
    if draws is None:
        return None
    starts, daily_slopes = draws
    elapsed_days = (today - rows[-1]["date"]).total_seconds() / 86400
    return starts + daily_slopes * elapsed_days, daily_slopes * 365.25


# Years an R&D compute cut takes to phase in, and to phase out at its end.
_TK_CUT_RAMP_YEARS = 1 / 12


def _tk_cut_path(cut, horizon):
    """`takeoff.simulate`'s `compute_cut` for `cut` = (factor, start, end or
    None, in years from today): log(factor) phased in over
    `_TK_CUT_RAMP_YEARS` from `start` and out again from `end`. None for no
    cut.

    A schedule, ((start, end or None, (training, experiments, agents)), ...),
    gives each span the share of its compute each use keeps (0.5 halves it,
    1.5 moves half as much again into it): spans that overlap multiply, and
    the result is one log path per use (`takeoff.COMPUTE_USES`), or a single
    path when every span treats the three alike and only cuts. A span whose
    shares are one of `_PC_MARKERS` is no cut here but `_tk_cut_hold`'s."""
    if cut is None:
        return None
    years = np.linspace(0, horizon, int(round(horizon * 96)) + 1)

    def window(start, end):
        on = np.clip((years - start) / _TK_CUT_RAMP_YEARS, 0, 1)
        off = 0.0 if end is None else np.clip((years - end) / _TK_CUT_RAMP_YEARS, 0, 1)
        return on * (1 - off)
    if not isinstance(cut[0], tuple):
        factor, start, end = cut
        return (years, np.log(factor) * window(start, end)) if factor > 1 else None
    spans = [s for s in cut if s[2] not in _PC_MARKERS and any(k != 1 for k in s[2])]
    if not spans:
        return None
    logs = [sum(-np.log(kept[i]) * window(a, b) for a, b, kept in spans) for i in range(3)]
    if all(len(set(kept)) == 1 and kept[0] <= 1 for _, _, kept in spans):
        return years, logs[0]
    return years, dict(zip(takeoff.COMPUTE_USES, logs))


def _tk_cut_hold(cut, marker=_PC_HOLD):
    """`takeoff.simulate`'s `train_hold` for `cut` (as `_tk_cut_path` takes
    it), or its `compute_freeze` or `research_pause` for that `marker`: one
    rule from the first such span's start to the last one's end (None: for
    good), or None without one."""
    holds = ([s for s in cut if s[2] == marker]
             if cut is not None and isinstance(cut[0], tuple) else [])
    if not holds:
        return None
    return (min(a for a, _, _ in holds),
            None if any(b is None for _, b, _ in holds) else max(b for _, b, _ in holds))


def _tk_cut_start(cut):
    """Years from today to where `cut` (as `_tk_cut_path` takes it) begins."""
    return min(s[0] for s in cut) if isinstance(cut[0], tuple) else cut[1]


def _tk_cut_onset(onset, base, cut_run, start):
    """Coding dates under an R&D compute cut: each draw's inherited date
    (`onset`, years) moved by how much later `cut_run` trains the ECI `base`
    (the same draws, uncut) had trained on that date; never, where the cut run
    does not get there. Dates before the cut's `start` stand."""
    years = base["result"]["workflow_progress"]["years"]
    m0, m1 = (np.maximum.accumulate(np.asarray(r["eci"]["model"], dtype=float), axis=1)
              for r in (base, cut_run))
    moved = np.isfinite(onset) & (onset > start) & (onset <= years[-1])
    level = _tk_path_at(m0, years, np.where(moved, onset, 0.0))

    def reach(m):
        hit = m >= level[:, None]
        k = np.argmax(hit, axis=1)
        rows = np.arange(len(m))
        lo, hi = m[rows, np.maximum(k - 1, 0)], m[rows, k]
        f = np.clip((level - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
        t = years[np.maximum(k - 1, 0)] + f * (years[1] - years[0])
        return np.where(hit.any(axis=1), np.where(k == 0, years[0], t), np.inf)

    a, b = reach(m0), reach(m1)
    with np.errstate(invalid="ignore"):
        late = np.where(np.isfinite(b), onset + np.maximum(b - a, 0.0), np.inf)
    return np.where(moved, late, onset)


@st.cache_data(show_spinner=False, max_entries=12)
def _tk_simulate(params, onset_years, model_source_digest, experiment_starts, experiment_slopes,
                 baseline_yield=1.0, compute_rates=None, historical_compute_rate=None,
                 coding_capability=None, coding_weights=None, human_curve=None,
                 capability_at=None, cut=None, cut_years=None, review=None, limit=None,
                 inbound=None, lag=None, giveback=None):
    """`takeoff.simulate` plus the tab's quantiles, holding per draw only what
    the tab reads per draw: cached results stay in memory, ~3.4 MB per (draws x
    months) array. With `capability_at` (years), only each draw's capability then
    and the year its research direction is ready (`direction_ready`). `cut` =
    (factor, start, end or None, in years) divides R&D compute by `factor`
    between the two, or a schedule by use (`_tk_cut_path`, laid out to
    `cut_years` when the run itself stops sooner, so a shortened run takes
    the full run's values); `review` = (start, months) bans runaway RSI from
    `start` (`takeoff.simulate`'s `review`); `limit` = (start, ECI gain over
    today's model or None, end or None) keeps AI above that level, or all
    AI, out of AI R&D (`takeoff.simulate`'s `ai_limit`); `lag` = (start,
    months, end or None) an internal deployment lag (`deploy_lag`); `giveback`
    = (start, years, stock) the no-policy run's difficulty stock
    (`giveback_ref`)."""
    # The source digest invalidates results when the imported simulator changes.
    result = takeoff.simulate(params, n=len(onset_years), onset_years=onset_years,
                             experiment_slopes=experiment_slopes, compute_rates=compute_rates,
                             historical_compute_rate=historical_compute_rate,
                             coding_capability=coding_capability,
                             coding_weights=coding_weights, human_curve=human_curve,
                             compute_cut=_tk_cut_path(cut, cut_years or params["years"]),
                             review=review, ai_limit=limit, train_hold=_tk_cut_hold(cut),
                             compute_freeze=_tk_cut_hold(cut, _PC_FREEZE),
                             research_pause=_tk_cut_hold(cut, _PC_RESEARCH),
                             inbound=inbound, deploy_lag=lag, giveback_ref=giveback)
    if capability_at is not None:
        wp = result["workflow_progress"]
        k = min(int(np.searchsorted(wp["years"], capability_at)), len(wp["years"]) - 1)
        return wp["capability_log"][:, k].copy(), result["direction_ready"]
    # A trimmed copy: the simulator's own result keeps every array.
    result = dict(result, workflow_progress=dict(result["workflow_progress"]))
    progress = result["workflow_progress"]
    grid = progress["years"]
    paths = np.exp(experiment_starts[:, None] + experiment_slopes[:, None] * grid)
    progress["rsi_activity_quantiles"] = np.quantile(paths, [.1, .5, .9], axis=0).T
    # Rebase each draw before taking quantiles, preserving uncertainty and
    # pairing. This is a reporting anchor, never a second productivity boost.
    baseline = np.exp(experiment_starts)[:, None] * baseline_yield
    for key, values in (("pace_2025_quantiles", progress["pace"]),
                        ("reference_2025_quantiles", progress["reference_pace"]),
                        ("cumulative_2025_quantiles", progress["validated_baseline_months"])):
        progress[key] = np.quantile(values * baseline, [.1, .5, .9], axis=0).T
    # The factor chart draws each factor's median change since today.
    f = progress.pop("pace_factors")
    # Chart 1's capability pace: the pace with headcount, compute and difficulty
    # held at today's, so only AI help and judgment move it. Built from the
    # factors, since difficulty is infinite at a ceiling.
    held = (f["resources"] - f["labor"] + f["labor"][:, :1] - f["compute"]
            + f["compute"][:, :1] + f["judgment"] - f["difficulty"][:, :1])
    progress["capability_2025_quantiles"] = np.quantile(
        np.exp(np.minimum(held, 700)) * baseline, [.1, .5, .9], axis=0).T
    logs = dict(f, difficulty=-f["difficulty"], pace=np.log(progress["pace"]))
    progress["factor_medians"] = {k: np.median(v - v[:, :1], axis=0) for k, v in logs.items()}
    progress["agent_share_quantiles"] = np.quantile(progress["agent_share"], [.1, .5, .9], axis=0).T
    # The workforce chart reads it per draw; single precision halves its memory.
    progress["agent_share"] = progress["agent_share"].astype(np.float32)
    for key in _TK_UNREAD:
        progress.pop(key)
    # Kept only where a policy run will read it (`_tk_giveback`).
    if not takeoff.giveback_active(params):
        progress.pop("difficulty_stock")
    return result


# Per-draw (draws x months) arrays the tab never reads per draw.
_TK_UNREAD = ("pace", "reference_pace", "validated_baseline_months", "validated_log",
              "reference_log", "rate", "matched")

# The simulation, and every date, interval and share the tab quotes, runs to
# the end of this year; the sidebar's *Project through* year only crops charts.
_TK_SIM_END_YEAR = 2040

# The simulator runs every `_TK_DRAW_STRIDE`th of the RSI projection's sorted
# coding dates: half the draws, its run time about halved, and the inherited
# CDF within one full-sample draw of the projection's.
_TK_DRAW_STRIDE = 2


def _tk_clip(result, years):
    """`result` with its monthly series cut to the first `years` from today,
    for charts that show less than the simulation ran."""
    wp = result["workflow_progress"]
    T, n = len(wp["years"]), len(result["onset"])
    # One month past `years`, so a line reaches the axis end instead of
    # stopping at the last whole month before it.
    keep = min(max(int(np.searchsorted(wp["years"], years, side="right")) + 1, 2), T)

    def cut(v):
        if isinstance(v, dict):
            return {k: cut(x) for k, x in v.items()}
        if not isinstance(v, np.ndarray) or v.ndim == 0:
            return v
        if v.ndim == 2 and v.shape == (n, T):
            return v[:, :keep]
        return v[:keep] if v.shape[0] == T else v
    return dict(result, workflow_progress={k: cut(v) for k, v in wp.items()})


# How closely each scenario's inherited coding date tracks its own capability
# growth: the correlation of a Gaussian copula between the two. The RSI projection's
# dates and Takeoff's paths read the same underlying progress, but the RSI
# tab's also carry benchmark-specific noise, so less than 1. A judgment call.
_TK_PAIRING_YEARS = 4.0      # capability is compared this many years out


def _tk_pair_onset(onset, ready, capability, corr, seed=0):
    """`onset` (the RSI projection's coding dates) reassigned across draws so a
    later date goes with a later `ready` (the year research direction could be
    handed over), ties (never ready) broken by slower `capability`, at copula
    correlation `corr`. Only the pairing moves, so the dates' distribution is
    exactly the projection's."""
    n = len(onset)
    order = np.lexsort((-capability, ready))
    slow = takeoff.normal_scores(2 * (np.argsort(order) + 0.5) / n - 1)
    noise = np.random.default_rng(seed).standard_normal(n)
    latent = corr * slow + np.sqrt(max(1 - corr ** 2, 0)) * noise
    paired = np.empty(n)
    paired[np.argsort(latent, kind="stable")] = np.sort(onset)
    return paired


def _tk_to(fig, end):
    """End a Takeoff chart's calendar axis on `end`, the sidebar's year end."""
    rng = fig.layout.xaxis.range
    lo = rng[0] if rng else min(tr.x[0] for tr in fig.data if tr.x is not None and len(tr.x))
    return fig.update_xaxes(range=[lo, end])


def _tk_gap(earlier, later, horizon):
    """(years from `earlier` to `later`, mask of draws whose `earlier` falls by
    `horizon`). A `later` past the horizon is +inf: censored, not dropped."""
    reached = np.isfinite(earlier) & (earlier <= horizon)
    later = np.where(later <= horizon, later, np.inf)
    return np.where(reached, later - np.where(reached, earlier, 0), np.nan), reached


def _tk_span(years, end_date):
    """A duration in the coarsest unit that still reads: days under two weeks,
    weeks under three months, then `_pc_span`'s months and years."""
    if not np.isfinite(years):
        return f"not by {end_date:%Y}"
    days = years * 365.25
    if abs(days) < 14:
        return f"{days:.0f} d"
    if abs(years) < 0.25:
        return f"{days / 7:.0f} wk"
    return _pc_span(12 * years, 0)


def _tk_span_bound(years, end_date):
    """`_tk_span` for an interval bound: under half a day reads "<1 d", not "0 d"."""
    if np.isfinite(years) and abs(years * 365.25) < 0.5:
        return "<1 d"
    return _tk_span(years, end_date)


def _tk_ci(col, level, label):
    """Where a headline card's CI line goes: the 90% one in a keyed container
    the global style block dims, the 80% one straight in the column."""
    if level == 80:
        return col
    return col.container(key="tk_ci90_" + re.sub(r"[^a-z0-9]+", "_", label.lower()))


def _tk_date(value, today):
    """The month nearest the date, so a card matches `_tk_in_time`'s rounded
    months: Jul 29 reads Aug."""
    if not np.isfinite(value):
        return "Beyond horizon"
    d = today + timedelta(days=value * 365.25)
    if 2 * (d.day - 1) >= calendar.monthrange(d.year, d.month)[1]:
        d = d.replace(day=28) + timedelta(days=4)
    return d.strftime("%b %Y")


_TK_NUMBER_WORDS = "zero one two three four five six seven eight nine".split()


def _tk_in_time(years, prep="in"):
    """A time from now in words: 'within a month', 'in nine months',
    'within 15 months', 'in 2.5 years'. Months under two years, then half years."""
    months = round(12 * years)
    if months < 1:
        return "within a month"
    if months < 24:
        n = _TK_NUMBER_WORDS[months] if months < 10 else str(months)
        return f"{prep} {n} month{'s' if months > 1 else ''}"
    return f"{prep} {round(2 * years) / 2:g} years"


def _tk_rsi_odds_text(rsi, horizon, today, end_date):
    """The line under the RSI definition: the RSI card's 10th and 50th
    percentiles as times from now, so it moves with the card."""
    def chance(q, what):
        value = takeoff.quantile(rsi, q, horizon)
        if np.isfinite(value):
            return f"a {q:.0%} chance{what} {_tk_in_time(value, 'within')}"
        return f"less than a {q:.0%} chance{what} by {end_date:%b %Y}"
    return (f"The model below gives {chance(0.1, ' that RSI is technically possible')} "
            f"and {chance(0.5, '')}.")


_TK_ODDS_CAVEAT = ("Dates are shares of simulated scenarios under the assumptions in the "
                   "sidebar, not calibrated forecasts. ECI is Epoch's Capabilities Index.")

# Steps the takeoff tab's loading bar walks through, each (share done, text).
_TK_LOADING_STEPS = (
    (0.05, "Loading the evidence: CoBench, the automation index, surveys and the "
           "automated coder projection"),
    (0.45, "Simulating {n:,} takeoff scenarios from today to {end}"),
    (0.70, "Re-running the scenarios with each coding date matched to its capability"),
    (0.90, "Drawing the cards and charts"),
)

# Drawn in the loading bar's slot, so it lives exactly as long as the bar:
# the page and sidebar take no clicks and dim, while the main column still
# scrolls (its scroll box, `stMain`, keeps pointer events).
_TK_FREEZE_CSS = """<style>
    [data-testid="stMainBlockContainer"], [data-testid="stSidebar"] {
        pointer-events: none !important; user-select: none; }
    [data-testid="stSidebarContent"] { opacity: 0.4; }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]
        > :not(:has([data-testid="stProgress"])) { opacity: 0.35; }
</style>"""


def _tk_loading(slot, step):
    """Show loading step `step` (0-based) of `_TK_LOADING_STEPS` in `slot`,
    with `_TK_FREEZE_CSS` freezing the rest of the page until it is cleared."""
    share, text = _TK_LOADING_STEPS[step]
    with slot.container():
        st.markdown(_TK_FREEZE_CSS, unsafe_allow_html=True)
        st.progress(share, text=f"**Takeoff model loading, step {step + 1} of "
                                f"{len(_TK_LOADING_STEPS)}:** "
                    + text.format(n=N_SAMPLES // _TK_DRAW_STRIDE, end=_TK_SIM_END_YEAR)
                    + "\u2026")


def _tk_inbound(cn, n, params, share, lag=0.5, pause=None):
    """China's breakthroughs as `takeoff.simulate`'s `inbound` for an `n`-draw
    US run: each US scenario takes its China twin's (an unpaired one its
    neighbour's below), `lag` years later, at `share` of the part
    that is not the same idea as the US's own (1 - `jump_corr`). Replicating
    one is research, so under a US research `pause` (start, end or None) the
    ones found before the end and due after the start land over the `lag`
    after the end, in the order found: one found at the start lands at the
    end, one at the end `lag` after it
    (`test_a_research_pause_holds_china_breakthroughs_until_it_ends`)."""
    times, sizes = cn["jumps"]
    rows = np.asarray(cn["rows"])
    twin = np.clip(np.searchsorted(rows, np.arange(n), side="right") - 1, 0, len(rows) - 1)
    novel = share * (1 - float(params["jump_corr"]))
    found = times[twin]
    due = found + lag
    if pause is not None:
        end = np.inf if pause[1] is None else float(pause[1])
        held = (due > pause[0]) & (found < end)
        with np.errstate(invalid="ignore"):
            frac = np.clip((found - pause[0]) / (end - pause[0]), 0.0, 1.0)
        due = np.where(held, end + lag * frac, due)
    return due, np.where(np.isfinite(found), sizes[twin] * novel, 0.0)


def _tk_merge_limits(a, b):
    """Two `ai_limit` rules, (start, ECI gain or None for no AI, end or None),
    as the one `takeoff.simulate` takes: from the first start to the last
    end at the stricter level, as Pacing merges its AI bans."""
    if a is None or b is None:
        return a if b is None else b
    return (min(a[0], b[0]), None if a[1] is None or b[1] is None else min(a[1], b[1]),
            None if a[2] is None or b[2] is None else max(a[2], b[2]))


def _tk_cycle_years(params):
    """A run's training plus the share of validation that holds it from
    internal use (`internal_validation`), in years: one model cycle."""
    return (params["training_months"]
            + params["validation_months"] * params.get("internal_validation", 1.0)) / 12


def _tk_cap_lift(cap, params):
    """When a capability cap, (start, gain, end or None), stops holding US
    models back: a training run and validation after it ends, since a model
    past it cannot start training before then (inf: for good)."""
    return (np.inf if cap[2] is None
            else cap[2] + _tk_cycle_years(params))


def _tk_cap(result, eci, start, gain, lift, rate=None):
    """A run under a capability cap from `start` to `lift` (years): each
    draw's ECI path and model held at its start plus `gain` (or where it
    stood at `start`, if higher), and its automated-coding, RSI and
    ultraintelligence dates no earlier than the held path reaches the ECI
    the run had at each. The run itself had AI in research limited to that
    level over the same span (`_tk_finish`), which binds only once a model
    passes it, so research went on as it would under the cap and the path
    jumps to it at `lift`; with `rate` (ECI points a year) the cap instead
    rises from `lift` at that rate, a lower bound on the delay, since the
    run's research is not held to it. The uncapped model stays as
    'model_uncapped' for China's hours-by-ECI table, which reads the
    capability each ECI carries."""
    years = result["workflow_progress"]["years"]
    paths, model = eci["paths"], eci["model"]
    n = len(paths)
    level = np.maximum(paths[:, 0] + gain, _tk_path_at(paths, years, np.full(n, start)))
    after = years >= lift - 1e-9
    grow = (np.where(after, np.maximum(years - lift, 0.0) * rate, 0.0) if rate
            else np.where(after, np.inf, 0.0))
    ceiling = np.where((years >= start - 1e-9)[None, :], level[:, None] + grow[None, :], np.inf)
    held, held_model = np.minimum(paths, ceiling), np.minimum(model, ceiling)

    def later(t):
        t = np.asarray(t, dtype=float)
        ok = np.isfinite(t) & (t > start) & (t <= years[-1])
        reach = _tk_first_reach(held, years, np.where(ok, _tk_path_at(paths, years, t), -np.inf))
        return np.where(ok, np.maximum(t, reach), t)
    result = dict(result, coding_at=later(result["coding_at"]),
                  events=dict(result["events"], RSI=later(result["events"]["RSI"])))
    rsi = result["events"]["RSI"]
    eci = dict(eci, paths=held, model=held_model, model_uncapped=model,
               ultra=_tk_first_reach(held, years, eci["ultra_level"]),
               at_rsi=np.where(np.isfinite(rsi) & (rsi <= years[-1]),
                               _tk_path_at(held, years, rsi), np.nan))
    return result, eci
