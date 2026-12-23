"""Takeoff's seeded runs, once per rerun and settings, for every tab that reads them."""

from datetime import datetime

import numpy as np
import streamlit as st

import takeoff_model as takeoff

from tracker import run_state
from tracker.stats import _seeded_rng
from tracker.data.eci import _eci_mtime
from tracker.data.rsi import load_rsi_automation, load_rsi_experiments
from tracker.export_law import _export_law_on
from tracker.ship_lag import _ship_lag, _SHIP_LAG_DEFAULTS
from tracker.models.eci import _eci_pace_frontier
from tracker.models.china_sources import _cn_law_ratio, _cn_src_mtime
from tracker.models.china import _CC_CN_HIST_COMPUTE, _CC_DIFF_ABSORB_YRS
from tracker.models.takeoff import (
    _PC_FREEZE, _PC_RESEARCH,
    _TK_AL_HUMAN_HOURS, _tk_blend_in_time, _tk_cap, _tk_cap_lift, _tk_coding_fit_now,
    _TK_COMPUTE_SLOW_YEAR, _tk_cut_hold, _tk_cut_onset, _tk_cut_start, _tk_cycle_years, _tk_dc_compute,
    _TK_DEFAULTS, _TK_DRAW_STRIDE, _tk_eci, _TK_ECI_FLOOR_FADE_YEARS, _TK_ECI_FLOOR_YEARS,
    _tk_eci_rates, _tk_eci_scale, _tk_eci_today_pace, _tk_frozen_then, _tk_first_reach, _tk_hist_compute_rate,
    _tk_inbound, _tk_ladder_curves, _tk_merge_limits, _tk_nextstep_curves, _TK_NEXTSTEP_WEIGHT,
    _TK_NOT_WIDGETS, _tk_pair_onset, _TK_PAIRING_YEARS, _tk_path_at, _TK_R_REF_PARALLEL,
    _tk_rsi_activity, _tk_seed, _TK_SIM_END_YEAR, _tk_simulate, _TK_SOURCE_DIGEST, _tk_stage_starts,
    _tk_al5_years,
    _TK_STAGE_TRENDS,
    _tk_start_draws, _tk_trained_now, _tk_ultra_eci, _tk_uplift_draws, _TK_VIEW_KEYS,
    _tk_window_amdahl, _tk_window_speedup,
)
from tracker.models.pacing import _pc_rsi_onset
from tracker.models.takeoff_china import (
    _cn_tk_automated_scale, _cn_tk_calibration, _CN_TK_COMPUTE_OPTIONS, _CN_TK_EXP_SPREAD,
    _CN_TK_INNOVATION_FLOOR, _cn_tk_leak, _cn_tk_levels, _cn_tk_lift, _cn_tk_rows,
    _cn_tk_settings, _cn_tk_simulate,
)


def _tk_run_seeded(day):
    """`_tk_run(day)` under Takeoff's seed, computed once per rerun for the
    tabs and sections that read it (Pacing's US, China's takeoff)."""
    key = (day, tuple(sorted((k, repr(v)) for k, v in st.session_state.items()
                             if (k.startswith(("tk_", "rsi_", "pc_rsiw"))
                                 and k not in _TK_VIEW_KEYS)
                             or k in _SHIP_LAG_DEFAULTS)))
    memo = run_state.memo("tk_run")     # keyed on every setting the run reads
    if key not in memo:
        memo.clear()
        with _seeded_rng(_tk_seed()):
            memo[key] = _tk_run(day)
    return memo[key]


def _tk_run_cut_seeded(day, cut, years=None, review=None, limit=None, cap=None, lag=None):
    """`_tk_run_seeded(day)` under an R&D compute cut, a ban on runaway RSI,
    a limit on AI in AI R&D and/or a capability cap (`_tk_run_cut`, stopped
    `years` out), once per rerun, settings and rule."""
    run = _tk_run_seeded(day)
    if not isinstance(run, dict) or "error" in run:
        return run
    key = (id(run), cut, years, review, limit, cap, lag)
    memo = run_state.memo("tk_run_cut")
    if key not in memo:
        memo.clear()
        with _seeded_rng(_tk_seed()):
            memo[key] = (run, _tk_run_cut(run, cut, years, review, limit, cap, lag))   # holds `run`: its id stays its own
    return memo[key][1]


def _tk_stage_trend():
    """The session's `tk_stage_trend`, the default for anything unknown."""
    default = _TK_DEFAULTS["tk_stage_trend"]
    trend = st.session_state.get("tk_stage_trend", default)
    return trend if trend in _TK_STAGE_TRENDS else default


def _tk_speed_prior():
    """The session's prior (0-1) that task types move at the index's speed."""
    try:
        prior = float(st.session_state.get("tk_index_speed_prior",
                                           _TK_DEFAULTS["tk_index_speed_prior"]))
    except (TypeError, ValueError):
        prior = _TK_DEFAULTS["tk_index_speed_prior"]
    return min(max(prior, 0.0), 100.0) / 100


def _tk_al5_at(run):
    """Years from today until AL5 covers `_RSI_AL5_TARGET`% of R&D, per scenario of
    `run`: its own gap, moved along at its own pace of progress, and no later
    than RSI when RSI ends human research (*Autopilot from RSI*). None if the
    ladder will not fit (`TestAl5FollowsTheRun`)."""
    result, params = run["result"], run["params"]
    wp, rsi = result["workflow_progress"], result["events"]["RSI"]
    need = _tk_al5_years(len(rsi), params["seed"], _tk_stage_trend(), _tk_speed_prior())
    if need is None:
        return None
    done = np.maximum.accumulate(
        np.asarray(wp["capability_log"]) / result["capability_rate"][:, None], axis=1)
    when = np.array([np.interp(x, d, wp["years"], right=np.inf) for x, d in zip(need, done)])
    return np.minimum(when, rsi) if params["rsi_autopilot"] else when


def _tk_human_curves(n, seed, today):
    """Each stage's human hours for `n` scenarios, (years, ladder, direction,
    experiments, verification), or None: the automation index's own projection,
    each stage at its own hours per level and each scenario with its own AL4->AL5
    gap, research direction log-blended with the next-step study's curve."""
    trend = _tk_stage_trend()
    # The US run and China's read the same curves.
    memo, key = run_state.memo("tk_human_curves"), (n, seed, today, trend, _tk_speed_prior())
    if key not in memo:
        memo[key] = _tk_build_human_curves(n, seed, today, trend)
    return memo[key]


def _tk_build_human_curves(n, seed, today, trend):
    """`_tk_human_curves`, computed."""
    human_curve = _tk_ladder_curves(_TK_AL_HUMAN_HOURS, n, seed, trend, _tk_speed_prior())
    nextstep = _tk_nextstep_curves(n, seed, today=today)
    if human_curve is None:
        return None
    years_, ladder, (direction, experiments, verification) = human_curve
    if nextstep is not None:
        direction = _tk_blend_in_time(years_, direction, nextstep[1], _TK_NEXTSTEP_WEIGHT)
    return (years_, ladder, direction, experiments, verification)


def _tk_run(today, progress=None):
    """The Takeoff simulation as the Takeoff tab runs it, from its settings in
    session state (defaults for any not there): {'params', 'result', 'eci',
    'eci_base', 'experiment_starts', 'pace_today', 'pace_yield'}; when it
    cannot run, a message string, or {'error': message} for invalid settings. The Pacing tab reads the same run, so the two
    tabs' US paths agree. `progress(step)` reports the loading bar's steps."""
    progress = progress or (lambda step: None)

    def ss(key):
        return st.session_state.get(key, _TK_DEFAULTS[key])

    end_date = datetime(_TK_SIM_END_YEAR, 12, 31)
    horizon = (end_date - today).total_seconds() / (365.25 * 86400)
    onset_days, rsi_settings = _pc_rsi_onset(today)
    if onset_days is None:
        return ("The automated coder projection has no available draws. Adjust its "
                "weights below.")
    onset_years = onset_days[_TK_DRAW_STRIDE // 2::_TK_DRAW_STRIDE] / 365.25
    # A widget with integer bounds hands back an int where the default is a
    # float; cast, or the first rerun misses `_tk_simulate`'s cache.
    params = {k: float(ss("tk_" + k))
              if isinstance(takeoff.DEFAULTS[k], float) else ss("tk_" + k)
              for k in takeoff.DEFAULTS if k not in _TK_NOT_WIDGETS}
    # Difficulty is set through the returns to research, r = lambda / difficulty,
    # with lambda held at the reference exponent so the parallelization setting
    # moves returns to inputs alone, not how fast ideas get harder.
    params["difficulty"] = _TK_R_REF_PARALLEL / float(ss("tk_returns"))
    # The frozen-AI pace's two ends in either order.
    params["frozen_pace_low"], params["frozen_pace_high"] = sorted(
        (params["frozen_pace_low"], params["frozen_pace_high"]))
    # Unset (Pacing before Takeoff draws), the coding elasticity is the fit at
    # the session's uplift, as `_tk_follow_uplift` would set it.
    if "tk_coding_slope" not in st.session_state:
        params["coding_slope"] = _tk_coding_fit_now()
    # Each stage starts where the chosen trend has it; a share set by hand (off its
    # default) stays (`test_each_trend_starts_the_stages_at_its_own_shares`).
    for key, share in _tk_stage_starts(_tk_stage_trend(), _tk_speed_prior()).items():
        if params[key[3:]] == _TK_DEFAULTS[key]:
            params[key[3:]] = share
    # Every path begins today and ends at the selected calendar horizon.
    # Past coding dates stay intact; we do not invent pre-today research history.
    params["years"] = horizon
    params["compute_slow_years"] = max(
        (datetime(_TK_COMPUTE_SLOW_YEAR, 12, 31) - today).total_seconds() / (365.25 * 86400), 0)
    try:
        takeoff.validate(params)
    except ValueError as exc:
        return {"error": str(exc)}
    evidence = load_rsi_experiments()
    observed_growth = evidence[-1]["mult"] / evidence[0]["mult"]
    calibration = None
    if params["transfer"] > 0:
        calibration = takeoff.calibrate_feedback(
            observed_growth, ss("tk_cal_compute"),
            ss("tk_cal_capability"), ss("tk_cal_yield"),
            ss("tk_cal_validated") or None,
            transfer=params["transfer"] / 100, coding_slope=params["coding_slope"],
            parallel=params["parallelization"], substitution=params["substitution"],
            uplift=_tk_uplift_draws(params["human_uplift"]),
            amdahl=_tk_window_amdahl(
                load_rsi_automation(), evidence, params["ai_speed"],
                _tk_window_speedup(params, ss("tk_cal_capability"), ss("tk_cal_compute")),
                _TK_AL_HUMAN_HOURS),
            experiment_software=(float(ss("tk_cal_capability")) / float(ss("tk_cal_compute")))
            ** params["exp_software"])
        w = ss("tk_cal_weight") / 100
        calibration["quality_prior"] = params["taste_slope"]
        calibration["weight"] = w
        params["taste_slope"] = (1 - w) * params["taste_slope"] + w * calibration["quality_slope"]
    n = len(onset_years)
    activity = _tk_rsi_activity(evidence, today, n)
    if activity is None:
        return "The RSI experiment series has no positive growth projection to inherit."
    experiment_starts, experiment_slopes = activity
    # Seeded here, not by whatever ran before, so every tab that reads
    # Takeoff gets the same draws.
    with _seeded_rng(_tk_seed()):
        dc = _tk_dc_compute(today, n) if ss("tk_dc_compute") else None
    # The compute growth behind today's trend is history either way: the flat
    # rate is the projection only, so lowering it cannot credit the past climb
    # to algorithms (`test_flat_compute_reads_history_from_the_data_centers`).
    compute_rates, hist_compute = dc if dc else (None, _tk_hist_compute_rate())
    # Today's ECI growth sets today's software pace: the doubling time is the
    # fitted line's, sped up so the modeled growth today is `tk_eci_today`.
    # ECI per unit of efficiency stays the fit's.
    eci_today = float(ss("tk_eci_today"))
    software_pace = _tk_eci_today_pace(params, hist_compute, eci_today)
    if software_pace is None:
        return {"error": f"Today's ECI growth ({eci_today:g} points a year) must exceed "
                         "what compute growth alone adds."}
    # Breakthroughs come on top of today's pace: the window that sets it (the
    # latest half year) holds no 10x jump, so what it measures is the smooth
    # part, and `jump_share` of the expected progress is added as jumps
    # (`test_breakthroughs_add_to_todays_measured_pace`).
    if params["frozen_from_history"]:
        then = _tk_frozen_then(eci_today, hist_compute)
        if then is None:
            return {"error": "Compute growth alone exceeds the 2024-25 pace the frozen-AI "
                             "pace is read from."}
        params["frozen_then_share"] = min(then["share"], 2.0)
        params["frozen_then_accel"] = float(np.clip(then["accel"], -2, 2))
    on_top = 1 / (1 - params["jump_share"] / 100)
    params["software_months"] = params["software_months"] / (software_pace * on_top)
    # Today's research pace is that software pace, by definition; scenarios
    # keep the activity draws' spread around it.
    pace_today = round(float(software_pace), 2)
    pace_yield = pace_today / float(np.median(np.exp(experiment_starts)))
    # The model starts at today's trained frontier (`_tk_trained_now`), each
    # scenario at its own draw (`_tk_start_draws`), carried as an offset from
    # the median every display quotes.
    eci_lead = max((_tk_trained_now(eci_today, today)
                    - _eci_pace_frontier("US best")[-1]['eci_score']) / eci_today, 0.0)
    _, eci_now, eci_ppy, eci_base = _tk_eci_scale(params, hist_compute, eci_lead,
                                                  ppy=eci_today)
    _starts = _tk_start_draws(eci_today, len(onset_years), params["seed"], today)[0]
    eci_start_dev = _starts - np.median(_starts)
    eci_rates = _tk_eci_rates(params, hist_compute, ppy=eci_today)
    ultra = _tk_ultra_eci()
    # A model at ultraintelligence has automated coding whatever the projection's
    # date says, so RSI never waits on a later inherited date.
    coding_level = ultra - (eci_now + eci_start_dev)   # per draw, in ECI points
    coding_weights = (eci_rates["compute"], eci_rates["software"])
    human_curve = _tk_human_curves(len(onset_years), params["seed"], today)
    progress(1)
    rest = (experiment_starts, experiment_slopes, pace_yield, compute_rates,
            hist_compute, coding_level, coding_weights, human_curve)
    # One pace sets both dates: rank a first run's draws by when research
    # direction could be handed over, reassign the RSI projection's coding dates
    # along it, and run again. The pairing reads only to `_TK_PAIRING_YEARS` and the
    # simulation is causal, so that first run stops a month past it
    # (`test_the_pairing_run_stops_where_the_pairing_reads`).
    corr = float(ss("tk_coding_pairing"))
    if corr > 0:
        capability, ready = _tk_simulate(
            dict(params, years=min(horizon, _TK_PAIRING_YEARS + 1 / 12)), onset_years,
            _TK_SOURCE_DIGEST, *rest, capability_at=_TK_PAIRING_YEARS)
        onset_years = _tk_pair_onset(onset_years, ready, capability, corr,
                                     int(params["seed"]))
        progress(2)
    inputs = dict(params=params, rest=rest, hist_compute=hist_compute, eci_rates=eci_rates,
                  eci_lead=eci_lead, eci_start_dev=eci_start_dev, eci_today=eci_today,
                  ultra=ultra, eci_base=eci_base, experiment_starts=experiment_starts,
                  pace_today=pace_today, pace_yield=pace_yield, software_pace=software_pace,
                  day=today)
    run = dict(_tk_finish(inputs, onset_years), inputs=inputs, onset=onset_years)
    # Breakthroughs leak back: China's takeoff on this run, then the US again
    # with China's ideas arriving (`_tk_inbound`). One pass each way; every run
    # built on these inputs (Pacing's levers) takes the same arrivals.
    share = _cn_tk_settings()["jump_leak"]
    if params["jump_share"] > 0 and share > 0:
        cn = _cn_tk_run(today, run)
        if cn is not None:
            inputs["inbound"] = _tk_inbound(cn, len(onset_years), params, share,
                                            _cn_tk_settings()["jump_lag"])
            run = dict(_tk_finish(inputs, onset_years), inputs=inputs, onset=onset_years)
    return run


def _tk_giveback(run, start):
    """The no-policy `run`'s difficulty stock for a policy from `start`
    (`_tk_simulate`'s `giveback`), or None when every draw keeps all of it."""
    stock = run["result"]["workflow_progress"].get("difficulty_stock")
    if not takeoff.giveback_active(run["inputs"]["params"]) or stock is None:
        return None
    return (float(start), run["result"]["workflow_progress"]["years"], stock)


def _tk_finish(inputs, onset_years, cut=None, years=None, review=None, limit=None,
               cap=None, lag=None, giveback=None):
    """`_tk_run`'s last step, the simulation on its prepared `inputs` and
    paired coding dates, read as ECI; `cut`, `review` and `limit` as `_tk_simulate`
    takes them, `cap` as `_tk_cap`, `giveback` as `_tk_giveback`, and with
    `years` the run stops at the first month that many years out."""
    params, ultra = inputs["params"], inputs["ultra"]
    full = params["years"]
    # Stopped on one of the full run's own months, so its grid is that run's.
    months = np.arange(0, full, 1 / 12)
    if years is not None and years <= months[-1]:
        params = dict(params, years=float(months[np.searchsorted(months, years)]))
    lift = None if cap is None else _tk_cap_lift(cap, params)
    result = _tk_simulate(params, onset_years, _TK_SOURCE_DIGEST, *inputs["rest"], cut=cut,
                          cut_years=full if cut is not None and params["years"] < full else None,
                          review=review, limit=_tk_merge_limits(
                              limit, None if cap is None else (cap[0], cap[1], lift)),
                          inbound=inputs.get("inbound"), lag=lag, giveback=giveback)
    # The ECI trend reflects the compute growth behind it: the data-center
    # series' own historical fit when its projection is in use.
    for key in ("hist_compute", "eci_rates", "eci_lead", "eci_start_dev", "eci_today"):
        result[key] = inputs[key]
    result["floor_holds"] = (_tk_cut_hold(cut, _PC_RESEARCH), _tk_cut_hold(cut, _PC_FREEZE))
    eci = _tk_eci(result, params, ultra)
    # A model at the ultraintelligence threshold has automated coding. The
    # simulator checks that on its own capability; the ECI path adds the
    # early-trend floor, so with a low threshold the path can reach it first:
    # date coding no later than that (RSI, which needs coding, is unmoved).
    result["coding_at"] = np.minimum(np.asarray(result["coding_at"], dtype=float),
                                     eci["ultra"])
    if cap is not None:
        result, eci = _tk_cap(result, eci, cap[0], cap[1], lift,
                              cap[3] if len(cap) > 3 else None)
    return {"params": params, "result": result, "eci": eci, **{
        k: inputs[k] for k in ("eci_base", "experiment_starts", "pace_today", "pace_yield",
                               "software_pace")}}


def _tk_run_cut(run, cut, years=None, review=None, limit=None, cap=None, lag=None):
    """`run` (a `_tk_run`) again under an R&D compute cut, a ban on runaway
    RSI, a limit on AI in AI R&D and/or a capability cap (`cut`, `review`,
    `limit` as `_tk_simulate` takes them, `cap` as `_tk_finish`, any None):
    once on the same coding dates, then on those dates moved to where the
    slowed run reaches the same capability (`_tk_cut_onset`; a second pass
    moves them by days). With `years`, the second pass stops that many
    years out: the simulation is causal, so its months are the full run's
    (`test_a_cut_run_stopped_early_is_the_full_run_so_far`). The first pass
    runs whole, since a date it moves past the stop still shapes the months
    before it."""
    start = min(([_tk_cut_start(cut)] if cut else []) + ([review[0]] if review else [])
                + ([limit[0]] if limit else []) + ([cap[0]] if cap else [])
                + ([lag[0]] if lag else []))
    inputs = run["inputs"]
    gb = _tk_giveback(run, start)
    fixed = _tk_finish(inputs, run["onset"], cut, review=review, limit=limit, cap=cap,
                       lag=lag, giveback=gb)
    onset = _tk_cut_onset(run["onset"], run, fixed, start)
    slowed = dict(_tk_finish(inputs, onset, cut, years, review, limit, cap, lag, gb),
                  inputs=inputs, onset=onset)
    pause = _tk_cut_hold(cut, _PC_RESEARCH) if cut and isinstance(cut[0], tuple) else None
    if inputs.get("inbound") is None or pause is None:
        return slowed
    # Under a research pause, China's breakthroughs as `_tk_run` takes them,
    # from China's takeoff on the slowed US, then the slowed US again: one
    # pass each way; other plans keep the free run's, as the pass doubles a
    # plan's run (`test_a_slowed_us_takes_china_breakthroughs_from_china_on_it`).
    cn = _cn_tk_run(inputs["day"], slowed, {"horizon": years} if years else None)
    if cn is None:
        return slowed
    cfg = _cn_tk_settings()
    inputs = dict(inputs, inbound=_tk_inbound(cn, len(onset), inputs["params"],
                                              cfg["jump_leak"], cfg["jump_lag"], pause))
    return dict(_tk_finish(inputs, onset, cut, years, review, limit, cap, lag, gb),
                inputs=inputs, onset=onset)


def _tk_hist_compute(today):
    """The US compute growth (log a year) behind today's ECI trend in the
    Takeoff run, as China's leak share is measured against it; None without a
    run."""
    day = today.replace(hour=0, minute=0, second=0, microsecond=0)
    run = _tk_run_seeded(day)
    if not isinstance(run, dict) or "error" in run:
        return None
    hist = run["result"].get("hist_compute")
    return hist if hist is not None else float(np.log(run["params"]["compute_growth"]))


def _cn_tk_run(today, run=None, pacing=None):
    """China's takeoff, run as a follower of the Takeoff tab's US scenarios
    (`run`, `_tk_run`'s result; read seeded when not given): the same draws of
    every structural setting, scenario by scenario, so each pairs with its US
    one. `pacing` (the Pacing tab's levers, all optional) bends it: 'clock'
    ((draws x months) years from today -> the US's progress clock then),
    'teacher_cap' (per draw, the best queryable US model), 'distill_scale' /
    'leak_scale' / 'theft_scale' (per month on the grid; the leak's by the
    month an idea left the US), 'theft', 'theft_jump', 'weight_theft' (as in
    `takeoff.FOLLOWER_OPTIONAL`), 'absorb' (the leak's years), 'band'
    (training compute OOM/yr, an 80% range), 'compute_rate' ((years, OOM/yr
    per draw) -> OOM/yr per draw x month) and 'experiment_offset' (log of
    installed compute under the levers over without, per month), 'horizon'
    (years from today the run need reach: Pacing reads no further).

    Returns {'years', 'paths' (China's trained ECI, draws x months),
    'us_paths', 'level', 'slope', 'source', 'when' / 'us_when' (each
    milestone per draw, years from today), 'sources' (cumulative ECI by
    source, draws x months), 'cal', 'inputs'}, or None when it cannot run."""
    day = today.replace(hour=0, minute=0, second=0, microsecond=0)
    if run is None:
        run = _tk_run_seeded(day)
    if not isinstance(run, dict) or "error" in run:
        return None
    pc = pacing or {}
    cal = _cn_tk_calibration(_eci_mtime(), _cn_src_mtime(law=False), pc.get("payoff"))
    if cal is None:
        return None
    cfg = _cn_tk_settings()
    res, eci, params = run["result"], run["eci"], run["params"]
    wp = res["workflow_progress"]
    years, n = wp["years"], len(res["onset"])
    seed = int(params["seed"])
    ch = cal["ch"]
    lag = _ship_lag("cn")
    level, slope, source = _cn_tk_levels(cal, n, seed, day, lag)
    rates = res["eci_rates"]
    w_c, w_s = cal["a_partial"] / np.log(10), rates["software"]
    # Any extra slope the drawn level implies (`slope` over the measured) is
    # split across own research, distillation and the leak in today's
    # proportions (`k`); compute is measured apart, so it takes none.
    k = _cn_tk_lift(ch, slope)
    innovation = np.maximum(ch["innovation"] * k, _CN_TK_INNOVATION_FLOOR)
    software_scale = innovation / (w_s * np.log(2) * 12 / params["software_months"])
    rng = np.random.default_rng(seed + 11)
    lo, hi = pc.get("band") or _CN_TK_COMPUTE_OPTIONS[cfg["compute"]]()
    oom = np.maximum(0.5 * (lo + hi) + rng.standard_normal(n) * (hi - lo) / (2 * 1.2816), 0.0)
    compute_rates = oom * np.log(10)
    experiment_rates = cal["exp_fwd"] * np.exp(_CN_TK_EXP_SPREAD * rng.standard_normal(n))
    # Only every k-th US scenario gets a Chinese twin (`_CN_TK_DRAWS`); every
    # per-scenario input is drawn for all of them first, so a twin's never
    # depend on how many there are.
    full_n, keep = n, _cn_tk_rows(n)
    n = len(keep)
    level, slope, source, innovation, software_scale, oom, compute_rates, experiment_rates, k = (
        v[keep] for v in (level, slope, source, innovation, software_scale, oom, compute_rates,
                          experiment_rates, k))
    # Under a capability cap, hours by ECI read the uncapped model (`_tk_cap`).
    us_paths, us_model = eci["paths"][keep], eci.get("model_uncapped", eci["model"])[keep]
    us_cap, us_soft = wp["capability_log"][keep], wp["software_realized_log"][keep]
    hist_us = res.get("hist_compute")
    leak, us_algo = _cn_tk_leak(cal, hist_us if hist_us is not None
                                else np.log(params["compute_growth"]))
    # The US leader, on the Pacing clock when paced: its released paths
    # (trained, a ship lag back) are what China distills, its released
    # algorithmic ECI what leaks. Before today both run back on their trends.
    lead, ppy = res["eci_lead"], eci["ppy"]
    soft_trained = w_s * us_soft
    clock = pc.get("clock") or (lambda u: u)
    grid = np.broadcast_to(years, (n, len(years)))
    rows = np.arange(n)[:, None]

    def at(paths, u, back):
        u = np.asarray(u, dtype=float)
        x = np.clip(u, 0.0, years[-1]) / (years[1] - years[0])
        i = np.minimum(x.astype(int), len(years) - 2)
        f = x - i
        v = paths[rows, i] * (1 - f) + paths[rows, i + 1] * f
        return np.where(u < 0, paths[:, :1] + back * u, v)
    trained = at(us_paths, clock(grid), ppy)
    released = np.minimum(at(us_paths, clock(grid - lead), ppy), trained)
    soft_released = at(soft_trained, clock(grid - lead), us_algo)
    if pc.get("teacher_cap") is not None:
        released = np.minimum(released, np.asarray(pc["teacher_cap"], dtype=float)[:, None])
    d, mid, _half, _name = cal["anchor"]
    scored_now = mid + ch["obs"] * ((day - d).days + lag) / 365.25
    # Today's measured distillation against today's gap to the US release.
    distill = ch["distillation"] / max(
        float(np.median(us_paths[:, 0] - ppy * lead)) - scored_now, 1.0)
    follower = {
        "years": years, "eci": np.maximum.accumulate(us_model, axis=1),
        "capability": us_cap, "rate": res["capability_rate"][keep], "ppy": ppy,
        "teacher": released, "software_eci": soft_released, "software_ppy": us_algo,
        "eci_now": level, "weights": (w_c, w_s),
        "distill": distill * cfg["distill"] * k,
        "leak": np.minimum(leak * cfg["leak"] * k, 1.0),
        "theft": pc.get("theft", cfg["theft"]), "absorb": pc.get("absorb", _CC_DIFF_ABSORB_YRS)}
    for key in ("distill_scale", "leak_scale", "theft_scale", "theft_jump", "weight_theft"):
        if pc.get(key) is not None:
            follower[key] = pc[key]
    # Leaked and stolen ideas close on the US's trained frontier, which a
    # release freeze leaves free; distillation on what it released.
    follower["trained"] = trained
    ca = np.asarray(res["coding_at"], dtype=float)[keep]
    us_coder = np.where(np.isfinite(ca) & (ca <= years[-1]),
                        _tk_path_at(us_paths, years, ca), eci["ultra_level"])
    hist_compute = _CC_CN_HIST_COMPUTE * np.log(10)
    # Policy paths: training compute from its rate a month, slowing from the
    # model's slowdown date as constant rates do; experiments on China's
    # installed compute under the levers.
    compute_path = experiment_path = None
    slow = np.where(years < params["compute_slow_years"], 1.0, params["compute_slowdown"] / 100)
    if pc.get("compute_rate") is not None:
        r = np.log(10) * np.maximum(pc["compute_rate"](years, oom), 0.0) * slow[None, :]
        compute_path = (years, np.concatenate(
            [np.zeros((n, 1)), np.cumsum(0.5 * (r[:, 1:] + r[:, :-1]) * np.diff(years), axis=1)],
            axis=1))
    # The export-control law is a policy path too, so its loss counts whole
    # even where the fitted share is 0 (docs/takeoff.md, section 5).
    offset = pc.get("experiment_offset")
    if _export_law_on():
        ratio = _cn_law_ratio(day, day)
        offset = (np.log([ratio(t) for t in years])
                  + (0.0 if offset is None else np.asarray(offset, dtype=float)))
    if offset is not None:
        base = np.concatenate([[0.0], np.cumsum(0.5 * (slow[1:] + slow[:-1]) * np.diff(years))])
        experiment_path = (years, experiment_rates[:, None] * base[None, :]
                           + np.asarray(offset, dtype=float)[None, :])
    human_curve = _tk_human_curves(full_n, params["seed"], day)
    if human_curve is not None:
        human_curve = (human_curve[0],) + tuple(
            v[keep] if np.ndim(v) == 2 and len(v) == full_n else v for v in human_curve[1:])
    sim_params = (dict(params, years=min(params["years"], float(pc["horizon"])))
                  if pc.get("horizon") else params)
    out = _cn_tk_simulate(sim_params, _TK_SOURCE_DIGEST, software_scale, compute_rates,
                          hist_compute, experiment_rates, cal["exp_hist"],
                          np.maximum(us_coder - level, 0.1), (w_c, w_s), human_curve, follower,
                          compute_path, experiment_path, (full_n, keep),
                          np.full(n, _cn_tk_automated_scale(day, params["parallelization"])))
    cw = out["workflow_progress"]
    cap, soft = cw["capability_log"], cw["software_realized_log"]
    years = cw["years"]            # China's own grid, cut at any horizon
    us_paths = us_paths[:, :len(years)]
    follow = cw["follow_eci"]
    model = level[:, None] + w_c * (cap - soft) + w_s * soft
    # As on the US side: today's trend (China's own slope) floors the first
    # `_TK_ECI_FLOOR_YEARS`, before the next model ships, and its lift then fades out.
    trend = level[:, None] + slope[:, None] * years[None, :]
    floored = np.maximum(model, trend)
    j = min(np.searchsorted(years, _TK_ECI_FLOOR_YEARS), len(years) - 1)
    fade = np.clip(1 - (years - years[j]) / _TK_ECI_FLOOR_FADE_YEARS, 0, 1)
    paths = np.where(years[None, :] <= years[j], floored,
                     model + (floored[:, j] - model[:, j])[:, None] * fade[None, :])
    paths = np.maximum.accumulate(paths, axis=1)
    copied = sum(follow.values())
    sources = {"Compute": w_c * (cap - soft), "Own research": w_s * soft - copied,
               "Distillation": follow["distillation"], "US software leaked": follow["leak"],
               "US software stolen": follow["theft"], "Weights stolen": follow["weights"],
               "Early trend floor": paths - model}
    ultra = eci["ultra_level"]
    return {"years": years, "paths": paths, "us_paths": us_paths,
            "us_trained": trained[:, :len(years)],
            "jumps": (out["jump_times"], out["jump_sizes"]),
            "rows": keep, "cycle_months": 12 * _tk_cycle_years(params),
            "level": level, "slope": slope, "source": source, "sources": sources, "cal": cal,
            # Coding no later than the ultraintelligence threshold, as for the US.
            "when": {"automated coder": np.minimum(np.asarray(out["coding_at"], float),
                                                   _tk_first_reach(paths, years, ultra)),
                     "RSI": np.asarray(out["events"]["RSI"], float),
                     "ultraintelligence": _tk_first_reach(paths, years, ultra)},
            "us_when": {"automated coder": ca,
                        "RSI": np.asarray(res["events"]["RSI"], float)[keep],
                        "ultraintelligence": np.asarray(eci["ultra"], float)[keep]},
            "today_direction": out["today_hours"]["human_direction"],
            "inputs": {"innovation": innovation, "compute_rates": compute_rates,
                       "experiment_rates": experiment_rates, "distill": follower["distill"],
                       "leak": follower["leak"], "theft": follower["theft"], "us_algo": us_algo,
                       "w": (w_c, w_s), "settings": cfg}}
