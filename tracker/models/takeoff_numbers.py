"""Every model-derived number `TAKEOFF_MODEL.md` and the Takeoff tab's help texts quote.

Each tier is a {name: text} dict. `live()` is cheap and the same for every visitor
(defaults, spread ranges, the automation ladder), so a help text reads it at render.
`fits()` and `evidence()` read data the session's settings move, and `baseline()` /
`ablations()` run the model as the app does; only `check_takeoff_numbers.py` computes
those, at the defaults, into `takeoff_numbers.json`, which `num()` reads for any name
`live()` lacks. So a help text never runs the model, and `live()` draws nothing
(`test_takeoff_numbers.py`).
"""

import json
from datetime import datetime, timedelta
from functools import lru_cache
from statistics import NormalDist

import numpy as np
import streamlit as st

import takeoff_model as takeoff

from tracker import run_state
from tracker.config import data_path
from tracker.data.rsi import (
    load_rsi_automation, load_rsi_code, load_rsi_experiments, _rsi_al5_lag, _rsi_al5_gap_shape,
    _RSI_AL5_TAU_HI_MULT, _TASTEVAL_ECI_PER_DOUBLING,
)
from tracker.models.rsi_evidence import _metr_pace_series, _METR_PACE_BW_YEARS
from tracker.models.takeoff import (
    _TK_AL_STAGE_HOURS_PRIOR, _TK_ACTIVITIES, _TK_COMPUTE_SLOW_YEAR, _TK_DEFAULTS,
    _TK_MODEL_DEFAULTS, _TK_NEXTSTEP_WEIGHT, _TK_SIM_END_YEAR, _TK_TREND_OWN, _TK_TREND_SAME,
    _TK_TREND_SCALED,
    _TK_YEARLY_BASE_YEAR,
    _tk_coding_fit, _tk_copies_yearly, _tk_eci_rates, _tk_eci_today_pace,
    _tk_evidence_chain, _tk_hist_compute_rate, _tk_ladder_curve, _tk_ladder_human_share,
    _tk_ladder_start_row, _tk_speedup_yearly, _tk_uplift_band,
    _tk_year_gain,
)
from tracker.models.takeoff_china import _cn_tk_automated_scale
from tracker.models.takeoff_runs import _cn_tk_run, _tk_run_cut_seeded, _tk_run_seeded

TABLE = "takeoff_numbers.json"
_Z80, _Z90 = NormalDist().inv_cdf(.9), NormalDist().inv_cdf(.95)
_LN10 = float(np.log(10))


def _f(v, digits=0):
    """`v` to `digits` decimals, thousands separated."""
    return f"{float(v):,.{digits}f}"


def _g(v):
    """A setting as its control shows it: no trailing zeros, thousands separated."""
    v = float(v)
    return f"{v:,.0f}" if v == int(v) and abs(v) >= 10000 else f"{v:g}"


def _mon(day, years):
    """The month `years` after `day`, "Nov 2028"; "never" for a date that does not come."""
    if not np.isfinite(years):
        return "never"
    return (day + timedelta(days=float(years) * 365.25)).strftime("%b %Y")


def _logit_range(centre, sigma, z):
    """(low, high) of a logit-normal around `centre` (a share) at +-`z` sigma."""
    mid = np.log(centre / (1 - centre))
    return tuple(float(1 / (1 + np.exp(-(mid + s * z * sigma)))) for s in (-1, 1))


def _defaults():
    """The settings a default run uses: the model file's, the app's on top."""
    return {**takeoff.DEFAULTS, **{k[3:]: v for k, v in _TK_DEFAULTS.items()}}


def _settings():
    """`d.<key>`: the app's default for every numeric Takeoff setting; `m.<key>`: the
    model file's, where the app overrides it."""
    out = {}
    for prefix, values in (("d.", _defaults()), ("m.", takeoff.DEFAULTS)):
        for key, v in values.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[prefix + key] = _g(v)
    return out


def _spreads(d):
    """The range each per-scenario draw's spread gives at the app's defaults, as
    `takeoff.simulate` draws them: lognormal factors, logit-normal shares."""
    out = {}
    lo, hi = (np.exp(s * _Z90 * d["returns_spread"] / 100) for s in (-1, 1))
    out["returns_sigma"] = _f(d["returns_spread"] / 100, 2)
    out["returns_lo"], out["returns_hi"] = _f(lo, 2), _f(hi, 1)
    lo, hi = (np.exp(s * _Z80 * d["judgment_spread"] / 100) for s in (-1, 1))
    out["judgment_sigma"] = _f(d["judgment_spread"] / 100, 1)
    out["judgment_lo"], out["judgment_hi"] = _f(lo, 1), _f(hi, 1)
    out["drift_range"] = _f(_Z80 * d["drift_spread"])
    elas = 1 / (1 - d["substitution"])
    lo, hi = (elas * np.exp(s * _Z90 * d["substitution_spread"] / 100) for s in (-1, 1))
    out["elasticity"] = _f(elas, 2)
    out["elasticity_sigma"] = _f(d["substitution_spread"] / 100, 1)
    out["elasticity_lo"], out["elasticity_hi"] = _f(lo, 2), _f(hi, 1)
    # Unlimited labor multiplies a CES mean of two equal inputs by at most 2^(-1/rho).
    out["ces_cap"] = _f(2 ** (-1 / d["substitution"]))
    lo, hi = _logit_range(d["scale_dependent"] / 100, d["scale_dependent_spread"] / 100, _Z80)
    out["scale_sigma"] = _f(d["scale_dependent_spread"] / 100, 1)
    out["scale_lo"], out["scale_hi"] = _f(100 * lo), _f(100 * hi)
    lo, hi = (10 ** (d["scale_lag_oom"] * np.exp(s * _Z80 * d["scale_lag_spread"] / 100))
              for s in (-1, 1))
    out["scale_lag_x"] = _f(10 ** d["scale_lag_oom"], 1).rstrip("0").rstrip(".")
    out["scale_lag_sigma"] = _f(d["scale_lag_spread"] / 100, 1)
    out["scale_lag_lo"], out["scale_lag_hi"] = _f(lo, 1), _f(hi, 1)
    lo, hi = (np.exp(s * _Z80 * d["scale_lag_spread"] / 100) for s in (-1, 1))
    out["scale_lag_setting_lo"], out["scale_lag_setting_hi"] = _f(lo, 1), _f(hi, 1)
    lo, hi = _logit_range(d["fast_share"] / 100, d["fast_share_spread"] / 100, _Z80)
    out["fast_sigma"] = _f(d["fast_share_spread"] / 100, 1)
    out["fast_lo"], out["fast_hi"] = _f(100 * lo), _f(100 * hi)
    out["slow_share"] = _g(100 - d["fast_share"])
    # The agents' share of all compute: logit-normal within the non-training pool.
    agent = 100 - d["training_share"] - d["experiment_share"]
    pool = (100 - d["training_share"]) / 100
    lo, hi = (pool * v for v in _logit_range(agent / 100 / pool, d["agent_share_spread"] / 100, _Z80))
    out["agent_share"] = _f(agent, 1)
    out["agent_lo"], out["agent_hi"] = _f(100 * lo, 1), _f(100 * hi)
    out["bar_lo"] = _g(d["full_human"] / d["full_human_spread"])
    out["bar_hi"] = _g(d["full_human"] * d["full_human_spread"])
    lo, hi = _tk_uplift_band(d["human_uplift"], d["human_uplift_spread"])
    out["uplift_lo"], out["uplift_hi"] = _f(lo, 2), _f(hi, 2)
    lo, hi = (np.exp(s * _Z80 * d["uncertainty"] / 100) for s in (-1, 1))
    out["uncertainty_sigma"] = _f(d["uncertainty"] / 100, 1)
    out["uncertainty_lo"], out["uncertainty_hi"] = _f(lo, 1), _f(hi, 1)
    out["speed_slope_factor"] = _f(np.exp(d["speed_slope_spread"]), 1).rstrip("0").rstrip(".")
    return out


def _jumps(d):
    """Breakthrough sizes as `takeoff.jump_draws` draws them: a Pareto in log10
    size above `jump_min_oom`, capped at `jump_cap_oom`."""
    lam, span = d["jump_tail"] * _LN10, d["jump_cap_oom"] - d["jump_min_oom"]
    kept = -np.expm1(-lam * span)
    mean_oom = d["jump_min_oom"] + 1 / lam - span * np.exp(-lam * span) / kept
    over_100x = (np.exp(-lam * (2 - d["jump_min_oom"])) - np.exp(-lam * span)) / kept
    return {
        "jump_min_x": _f(10 ** d["jump_min_oom"]),
        "jump_cap_x": _f(10 ** d["jump_cap_oom"]),
        "jump_100x_one_in": _f(1 / over_100x),
        # Jumps a year when half of 0.5 OOM a year of progress arrives as jumps.
        "jumps_per_year_at_half": _f(0.5 * 0.5 / mean_oom, 1),
        "jump_years_at_half": _f(mean_oom / (0.5 * 0.5)),
        "jump_on_top": _f(1 / (1 - d["jump_share"] / 100), 2),
    }


def _default_rates(d):
    """(hist, today's pace, software doubling months, ECI rates) as `_tk_run` sets
    them at the defaults: today's pace with breakthroughs' expected progress on top."""
    hist = _tk_hist_compute_rate()
    pace = _tk_eci_today_pace(takeoff.DEFAULTS, hist, d["eci_today"])
    on_top = 1 / (1 - d["jump_share"] / 100)
    months = takeoff.DEFAULTS["software_months"] / (pace * on_top)
    rates = _tk_eci_rates(dict(takeoff.DEFAULTS, software_months=months), hist,
                          ppy=d["eci_today"])
    return hist, pace, months, rates


def spark_points():
    """ECI points a 10x gain in algorithmic efficiency is worth at the defaults:
    the 3-month gain `stats` counts as a spark, whatever the run's own rate."""
    return _default_rates(_defaults())[3]["software"] * _LN10


def _eci(d):
    """ECI exchange rates and today's pace at the defaults."""
    hist, pace, months, rates = _default_rates(d)
    today = d["eci_today"]
    base = _tk_eci_rates(takeoff.DEFAULTS, hist)
    # With breakthroughs off nothing comes on top of today's pace, so 10x is worth more.
    smooth = _tk_eci_rates(dict(takeoff.DEFAULTS, software_months=takeoff.DEFAULTS["software_months"] / pace),
                           hist, ppy=today)
    compute_pts = rates["compute"] * hist
    slow = d["compute_slowdown"] / 100
    lag_years = d["scale_lag_oom"] * _LN10 / hist
    return {
        "hist_compute_x": _f(np.exp(hist), 1),
        "slow_compute_x": _f(np.exp(hist * slow), 1),
        "boost_compute_x": _f(np.exp(hist * d["rsi_compute_boost"]), 1),
        "boost_slow_compute_x": _f(np.exp(hist * slow * d["rsi_compute_boost"]), 1),
        "scale_lag_months": _f(12 * lag_years),
        "eci_per_10x_compute": _f(rates["compute"] * _LN10, 1),
        "eci_per_10x_algo": _f(rates["software"] * _LN10, 1),
        "eci_per_10x_algo_smooth": _f(smooth["software"] * _LN10, 1),
        "eci_compute_ppy": _f(compute_pts, 1),
        "eci_algo_left": _f(today - compute_pts, 1),
        "eci_algo_fg": _f(base["fg_b_time"], 1),
        "eci_algo_pooled": _f(base["pooled_b_time"], 1),
        "eci_base_ppy": _f(base["ppy"], 1),
        "eci_base_algo": _f(base["algo_ppy"], 1),
        "pace_today": _f(pace, 2),
        "software_months_today": _f(months, 1),
    }


def _pace_series():
    """What the frontier's recent climb holds: the largest gain inside four
    months since 2024, and how much of the pace's kernel weight is before 2025."""
    dates, vals = _metr_pace_series()
    best = max((vals[j] - vals[i] for i, a in enumerate(dates) if a >= datetime(2024, 1, 1)
                for j in range(i + 1, len(dates)) if (dates[j] - a).days <= 122), default=0.0)
    t = np.array([(a - dates[-1]).days / 365.25 for a in dates])
    w = np.exp(-0.5 * (t / _METR_PACE_BW_YEARS) ** 2)
    early = np.array([a < datetime(2025, 1, 1) for a in dates])
    return {"largest_4mo_gain": _f(best, 1),
            "pre2025_weight_pct": f"{100 * w[early].sum() / w.sum():.1g}"}


def _labor(d):
    """Today's human share, AI's yearly speed-up, the coding fits and the AL5 gap."""
    rows = load_rsi_automation()
    h = _tk_ladder_human_share(_tk_ladder_start_row())
    cap, comp = d["cal_capability"], d["cal_compute"]
    months = takeoff.DEFAULTS["software_months"]
    lag = _rsi_al5_lag(rows)
    floor, mu, sigma = _rsi_al5_gap_shape(lag["lag"], lag["slow"], lag["floor"])
    out = {
        "human_share": _f(100 * h),
        # At the default trend's starts, which split the index's work by type.
        "human_speed": _f(100 / float(takeoff.WORKFLOW_WEIGHTS @ np.array(
            [_TK_DEFAULTS["tk_human_" + k] for k in takeoff.WORKFLOW_KEYS])), 2),
        "ai_speedup_yearly": _f(_tk_speedup_yearly(_TK_MODEL_DEFAULTS), 1),
        "copies_labor_pct": _f(100 * (_tk_copies_yearly(rows, _TK_MODEL_DEFAULTS) - 1), 1),
        "coding_fit_half": _f(_tk_coding_fit(0.5, cap, comp, months), 2),
        "coding_fit_one": _f(_tk_coding_fit(1.0, cap, comp, months), 2),
        "al5_gap_months": _f(lag["lag"] / 30.4375, 1),
        "al5_floor_months": _f(floor / 30.4375, 1),
        "al5_gap_p90_years": _g(round((floor + np.exp(mu + 1.282 * sigma)) / 365.25, 1)),
        "al5_slow_months": _f(_RSI_AL5_TAU_HI_MULT * lag["slow"] / 30.4375),
    }
    # The index's own projection of the hours people still do.
    curve = _tk_ladder_curve()
    if curve is not None:
        t, share = curve
        start = _tk_ladder_start_row()["date"]
        mid = float(np.interp((datetime(2027, 7, 1) - start).days / 365.25, t, share))
        out["ladder_mid2027_pct"] = _f(100 * mid)
        out["ladder_mid2027_cap"] = _f(1 / mid)
        under = t[np.argmax(share < d["full_human"] / 100)] if (share < d["full_human"] / 100).any() else np.inf
        out["ladder_under_bar"] = _mon(start, under)
    return out


def _evidence_tables():
    """The hand-set tables and data series the calibration section quotes."""
    ex = load_rsi_experiments()
    code = load_rsi_code()[-1]
    direction = _TK_AL_STAGE_HOURS_PRIOR[0]
    august = max((e["mult"] for e in ex if (e["date"].year, e["date"].month) == (2026, 8)),
                 default=float("nan"))
    out = {
        "experiments_n": _f(len(ex)),
        "experiments_first": _f(ex[0]["mult"], 2),
        "experiments_last": _f(ex[-1]["mult"], 2),
        "experiments_growth": _f(ex[-1]["mult"] / ex[0]["mult"], 2),
        "experiments_august": _f(august, 2),
        "experiments_first_day": f"{ex[0]['date']:%B} {ex[0]['date'].day}, {ex[0]['date'].year}",
        "experiments_last_day": f"{ex[-1]['date']:%B} {ex[-1]['date'].day}",
        "code_latest_x": _f(code["mult"]),
        "code_latest_quarter": code["q"],
        "direction_prior": "/".join(_g(round(100 * v, 1)) for v in direction),
        "tasteval_pre": _f(_TASTEVAL_ECI_PER_DOUBLING[0], 1),
        "tasteval_post": _f(_TASTEVAL_ECI_PER_DOUBLING[1], 1),
    }
    for name, w in zip(("direction", "experiments", "verification"), takeoff.WORKFLOW_WEIGHTS):
        out["weight_" + name] = _f(100 * w)
    reviewing = next(hours for name, _stage, hours in _TK_ACTIVITIES if name.startswith("Directing"))
    out["reviewing_al3"] = _f(100 * reviewing[3])
    out["nextstep_weight"] = _f(100 * _TK_NEXTSTEP_WEIGHT)
    return out


@lru_cache(maxsize=1)
def live():
    """The cheap numbers no session setting moves: the app's defaults and what
    follows from them, the automation ladder, the hand-set tables."""
    d = _defaults()
    out = _settings()
    for part in (_spreads(d), _jumps(d), _labor(d), _evidence_tables()):
        out.update(part)
    out["version"] = takeoff.MODEL_VERSION
    out["sim_end_year"] = str(_TK_SIM_END_YEAR)
    out["compute_slow_year"] = str(_TK_COMPUTE_SLOW_YEAR)
    out["first_year_base"] = str(_TK_YEARLY_BASE_YEAR)
    out["cycle_months"] = _g(takeoff.DEFAULTS["training_months"]
                             + takeoff.DEFAULTS["validation_months"])
    return out


def fits():
    """The ECI exchange rates, today's pace and compute's growth. The frontier they
    are fitted to follows the session's ECI settings, so the checker computes them
    at the defaults."""
    return {**_eci(_defaults()), **_pace_series()}


def evidence():
    """Numbers off the evidence chain at the defaults, which reads session state."""
    c = _tk_evidence_chain(dict(_TK_MODEL_DEFAULTS))
    readings = [c["e_ns"], c["tv"][0][3], c["tv"][1][3]]
    return {
        "judgment_nextstep": _f(readings[0], 2),
        "judgment_tasteval_pre": _f(readings[1], 2),
        "judgment_tasteval_post": _f(readings[2], 2),
        "judgment_disagree": _f(max(readings) / min(readings), 1),
        "copies_over_coding_pct": _f(100 * (c["copies_fit"] - 1), 1),
        "judgment_fitted": _g(round(c["fitted"], 2)),
    }


# --- Simulation-backed ------------------------------------------------------------------

def scenario(day, **settings):
    """The app's seeded Takeoff run on `day` at its defaults with `settings`
    (session-state keys, e.g. tk_ai_copies=0) on top: (run, China's run)."""
    for key in [k for k in st.session_state if k.startswith(("tk_", "rsi_", "pc_"))]:
        del st.session_state[key]
    for key, value in settings.items():
        st.session_state[key] = value
    run_state.begin()
    try:
        run = _tk_run_seeded(day)
        if not isinstance(run, dict) or "error" in run:
            raise RuntimeError(f"Takeoff did not run with {settings}: {run}")
        return run, _cn_tk_run(day, run)
    finally:
        for key in settings:
            del st.session_state[key]


def _q(samples, p):
    return takeoff.quantile(np.asarray(samples, dtype=float), p)


def _burst(run):
    """Years of 2025-level ECI progress in the year after RSI, per scenario
    reaching it, as the first-year card counts them: (burst, reached mask, unit)."""
    res, eci = run["result"], run["eci"]
    unit = _tk_year_gain(eci.get("trained") or eci["frontier"], _TK_YEARLY_BASE_YEAR) or eci["ppy"]
    burst = takeoff.progress_years(res, unit, level=eci["model"])
    return burst, ~np.isnan(burst), unit


def _year_window(run, day, year):
    """Month indices of `year`'s start and end on the run's grid, and the offsets."""
    yrs = np.asarray(run["result"]["workflow_progress"]["years"])
    a, b = ((datetime(y, 1, 1) - day).total_seconds() / (365.25 * 86400) for y in (year, year + 1))
    return int(np.argmin(np.abs(yrs - a))), int(np.argmin(np.abs(yrs - b))), a, b


def stats(run, cn, day):
    """One run's summaries, by short name: milestone months, first-year shares,
    2027's jumps and gains, China's milestones."""
    res, eci = run["result"], run["eci"]
    out = {}
    for name, when in (("rsi", res["events"]["RSI"]), ("ultra", eci["ultra"])):
        for tag, p in (("", .5), ("10", .1), ("90", .9)):
            out[name + tag] = _mon(day, _q(when, p))
    burst, ok, _unit = _burst(run)
    got = burst[ok]
    out["s3"], out["s10"] = _f(100 * np.mean(got >= 3)), _f(100 * np.mean(got >= 10))
    out["fy_median"] = _f(_q(got, .5), 1)
    # FOOM by returns to research and labor-compute elasticity, per scenario.
    draws, p = res["draws"], res["params"]
    sig = 1 / (1 - np.asarray(draws["substitution"]))
    r = p["parallelization"] / np.asarray(draws["difficulty"])
    r_bins = (r < 1, (r >= 1) & (r <= 2), r > 2, np.ones_like(ok))
    s_bins = (sig < .5, (sig >= .5) & (sig < 1), sig >= 1, np.ones_like(ok))
    for i, rb in enumerate(r_bins):
        for j, sb in enumerate(s_bins):
            m = rb & sb & ok
            out[f"foom_r{i}s{j}"] = _f(100 * np.mean(burst[m] >= 10)) if m.any() else "n/a"
    out["sigma_ge1"] = _f(100 * np.mean(sig >= 1))
    # 2027: a jump, the frontier's ECI gain, a spark (a 3-month gain worth a 10x jump).
    ia, ib, a, b = _year_window(run, day, 2027)
    jt = np.asarray(res["jump_times"])
    out["jump2027"] = _f(100 * np.mean(((jt >= a) & (jt < b)).any(axis=1))) if jt.size else "0"
    model = np.asarray(eci["paths"])
    gain = model[:, ib] - model[:, ia]
    for tag, pct in (("g10", 10), ("g50", 50), ("g90", 90)):
        out[tag] = _f(np.nanpercentile(gain, pct))
    spark_at = spark_points()
    spark = np.zeros(len(model), bool)
    for i in range(ia, min(ib, model.shape[1] - 3)):
        spark |= (model[:, i + 3] - model[:, i]) >= spark_at
    out["spark"] = _f(100 * spark.mean())
    wp = res["workflow_progress"]
    i2030 = int(np.argmin(np.abs(np.asarray(wp["years"]) - _year_window(run, day, 2030)[2])))
    out["agent_share_2030"] = _f(100 * np.nanmedian(np.asarray(wp["agent_share"])[:, i2030]), 1)
    at = res["outcomes"]["RSI"]
    out["rsi_hours_experiments"] = _f(100 * np.nanmedian(at["human_experiments"]))
    out["rsi_hours_verification"] = _f(100 * np.nanmedian(at["human_verification"]))
    if cn is not None:
        out.update(_china(run, cn, day))
    return out


def _china(run, cn, day):
    """China's run against its paired US scenarios."""
    out, gaps = {}, []
    for short, name in (("coder", "automated coder"), ("rsi", "RSI"), ("ultra", "ultraintelligence")):
        cn_at, us_at = _q(cn["when"][name], .5), _q(cn["us_when"][name], .5)
        out["cn_" + short] = _mon(day, cn_at)
        gaps.append(cn_at - us_at)
    out["cn_trail_lo"], out["cn_trail_hi"] = _f(min(gaps), 1), _f(max(gaps), 1)
    # Catching the US: China's trained ECI at or above its paired US scenario's
    # trained ECI in some month before 2031.
    years = np.asarray(cn["years"])
    before = years <= (datetime(2031, 1, 1) - day).total_seconds() / (365.25 * 86400)
    ahead = np.asarray(cn["paths"])[:, before] >= np.asarray(cn["us_paths"])[:, before]
    out["cn_catch_2031"] = _f(100 * ahead[:, 1:].any(axis=1).mean())
    # A Chinese breakthrough before the paired US scenario's first.
    first = lambda t: np.where(np.isfinite(t), t, np.inf).min(axis=1) if np.size(t) else np.inf
    cn_first = first(np.asarray(cn["jumps"][0], dtype=float))
    us_first = first(np.asarray(run["result"]["jump_times"], dtype=float)[cn["rows"]])
    out["cn_jump_first"] = _f(100 * np.mean(cn_first < us_first))
    return out


def _ai_accel_share(day):
    """AI's share (%) of the ECI speed-up since 2024-25: today's pace less the pace a
    month after AI is barred from research, over today's less 2024-25's. Compute's
    points are in both, so only algorithms' part falls."""
    barred = _tk_run_cut_seeded(day, None, years=2, limit=(0.0, None, None))
    # Each scenario's pace over its own today's, then the median.
    kept = np.exp(barred["result"]["workflow_progress"]["factor_medians"]["pace"][1])
    hist, _pace, _months, rates = _default_rates(_defaults())
    today, then = _defaults()["eci_today"], _tk_eci_rates(takeoff.DEFAULTS, hist)["ppy"]
    algorithms = today - rates["compute"] * hist
    return 100 * algorithms * (1 - kept) / (today - then)


def baseline(day):
    """The app's defaults: every summary `stats` gives, plus the first-year card's
    unit and the scales read off the run."""
    run, cn = scenario(day)
    res, eci = run["result"], run["eci"]
    out = stats(run, cn, day)
    _burst_, _ok, unit = _burst(run)
    out["fy_unit"] = _f(unit, 1)
    out["fy_x_per_year"] = _f(np.exp(run["eci_base"] * unit / eci["ppy"]), 1)
    out["scenarios"] = _f(len(res["onset"]))
    out["seed"] = _g(run["params"]["seed"])
    out["compute_x"] = _f(np.exp(np.median(res["compute"]["rate"])), 1)
    scale = _cn_tk_automated_scale(day, run["params"]["parallelization"])
    out["ai_accel_share"] = _f(_ai_accel_share(day))
    out["cn_automated_scale"] = _f(np.median(scale), 2)
    return out


_NO_JUMPS = {"tk_jump_share": 0.0}
_FAST_ALL = {"tk_fast_share": 99.0, "tk_fast_share_spread": 0.0, "tk_fast_months": 0.25}
_RHO_HALF = {"tk_substitution": 0.5, "tk_substitution_spread": 0.0}
# Each ablation the doc quotes: its settings over the defaults, and the `stats` it quotes.
ABLATIONS = {
    "work_fixed": ({"tk_speed_slope": 0.0}, ("ultra", "s3")),
    "work_low": ({"tk_speed_slope": 0.25}, ("ultra", "s10")),
    "work_high": ({"tk_speed_slope": 1.0}, ("ultra", "s10")),
    "boost_1x": ({"tk_rsi_compute_boost": 1.0}, ("ultra",)),
    "boost_now": ({"tk_rsi_compute_delay": 0.0}, ("ultra",)),
    "no_adoption": ({"tk_direction_adoption": 0.0}, ("rsi", "ultra")),
    "split_scaled": ({"tk_stage_trend": _TK_TREND_SCALED}, ("rsi", "ultra")),
    "one_trend": ({"tk_stage_trend": _TK_TREND_SAME}, ("rsi", "ultra")),
    "split_own": ({"tk_stage_trend": _TK_TREND_OWN}, ("rsi", "ultra")),
    "judgment_low": ({"tk_judgment_today": 0.75}, ("ultra",)),
    "judgment_high": ({"tk_judgment_today": 1.5}, ("ultra",)),
    "no_serial": ({"tk_serial_speedup": 0.0}, ("ultra", "s10")),
    "agents_2": ({"tk_experiment_share": 58.0}, ("ultra",)),
    "agents_20": ({"tk_experiment_share": 40.0}, ("ultra",)),
    "no_resplit": ({"tk_reallocate_compute": 0.0}, ("s10",)),
    "ceiling_unlinked": ({"tk_ceiling_returns_corr": 0.0}, ("foom_r2s2", "ultra")),
    "no_autopilot": ({"tk_rsi_autopilot": 0.0}, ("ultra",)),
    "lag_3x": ({"tk_scale_lag_oom": float(np.log10(3))}, ("ultra",)),
    "lag_10x": ({"tk_scale_lag_oom": 1.0}, ("ultra",)),
    "lag_100x": ({"tk_scale_lag_oom": 2.0}, ("ultra",)),
    "no_scale": ({"tk_scale_dependent": 0.0}, ("ultra", "s3")),
    "no_ceiling": ({"tk_ceiling_high_oom": 0.0}, ("ultra", "s10")),
    "no_jumps": (_NO_JUMPS, ("rsi", "rsi10", "rsi90", "ultra", "ultra10", "ultra90", "g10",
                             "g50", "g90", "spark", "cn_catch_2031", "cn_ultra")),
    "jumps_only": ({"tk_reset_chance": 0.0, "tk_jump_taste": 0.0},
                   ("rsi", "rsi10", "rsi90", "ultra", "ultra10", "ultra90", "g10", "g50",
                    "g90", "spark")),
    "jumps_resets": ({"tk_jump_taste": 0.0},
                     ("rsi", "rsi10", "rsi90", "ultra", "ultra10", "ultra90", "g10", "g50",
                      "g90", "spark")),
    "reset_0": ({"tk_reset_chance": 0.0}, ("rsi", "ultra", "g90", "spark")),
    "reset_40": ({"tk_reset_chance": 40.0}, ("rsi", "ultra", "g90", "spark")),
    "reset_80": ({"tk_reset_chance": 80.0}, ("rsi", "ultra", "g90", "spark")),
    "no_leak_back": ({"tk_cn_jump_leak": 0.0}, ("rsi", "ultra", "rsi90", "ultra90")),
    "copied_free": ({"tk_copied_difficulty": 0.0}, ("cn_catch_2031",)),
    "copied_free_no_jumps": ({"tk_copied_difficulty": 0.0, **_NO_JUMPS}, ("cn_catch_2031",)),
    "no_distill": ({"tk_cn_distill": 0.0}, ("cn_trail_lo", "cn_trail_hi")),
    "no_distill_leak": ({"tk_cn_distill": 0.0, "tk_cn_leak": 0.0},
                        ("cn_trail_lo", "cn_trail_hi")),
    "no_fast_at_scale": ({"tk_fast_at_scale": 0}, ("rsi", "ultra", "cn_catch_2031")),
    "fast_all": (_FAST_ALL, ("s3", "s10")),
    "rho_half": (_RHO_HALF, ("s3", "s10")),
    "fast_rho": ({**_FAST_ALL, **_RHO_HALF}, ("s3", "s10")),
    "fast_rho_r": ({**_FAST_ALL, **_RHO_HALF, "tk_returns": 1.2}, ("s3", "s10")),
}


def ablations(day, names=None):
    """`ab.<ablation>.<stat>` for every ablation (or `names`), one run each."""
    out = {}
    for name in names or ABLATIONS:
        settings, wanted = ABLATIONS[name]
        got = stats(*scenario(day, **settings), day)
        out.update({f"ab.{name}.{stat}": got[stat] for stat in wanted})
    return out


def quick(day):
    """Everything but the ablations: about one Takeoff rerun."""
    return {**live(), **fits(), **evidence(), **baseline(day)}


# --- The checked-in table ---------------------------------------------------------------

@lru_cache(maxsize=1)
def table():
    """`takeoff_numbers.json`'s {name: text}, with `as_of`, the day it was computed."""
    return json.loads(data_path(TABLE).read_text())["numbers"]


def num(name):
    """The number `name` as text: live when cheap, else the checked-in run's."""
    cheap = live()
    return cheap[name] if name in cheap else table()[name]
