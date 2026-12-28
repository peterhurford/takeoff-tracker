"""China's takeoff: calibration and settings for the follower simulation (docs/takeoff.md, section 5)."""

from datetime import datetime, timedelta

import numpy as np
import streamlit as st

import takeoff_model as takeoff

from tracker.data.eci import _eci_mtime, load_eci_compute, load_eci_frontier
from tracker.ship_lag import _ship_lag
from tracker.models.eci import (
    _metr_on_eci, _oeci_internal_on_eci, _rl_leads, _rl_median, _rl_model_days,
)
from tracker.models.datacenters import _cc_cn_band, _dc_cty_cn_access_pace
from tracker.models.china_sources import _cn_src_projection, load_china_compute_sources
from tracker.models.china import (
    _CC_CALIB_SINCE, _cc_cn_channels, _cc_country_frontier, _cc_frontier_anchor,
    _cc_frontier_eci_slope, _cc_frontier_grade_algo, _cc_pooled_decomp, _pc_cn_installed,
    _pc_us_installed,
)
from tracker.models.rsi_evidence import _metr_local_slope
from tracker.models.takeoff import _TK_CN, _TK_DEFAULTS, _tk_start_draws, _TK_US
from tracker.models.pacing import _pc_compute_payoff, _PC_DEFAULTS, _PC_PAYOFF_OPTIONS


# China's largest-run compute growth past the plans, OOM/yr as an 80% range:
# the export-control band (CHINA_COMPUTE_JUDGMENTS.md §1) or the
# China-accessible band with the offshore sites (§2).
_CN_TK_COMPUTE_OPTIONS = {
    "Export-control band": _cc_cn_band,
    "China-accessible (sites abroad)": _dc_cty_cn_access_pace}

# Experiment compute grows with China's total installed AI compute (every
# channel, `china_compute_sources.csv`): its growth over the latest stored
# year is the history behind today's pace, its projection the forward rate,
# each scenario's drawn lognormally around it with this 1-sigma.
_CN_TK_EXP_HIST_YEARS = (2025, 2026)
_CN_TK_EXP_FWD_YEARS = (2026, 2030)
_CN_TK_EXP_SPREAD = 0.3

# China's own research, ECI points a year, is never read below this: the
# channel split can leave it near zero.
_CN_TK_INNOVATION_FLOOR = 0.3

# Years of each grid the section's source table reads.
_CN_TK_TABLE_YEARS = (2027, 2028, 2030)

# China's takeoff runs on at most this many of the US run's scenarios, every
# k-th, each with its US twin's draws (`takeoff.simulate(draw_rows=...)`):
# a run costs about as much as the US one per scenario, and the Pacing tab
# reruns it at every lever change.
_CN_TK_DRAWS = 625


def _cn_tk_rows(n):
    """The US scenarios (rows of an `n`-draw run) China's takeoff pairs with."""
    return np.arange(0, n, max(1, int(np.ceil(n / _CN_TK_DRAWS))))


@st.cache_data(show_spinner=False, max_entries=8)
def _cn_tk_calibration(mtime, src_mtime, payoff=None):
    """What China's takeoff calibrates to, from the ECI and compute-source
    data: {'a_partial' (ECI per 10x training compute, Pacing's default
    payoff), 'ch' (`_cc_cn_channels`: China's observed slope split into
    compute, innovation, diffusion and distillation), 'cn_fr', 'anchor'
    (`_cc_frontier_anchor`),
    'exp_hist' / 'exp_fwd' (log growth a year of China's total installed
    compute, before the export-control law, which `_cn_tk_run` adds as a
    policy path)}, or None without the fits."""
    cc_rows = load_eci_compute(mtime=mtime)
    eci_all = load_eci_frontier(mtime=mtime)
    us_fr = _cc_country_frontier(eci_all, 'United States of America')
    cn_fr = _cc_country_frontier(eci_all, 'China')
    if len(us_fr) < 2 or len(cn_fr) < 2:
        return None
    a_fit, _b = _cc_pooled_decomp(cc_rows)
    fgm = _cc_frontier_grade_algo(cc_rows, load_eci_frontier(mtime=mtime, full_window=True))
    if fgm:
        a_fit = fgm['a_partial']
    a_partial = _pc_compute_payoff(
        a_fit, _cc_frontier_eci_slope(us_fr, datetime(2024, 1, 1)) or 15.0,
        _PC_PAYOFF_OPTIONS[payoff if payoff in _PC_PAYOFF_OPTIONS else _PC_DEFAULTS["pc_payoff"]])
    ch = _cc_cn_channels(cc_rows, cn_fr, a_partial)
    if ch is None:
        return None
    data = load_china_compute_sources(src_mtime)
    stock = {**data["stock"], **_cn_src_projection(data)["stock"]}

    def total(year):
        return sum(v[0] for v in stock[str(year)].values())
    (h0, h1), (f0, f1) = _CN_TK_EXP_HIST_YEARS, _CN_TK_EXP_FWD_YEARS
    return {"a_partial": a_partial, "ch": ch, "cn_fr": cn_fr,
            "us_obs": _cc_frontier_eci_slope(us_fr, _CC_CALIB_SINCE) or 15.0,
            "anchor": _cc_frontier_anchor(cn_fr),
            "exp_hist": float(np.log(total(h1) / total(h0)) / (h1 - h0)),
            "exp_fwd": float(np.log(total(f1) / total(f0)) / (f1 - f0))}


def _cn_tk_lift(ch, slope):
    """Per draw, what multiplies China's own research, distillation and the
    leak so the three carry the drawn `slope`'s gap to the measured one in
    proportion to their measured rates; compute, measured apart, takes none."""
    copied = ch["innovation"] + ch["diffusion"] + ch["distillation"]
    return np.maximum(1.0 + (np.asarray(slope, dtype=float) - ch["obs"]) / copied, 0.0)


def _cn_tk_levels(cal, n, seed, today, lag_days):
    """Each scenario's Chinese trained frontier today, ECI, and the frontier
    slope behind it: (level, slope, source). The scored frontier's blended
    anchor, uniform over its spread, carried from its date to today on China's
    measured slope plus China's internal lead before release (`lag_days`);
    `source` names the anchor's model. Its own generator from `seed`."""
    rng = np.random.default_rng(int(seed) + 7)
    obs = cal["ch"]["obs"]
    d, mid, half, name = cal["anchor"]
    level = (rng.uniform(mid - half, mid + half, n)
             + obs * ((today - d).days + lag_days) / 365.25)
    return level, np.full(n, obs), np.full(n, name)


def _cn_tk_automated_scale(day, parallel):
    """China's own-research multiple (vs the US's) once AI does all its
    research: AI labor and experiments both run on compute, so it is China's
    installed compute today over the US's, to the research inputs' power
    (`parallelization`). Its measured multiple (`software_scale`) also counts
    its smaller head count, which stops binding as AI takes the work over
    (`test_automation_moves_a_follower_to_its_automated_research_rate`)."""
    cn, us = _pc_cn_installed(day, None, 0.0), _pc_us_installed(day, 0.0)
    return float(np.clip(float(cn) / float(us), 1e-6, 1.0) ** parallel)


@st.cache_data(show_spinner=False, max_entries=8)
def _cn_tk_simulate(params, model_source_digest, software_scale, compute_rates, hist_compute,
                    experiment_rates, experiment_hist, coding_capability, coding_weights,
                    human_curve, follower, compute_path=None, experiment_path=None,
                    draw_rows=None, automated_scale=None):
    """`takeoff.simulate` for China as a follower, holding only what the
    section reads. The source digest invalidates it when the model changes."""
    n = len(software_scale)
    r = takeoff.simulate(params, n=n, onset_years=np.full(n, np.inf),
                         software_scale=software_scale, compute_rates=compute_rates,
                         historical_compute_rate=hist_compute,
                         experiment_rates=experiment_rates,
                         historical_experiment_rate=experiment_hist,
                         coding_capability=coding_capability, coding_weights=coding_weights,
                         human_curve=human_curve, follower=follower,
                         compute_path=compute_path, experiment_path=experiment_path,
                         draw_rows=draw_rows, automated_scale=automated_scale)
    wp = r["workflow_progress"]
    return {"coding_at": r["coding_at"], "events": r["events"],
            "today_hours": r["outcomes"]["Today"],
            "workflow_progress": {k: wp[k] for k in ("years", "capability_log",
                                                     "software_realized_log", "follow_eci")},
            "jump_times": r["jump_times"], "jump_sizes": r["jump_sizes"]}


# The China settings' accepted ranges, shared by the sidebar inputs and
# `_cn_tk_settings`: the Pacing tab reads them without drawing those inputs,
# so a value off a shared URL must be checked here too.
_CN_TK_RANGES = {"tk_cn_distill": (0.0, 300.0),
                 "tk_cn_leak": (0.0, 300.0), "tk_cn_theft": (0.0, 100.0),
                 "tk_cn_jump_leak": (0.0, 100.0), "tk_cn_jump_lag": (0.0, 36.0)}


def _cn_tk_settings():
    """The section's settings from session state: defaults where unset, and
    where a value is malformed or outside `_CN_TK_RANGES`, held to it."""
    def ss(key):
        value = st.session_state.get(key, _TK_DEFAULTS[key])
        if key in _CN_TK_RANGES:
            lo, hi = _CN_TK_RANGES[key]
            try:
                value = float(value)
            except (TypeError, ValueError):
                return _TK_DEFAULTS[key]
            return min(max(value, lo), hi) if np.isfinite(value) else _TK_DEFAULTS[key]
        return value
    compute = ss("tk_cn_compute")
    return {"compute": compute if compute in _CN_TK_COMPUTE_OPTIONS
            else _TK_DEFAULTS["tk_cn_compute"],
            "distill": float(ss("tk_cn_distill")) / 100,
            "leak": float(ss("tk_cn_leak")) / 100,
            "theft": float(ss("tk_cn_theft")) / 100,
            "jump_leak": float(ss("tk_cn_jump_leak")) / 100,
            "jump_lag": float(ss("tk_cn_jump_lag")) / 12}


def _cn_tk_leak(cal, hist_compute):
    """Share of US algorithmic progress that reaches China, and the US
    algorithmic ECI a year it was measured against: China's measured
    diffusion over the US frontier's own algorithmic climb on the same window
    (its slope since `_CC_CALIB_SINCE` less compute's share at the catch-up's
    payoff, `hist_compute` the US compute growth behind it, log a year). One
    definition, so the Takeoff and Pacing tabs leak alike."""
    us_algo = max(cal["us_obs"] - cal["a_partial"] * float(hist_compute) / np.log(10), 1e-6)
    return min(cal["ch"]["diffusion"] / us_algo, 1.0), us_algo


# Section 5's two sides: each a hue, the measured lines thin, the projection
# bold, the release line lighter than the trained one it trails.
_CN_TK_US = _TK_US
_CN_TK_CN = _TK_CN


def _cn_tk_quarters(start=datetime(2024, 1, 1), end=datetime(2030, 12, 31)):
    """Quarter ends from `start` through `end`."""
    out, y, q = [], start.year, 0
    while True:
        m = 3 * (q + 1)
        t = datetime(y, m, 31 if m in (3, 12) else 30)
        if t > end:
            return out
        if t >= start:
            out.append(t)
        y, q = (y + 1, 0) if q == 3 else (y, q + 1)


def _cn_tk_step_level(fr, t):
    """A step frontier's level at `t`: its best (date, score) on or before."""
    return max((sc for d, sc in fr if d <= t), default=np.nan)


def _cn_tk_pace(cn, eci, today):
    """ECI each side gained in the year to each quarter end, 2024–2030.
    Measured to today off the step frontiers (US trained, `eci['trained']`;
    US releases; China's releases, its trained frontier less a fixed lag).
    Projected after, per scenario: its path less the year-earlier level, the
    measured frontier where that falls before today. {'quarters', 'past',
    'us_rel', 'us', 'cn' (measured, nan once projected), 'us_q', 'cn_q'
    (10/50/90 quantiles, nan before today)}."""
    yr = timedelta(days=365)
    qs = _cn_tk_quarters()
    years = cn["years"]
    # Epoch's full history, so the first 2024 quarters have a year before them.
    full = load_eci_frontier(mtime=_eci_mtime(), full_window=True)
    us_rel = [(d, sc) for d, sc, _n in _cc_country_frontier(full, 'United States of America')]
    cn_rel = [(d, sc) for d, sc, _n in _cc_country_frontier(full, 'China')]
    us_tr = sorted(us_rel + [(m['date'], m['eci_score']) for m in eci.get("trained", [])])

    def gain(fr, t):
        return _cn_tk_step_level(fr, t) - _cn_tk_step_level(fr, t - yr)

    def at(paths, t):
        y = (t - today).days / 365.25
        return np.array([np.interp(y, years, p) for p in paths])

    def proj(paths, fr, t):
        prior = t - yr
        base = at(paths, prior) if prior > today else _cn_tk_step_level(fr, prior)
        return np.quantile(at(paths, t) - base, [.1, .5, .9])
    nan3 = np.full(3, np.nan)
    out = {"quarters": qs, "us": [], "us_rel": [], "cn": [], "us_q": [], "cn_q": []}
    for t in qs:
        past = t <= today
        out["us"].append(gain(us_tr, t) if past else np.nan)
        out["us_rel"].append(gain(us_rel, t) if past else np.nan)
        out["cn"].append(gain(cn_rel, t) if past else np.nan)
        live = not past and (t - today).days / 365.25 <= years[-1]
        out["us_q"].append(proj(cn["us_paths"], us_tr, t) if live else nan3)
        out["cn_q"].append(proj(cn["paths"], cn_rel, t) if live else nan3)
    for k in ("us_q", "cn_q"):
        out[k] = np.array(out[k]).T
    return out


def _cn_tk_source_rows(cn, today, horizon_year):
    """The source table: per source, the median scenario's ECI gained from it
    by the end of each of `_CN_TK_TABLE_YEARS` up to `horizon_year`, and the
    median total gain (medians do not add up)."""
    years = cn["years"]
    cols = []
    for year in _CN_TK_TABLE_YEARS:
        t = (datetime(year, 12, 31) - today).days / 365.25
        if year <= horizon_year and 0 < t <= years[-1]:
            cols.append((f"By end-{year}", min(int(np.searchsorted(years, t)), len(years) - 1)))
    rows = []
    for name, values in cn["sources"].items():
        if name in ("US software stolen", "Weights stolen") and not np.any(values > 1e-9):
            continue
        if name == "Early trend floor" and all(
                abs(np.median(values[:, k])) < 0.05 for _l, k in cols):
            continue
        rows.append({"Source of China's ECI gain": name,
                     **{label: f"{np.median(values[:, k]):+.1f}" for label, k in cols}})
    rows.append({"Source of China's ECI gain": "Total (median)",
                 **{label: f"{np.median(cn['paths'][:, k] - cn['level']):+.1f}"
                    for label, k in cols}})
    return rows


def _cn_tk_start_rows(cn, eci, today):
    """The *Where each side starts* table: per side, its best released model,
    the trained level the takeoff model starts from today, how one becomes
    the other, and the pace it climbs at. Every number is the live one.

    Returns `(rows, notes)`: each row's *How* is one clause, and `notes` holds
    `(row label, full derivation)` pairs for a footnote under the table."""
    cal = cn["cal"]
    us_rel = eci["frontier"][-1]
    trained = eci.get("trained") or []
    last_tr = trained[-1] if trained else None
    internal = {r['model'] for r in _metr_on_eci() + _oeci_internal_on_eci()
                if r['kind'] == 'internal'}
    # Both of `_tk_start_draws`' candidates, and how often the internal one wins.
    _share = float(np.mean(_tk_start_draws(eci['ppy'], 20_000, 0, today)[1]))
    us_anchor = _cc_frontier_anchor(_cc_country_frontier(
        load_eci_frontier(mtime=_eci_mtime()), 'United States of America'))
    release_how = (f"the release frontier's anchor ({us_anchor[1]:.1f} ± {us_anchor[2]:.1f}, "
                   f"led by {us_anchor[3]}) plus {_ship_lag('us'):.0f} days of climb, the "
                   "US's trained-to-release lag (the Release Lag tab's measured frontier "
                   "lead)")
    _us_internal = bool(last_tr and last_tr['name'] in internal)
    us_how = (f"Per scenario, the higher of the internal model {last_tr['name']} "
              f"({last_tr['date']:%b %d}), projected onto Epoch's scale from its lab's own index "
              f"({last_tr['eci_score']:.1f}), carried to today at the pace, and "
              f"{release_how}; the internal model sets it in {100 * _share:.0f}% of scenarios"
              if _us_internal else
              release_how[0].upper() + release_how[1:])
    us_lvl = np.quantile(eci.get("now_draws", eci["now"]), [.1, .5, .9])
    lvl = np.quantile(cn["level"], [.1, .5, .9])
    d, mid, half, name = cal["anchor"]
    cn_how = (f"The scored frontier's anchor ({mid:.1f} ± {half:.1f}, led by {name}), "
              f"carried to today on China's slope plus the {_ship_lag('cn'):.0f} days "
              "its models are available internally before release")
    sl = np.quantile(cn["slope"], [.1, .5, .9])
    # Like with like: each side's releases since the window opened, and the
    # smoothed climb at its latest release, beside the pace the model uses.
    def recent(fr):
        try:
            return float(_metr_local_slope([r[0] for r in fr], [r[1] for r in fr],
                                           [fr[-1][0]])[0][0])
        except Exception:
            return None
    full = load_eci_frontier(mtime=_eci_mtime(), full_window=True)
    us_fr = _cc_country_frontier(full, 'United States of America')
    us_now_rel, cn_now_rel = recent(us_fr), recent(_cc_country_frontier(full, 'China'))
    fmt = lambda v: f"{v:.1f}" if v is not None else "—"
    gap_how = (f"The trained gap is wider: Anthropic's best trained model leads its "
               f"releases by a median {_rl_median(_rl_leads('own', 'Anthropic')):.0f} days (Fable "
               f"5.2 shipped {_rl_model_days('Model 3 Early')} days after it "
               "finished as Model 3 Early), while China's "
               f"labs ship within {_ship_lag('cn'):.0f} days")
    notes = [("United States", us_how), ("China", cn_how), ("Gap", gap_how)]
    return [
        {"": "United States",
         "Best released": f"{us_rel['eci_score']:.1f}, {us_rel.get('name', '')} "
                          f"({us_rel['date']:%b %d})",
         "Where the model starts (trained, today)":
             f"{eci['now']:.1f} ({us_lvl[0]:.1f}–{us_lvl[2]:.1f})",
         "How": ("The higher of the internal model and the latest release plus the US lag"
                 if _us_internal else "The latest release plus the US's release lag"),
         "Pace (ECI/yr)": f"Model: {eci['ppy']:g}, the trained frontier's smoothed climb "
                          f"(internal models included). Releases: {cal['us_obs']:.1f} since "
                          f"{_CC_CALIB_SINCE:%b %Y}, {fmt(us_now_rel)} smoothed now"},
        {"": "China",
         "Best released": f"{cal['cn_fr'][-1][1]:.1f}, {cal['cn_fr'][-1][2]} "
                          f"({cal['cn_fr'][-1][0]:%b %d})",
         "Where the model starts (trained, today)":
             f"{lvl[1]:.1f} ({lvl[0]:.1f}–{lvl[2]:.1f}), measured models only",
         "How": "The scored frontier's anchor carried to today, plus the internal lead",
         "Pace (ECI/yr)": f"Model: {sl[1]:.1f}, releases since {_CC_CALIB_SINCE:%b %Y} "
                          f"{cal['ch']['innovation']:.1f} of it China's own research. "
                          f"Releases: {cal['ch']['obs']:.1f} since {_CC_CALIB_SINCE:%b %Y}, "
                          f"{fmt(cn_now_rel)} smoothed now"},
        {"": "Gap",
         "Best released": f"{us_rel['eci_score'] - cal['cn_fr'][-1][1]:.1f} points",
         "Where the model starts (trained, today)": f"{eci['now'] - lvl[1]:.1f} points",
         "How": "The trained gap is wider than the released one",
         "Pace (ECI/yr)": f"Releases, like for like: {cal['us_obs'] - cal['ch']['obs']:+.1f} "
                          "for the US since the window opened"
                          + (f", {us_now_rel - cn_now_rel:+.1f} now" if us_now_rel is not None
                             and cn_now_rel is not None else "")
                          + f". The models' starting paces differ by {eci['ppy'] - sl[1]:+.1f}, "
                            "mostly the US's internal models"},
    ], notes
