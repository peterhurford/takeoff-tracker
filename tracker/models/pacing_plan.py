"""Pacing computations that run Takeoff: the US under a plan and China on its own takeoff."""

from datetime import timedelta

import numpy as np

from tracker.dates import _pc_add_months
from tracker.stats import _seeded_rng
from tracker.models.china_sources import _cn_src_compute_ratio
from tracker.models.datacenters import _CC_CN_COMPUTE_HI, _CC_CN_COMPUTE_LO
from tracker.models.china import (
    _cc_cn_crossing_sim, _CC_DIFF_ABSORB_YRS, _cc_frontier_level_sd, _cc_release_gap_days,
)
from tracker.models.takeoff import _tk_cut_start, _tk_seed
from tracker.models.pacing import (
    _pc_ai_rule, _pc_ban_rule, _pc_cap_rule, _pc_cn_on_grid, _pc_cross_years, _pc_lag_rule,
    _pc_cut_equivalent, _pc_cut_schedule, _PC_DEFAULTS, _pc_first_phase_mo, _pc_loading,
    _pc_pace_plan, _pc_paced_clock, _pc_slow_args, _pc_tk_read, _pc_yrs_after,
)
from tracker.models.takeoff_china import _CN_TK_COMPUTE_OPTIONS, _cn_tk_rows, _cn_tk_settings
from tracker.models.takeoff_runs import _cn_tk_run, _tk_run_cut, _tk_run_cut_seeded, _tk_run_seeded


def _pc_takeoff_us(today, cut=None, years=None, review=None, limit=None, cap=None,
                   lag=None):
    """The Takeoff tab's run, as the Pacing tab reads it (with `cut`,
    `review`, `limit`, `cap` or `lag`, under that R&D compute cut, ban on
    runaway RSI, limit on AI in AI R&D, capability cap or deployment lag,
    `_tk_run_cut_seeded`, stopped `years` out; then 'run' is the run itself,
    for China to follow): {'day', 'years',
    'paths' (draws x months, ECI of the trained US frontier from `day`),
    'ppy', 'coder', 'rsi' (each draw's ECI at its automated-coding and RSI
    dates, NaN if never), 'when' (each milestone's date per draw, years from
    `day`, the very dates Takeoff's cards take medians of)}, or None when Takeoff cannot run. Seeded, so it
    neither depends on nor shifts this tab's draws."""
    day = today.replace(hour=0, minute=0, second=0, microsecond=0)
    slowed = (cut is not None or review is not None or limit is not None or cap is not None
              or lag is not None)
    run = (_tk_run_cut_seeded(day, cut, years, review, limit, cap, lag) if slowed
           else _tk_run_seeded(day))
    if not isinstance(run, dict) or "error" in run:
        return None
    return _pc_tk_read(run, day, slowed)


def _pc_plan_when(today, shift=0, horizon=None):
    """Per Takeoff scenario, the years from Takeoff's day at which the US
    reaches each milestone under the plan moved `shift` months later (inf:
    not inside the run), {milestone: (draws,)}, with the plan's first phase
    start under 'start'; None without a Takeoff run. Moving `today` moves
    every phase date alike, so the plan keeps its shape. The slowed run is
    the panel's own at shift 0 and a run of its own otherwise, under
    Takeoff's seed, so each scenario is the same draw at every shift; the
    plan's pace then runs that scenario's date through `_pc_paced_clock`."""
    free = _pc_takeoff_us(today)
    if free is None:
        return None
    at = _pc_add_months(today, shift)
    day = free['day']
    args = _pc_slow_args(free, _pc_cut_schedule(at, day), _pc_ban_rule(at),
                         _pc_ai_rule(at), horizon, _pc_cap_rule(at), _pc_lag_rule(at))
    if args is None:
        tk = free
    elif not shift:
        tk = _pc_takeoff_us(today, *args)
    else:
        with _seeded_rng(_tk_seed()):
            tk = _pc_tk_read(_tk_run_cut(_tk_run_seeded(day), *args), day, True)

    def yrs(d):
        return max((d - day).days, 0) / 365.25
    start = _pc_add_months(at, _pc_first_phase_mo())
    pace, wins = _pc_pace_plan(at)
    wins = [(yrs(a), yrs(b), p) for a, b, p in wins]
    out = {"start": start}
    # The clock on a weekly grid past the run's end: a date is reached where
    # the paced clock first passes it.
    u = np.linspace(0.0, float(tk['years'][-1]) + 1.0, int(52 * (tk['years'][-1] + 1)) + 1)
    clock = _pc_paced_clock(u, yrs(start), pace, wins)
    for name, w in tk['when'].items():
        w = np.nan_to_num(np.asarray(w, float), nan=np.inf, posinf=np.inf)
        if pace < 1 or wins:
            k = np.searchsorted(clock, w, side="left")
            w = np.where(k >= len(u), np.inf, u[np.minimum(k, len(u) - 1)])
        out[name] = w
    return out


def _pc_cn_takeoff_paths(today, tk, *, n_s, draw, t_day, cn_ship, anchor_eci, cn_fr,
                         a_partial, payoff, horizon_yrs, us_path_cn, clock=None,
                         teacher_cap=None, dist=None, sec=None, sec_dist=False,
                         sec_leak=False, leak=(np.inf, 1.0), leak_absorb=_CC_DIFF_ABSORB_YRS,
                         vend=None,
                         theft_soft=None, theft_weights=None, band=None, comp_slow=None,
                         comp_dead=None, supply=None, mix=None, anchor_d=None,
                         comp_shadow=None, level_sd=0.0, ramp=0.5, **_unused):
    """The pause panel's China, from China's takeoff (`_cn_tk_run`) under the
    panel's levers: (crossing years, grid, paths, the paths with the US
    unpaced and no lever, channels), as `_cc_cn_crossing_sim` returns them.
    Lever times are years from China's anchor on its release clock, as the
    sim reads them; the takeoff runs on Takeoff's draws (`tk`), and sample i
    takes China's row `draw[i]`, the twin of the US scenario it follows
    (`tk['run']`, set under an R&D compute cut, is the US run it follows then;
    the no-lever paths stay on the uncut one).

    Mapped: the paced US (`clock`) moves the teacher and the leak; `teacher_cap`
    the release freeze; `dist` (time, share kept) and `sec` (defenses, on
    distillation with `sec_dist`, on US software with `sec_leak`) scale
    distillation and the leak (`leak` = (time cut, share kept), by the month an
    idea left the US), as does `vend`, a vendor cutoff's share kept by that month;
    `theft_soft` / `theft_weights` as in the sim; the
    training band, `comp_slow`, `comp_dead` and `supply` = (domestic OOM/yr,
    cut share by year) bend China's training compute, `mix` its installed
    compute for experiments. AI's speed-up is the model's own."""
    n_tk = len(_cn_tk_rows(len(tk["paths"])))      # China's twins, in sample order
    years = tk["years"]
    ta = years + t_day + cn_ship                  # each month on the levers' clock
    pc = {"payoff": payoff, "absorb": max(float(leak_absorb), 1.0 / 12.0),
          "horizon": max(horizon_yrs - t_day - cn_ship, 0.0) + 0.25}
    if clock is not None:
        pc["clock"] = clock
    if teacher_cap is not None:
        pc["teacher_cap"] = np.asarray(teacher_cap, dtype=float)[:n_tk]
    keep = np.ones(len(years))
    if dist is not None:
        keep = np.where(ta >= dist[0], dist[1], 1.0)
    if sec is not None and sec_dist:
        keep = keep * np.array([sec(x) for x in ta])
    if dist is not None or (sec is not None and sec_dist):
        pc["distill_scale"] = keep
    soft = np.where(ta >= leak[0], leak[1], 1.0)
    if sec is not None and sec_leak:
        soft = soft * np.array([sec(x) for x in ta])
    if vend is not None:
        soft = soft * vend(ta)
    if np.any(soft != 1.0):
        pc["leak_scale"] = soft
    if theft_soft is not None:
        t0, x, comp_gap, realloc = theft_soft[:4]
        sched = theft_soft[5] if len(theft_soft) > 5 else (lambda t: 1.0)
        pc["theft"] = float(x)
        pc["theft_scale"] = np.where(ta >= t0, [sched(v) for v in ta], 0.0)
        k = float(sched(t0))
        pc["theft_jump"] = (max(t0 - t_day - cn_ship, 0.0), float(x) * k, float(comp_gap),
                            k * float(realloc))
    if theft_weights is not None:
        pc["weight_theft"] = (max(theft_weights[0] - t_day - cn_ship, 0.0),
                              bool(theft_weights[1]))
    if band is not None:
        pc["band"] = tuple(float(v) for v in band)

    def per_draw(v):
        v = np.asarray(v, dtype=float)
        return v[:n_tk] if v.ndim else np.full(n_tk, float(v))
    cut = (supply[0] * np.array([supply[1](x) for x in ta]) if supply is not None
           else np.zeros(len(years)))
    bent = comp_slow is not None or comp_dead is not None or np.any(cut > 0)

    def rate(yrs, oom):
        g = np.broadcast_to(np.asarray(oom, dtype=float)[:, None], (n_tk, len(yrs))).copy()
        if comp_slow is not None:
            after = (per_draw(comp_slow[1]) / a_partial)[:, None]
            if len(comp_slow) > 2:      # plus a share of the draw's own pace
                after = after + per_draw(comp_slow[2])[:, None] * g
            g = np.where(ta[None, :] >= comp_slow[0], after, g)
        g = g - cut[None, :]
        if comp_dead is not None:
            g = np.where((ta[None, :] >= comp_dead[0]) & (ta[None, :] < per_draw(comp_dead[1])[:, None]),
                         0.0, g)
        return np.maximum(g, 0.0)
    if bent:
        pc["compute_rate"] = rate
    if mix is not None and anchor_d is not None:
        ratio = _cn_src_compute_ratio(today, anchor_d, mix, 1.0)
        offset = np.log(np.maximum([ratio(v) for v in ta], 1e-12))
        if np.any(np.abs(offset) > 1e-12):
            pc["experiment_offset"] = offset
    free = _cn_tk_run(today)
    # With no lever moved, the paced run is the free one (Takeoff's own,
    # usually cached already): skip rerunning it to a shorter horizon.
    levers = set(pc) - {"payoff", "absorb", "horizon"}
    default_band = _CN_TK_COMPUTE_OPTIONS[_cn_tk_settings()["compute"]]
    if pc.get("band") is not None and tuple(pc["band"]) == tuple(default_band):
        levers.discard("band")
    if not levers and payoff == _PC_DEFAULTS["pc_payoff"] \
            and abs(pc["absorb"] - _CC_DIFF_ABSORB_YRS) < 1e-9 and tk.get("run") is None:
        cn = free
    else:
        cn = _cn_tk_run(today, run=tk.get("run"), pacing=pc)
    if cn is None or free is None:
        return None
    domestic = None
    if comp_shadow is not None:
        lo, hi = pc.get("band") or _CN_TK_COMPUTE_OPTIONS[_cn_tk_settings()["compute"]]
        r = rate(years, cn["inputs"]["compute_rates"] / np.log(10)) if bent else \
            np.broadcast_to((cn["inputs"]["compute_rates"] / np.log(10))[:, None],
                            (n_tk, len(years)))
        dom = np.minimum(r, comp_shadow[0] / a_partial)
        if comp_shadow[1] is not None:
            dom = np.where((ta[None, :] >= comp_shadow[1][0])
                           & (ta[None, :] < per_draw(comp_shadow[1][1])[:, None]), 0.0, dom)
        total, part = np.cumsum(r, axis=1), np.cumsum(dom, axis=1)
        domestic = (years, np.divide(part, total, out=np.ones_like(total), where=total > 1e-12))
    steps = int(round(horizon_yrs * 12))
    grid = np.arange(steps + 1) / 12.0
    offset = np.random.normal(0.0, level_sd, n_s) if level_sd > 0 else None
    traj, chan = _pc_cn_on_grid(cn, draw, grid, t_day, cn_ship, anchor_eci, offset, ramp,
                                domestic)
    traj_free, _ = _pc_cn_on_grid(free, draw, grid, t_day, cn_ship, anchor_eci, offset, ramp)
    if theft_weights is None:
        chan.pop("theft")
    # A crossing can only happen from today on: before it China's path is its
    # level today run back, and with stolen weights above the US's it would
    # otherwise "cross" on dates that already passed.
    k0 = min(int(np.searchsorted(grid, t_day - 1e-9)), len(grid) - 1)
    crossed = _pc_cross_years(traj[:, k0:], grid[k0:] - grid[k0],
                              us_path_cn(grid)[0][:, k0:]) + grid[k0]
    return crossed, grid, traj, traj_free, chan


def _pc_us_takeoff_runs(today, review, limit, horizon, cap, lag=None):
    """(tk, tk_free, eq, slowed): the Takeoff run the pause panel's US follows, under the
    plan's compute changes, RSI ban, AI R&D limit and capability cap when it has any
    (`slowed`); the run with none; and the pacing plan nearest them
    (`_pc_cut_equivalent`), None when there is none to fit."""
    tk = tk_free = _pc_takeoff_us(today)
    sched = _pc_cut_schedule(today, tk['day']) if tk is not None else None
    slow = (_pc_slow_args(tk_free, sched, review, limit, horizon, cap, lag)
            if tk is not None else None)
    if slow is None:
        return tk, tk_free, None, False
    c0 = min(([_tk_cut_start(sched)] if sched else [])
             + [r[0] for r in slow[2:] if r])
    tk = _pc_takeoff_us(today, *slow)
    return tk, tk_free, _pc_cut_equivalent(tk_free, tk, c0), True


def _pc_china_paths(today, horizon, *, us, level_s, teacher_s, anchor_d, anchor_eci,
                    cn_half, cn_fr, cr, cc, lv, cuts, theft_soft, theft_wt, diff_flow, sec, leak,
                    us_anchor_cn, g_dom_ref, pure, cn_draw=None, vend=None):
    """China's sampled ECI paths under the levers: (years, grid, paths, paths with the US
    unpaced and every lever off, channels, the sim's settings, whether China's own takeoff
    ran). Beside each US scenario China runs its own takeoff (`_pc_cn_takeoff_paths`, sample
    i on China's row `cn_draw[i]`);
    without a Takeoff run the channel sim (`_cc_cn_crossing_sim`) stands in, its no-lever
    run from the same draws, so at defaults that line is the projection."""
    n_s, tk = us.n_s, us.tk
    kw = dict(us_anchor=us_anchor_cn, us_rate=us.us_rate_s, us_pause_level=level_s,
              a_partial=cr.a_partial, g_lo=cc.g_lo,
              g_hi=cc.g_hi, algo_lo=cr.a_lo, algo_mid=cr.a_mid,
              algo_hi=cr.a_hi, pace_lo=cr.pace_lo, pace_hi=cr.pace_hi,
              n=n_s, comp_dead=cc.comp_dead,
              comp_slow=cc.comp_slow,
              t_dist_stop=(_pc_yrs_after(cuts.d_dist, anchor_d)
                           if lv.stop_dist else None),
              dist_keep=lv.dist_keep if lv.stop_dist else 0.0,
              dist_teacher=teacher_s if lv.withhold else None,
              us_path=us.path_cn, speedup=None,
              speedup_follow=(0.0, 0.0),
              speedup_scale=None, diff_flow=diff_flow,
              dist_sched=sec if cuts.sec_dist else None,
              theft_soft=theft_soft, theft_weights=theft_wt,
              comp_cut=(lambda t: cr.a_partial * g_dom_ref * cc.sup(t)),
              level_sd=_cc_frontier_level_sd(cn_fr), anchor_spread=cn_half,
              level_ramp_yrs=(_cc_release_gap_days(
                  cn_fr, since=today - timedelta(days=730)) or 47.5) / 365.25,
              **({'pure_lo': pure[0], 'pure_hi': pure[1]} if pure else {}))
    if horizon is not None:
        # At least a year of grid, so a near-term horizon still draws.
        kw['horizon_yrs'] = max((horizon - anchor_d).days / 365.25, 1.0)
    _pc_loading(1)
    if tk is not None:
        pace, pace_wins, t_pause_s, t_day = us.pace, us.pace_wins, us.t_pause_s, us.t_day
        out = _pc_cn_takeoff_paths(
            today, tk, n_s=n_s, draw=cn_draw,
            t_day=t_day, cn_ship=us.cn_ship,
            anchor_eci=anchor_eci, cn_fr=cn_fr, a_partial=cr.a_partial,
            payoff=lv.payoff_label, horizon_yrs=kw.get('horizon_yrs', 12.0),
            us_path_cn=us.path_cn,
            clock=(None if pace >= 1 and not pace_wins else
                   (lambda u: _pc_paced_clock(
                       u + t_day, float(t_pause_s[0]) if pace_wins
                       else t_pause_s[:u.shape[0], None], pace, pace_wins) - t_day)),
            teacher_cap=teacher_s if lv.withhold else None,
            dist=((_pc_yrs_after(cuts.d_dist, anchor_d), lv.dist_keep)
                  if lv.stop_dist else None),
            sec=sec, sec_dist=cuts.sec_dist, sec_leak=cuts.sec_leak,
            leak=leak, leak_absorb=lv.leak_absorb, vend=vend,
            theft_soft=theft_soft, theft_weights=theft_wt,
            band=(cc.g_lo, cc.g_hi), comp_slow=cc.comp_slow, comp_dead=cc.comp_dead,
            supply=(g_dom_ref, cc.sup), mix=cc.mix, anchor_d=anchor_d,
            comp_shadow=cc.comp_shadow, level_sd=kw['level_sd'],
            ramp=kw['level_ramp_yrs'])
        years, grid_yrs, traj, traj_free, chan = out
        return years, grid_yrs, traj, traj_free, chan, kw, True
    chan = {}
    rng0 = np.random.get_state()
    years, grid_yrs, traj = _cc_cn_crossing_sim(
        anchor_eci, level_s, inno_lo=cr.inno[0], inno_hi=cr.inno[1],
        channels=chan, comp_shadow=cc.comp_shadow, **kw)
    rng1 = np.random.get_state()
    np.random.set_state(rng0)
    # With no Takeoff run there is no leak path to follow: diffusion runs at its own pace.
    _, _, traj_free = _cc_cn_crossing_sim(
        anchor_eci, level_s, inno_lo=cr.inno[0], inno_hi=cr.inno[1],
        **{**kw, 'us_path': us.path_free_cn,
           'g_lo': _CC_CN_COMPUTE_LO, 'g_hi': _CC_CN_COMPUTE_HI,
           'comp_dead': None, 'comp_slow': None, 't_pause': None,
           't_dist_stop': None, 'dist_teacher': None,
           'speedup_scale': None, 'comp_cut': None, 'diff_flow': lambda t: 1.0,
           'dist_sched': None, 'theft_soft': None, 'theft_weights': None})
    np.random.set_state(rng1)
    return years, grid_yrs, traj, traj_free, chan, kw, False
