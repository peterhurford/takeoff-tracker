"""Shared give-back through the app path: for each give-back config (all 1; the default draws), the no-policy run (headline, China's
catch-up) and paired ultraintelligence delays of a 3-month wait, an indefinite wait, a compute freeze and
abandoning AI from Jan 2027, each run given the no-policy run's difficulty stock (`giveback_ref`).
Usage: python gb_draws_menu.py <repo>   (cpu-slots --slots 2)"""
import sys, os
sys.path.insert(0, os.path.join(os.path.abspath(sys.argv[1]), "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st, datetime as dt
from tracker.models.takeoff import _TK_ULTRA_ECI
tn = rt.tn
t27 = rt.yrs_from_today((2027, 1, 1)); e28 = rt.yrs_from_today((2029, 1, 1))
POL = {"wait3": {"deploy_lag": (t27, 3.0, None)}, "waitinf": {"deploy_lag": (t27, 600.0, None)},
       "freeze": {"compute_freeze": (t27, None)}, "aban": {"ai_limit": (t27, 0.0, None)}}
def cross(r):
    y = np.asarray(r["result"]["workflow_progress"]["years"]); e = np.asarray(r["eci"]["paths"], float)
    out = np.full(len(e), np.inf)
    for i, row in enumerate(e):
        k = np.flatnonzero(row >= _TK_ULTRA_ECI)
        if len(k):
            j = k[0]; out[i] = y[j] if j == 0 else y[j-1] + (y[j]-y[j-1]) * (_TK_ULTRA_ECI - row[j-1]) / max(row[j]-row[j-1], 1e-9)
    return out
CONF = {"all kept (1)": dict(tk_giveback_kept=1.0, tk_giveback_kept_b=1.0, tk_giveback_kept_c=1.0),
        "drawn 1/0.4/0.2 at 50/30/20%": {}}
def go(policy, conf):
    rt.POLICY.clear(); rt.POLICY.update(policy); st.cache_data.clear()
    return tn.scenario(rt.today, **CONF[conf])
date = lambda x: (rt.today + dt.timedelta(days=365.25 * x)).strftime("%b %Y") if np.isfinite(x) else "never"
for kept in CONF:
    run, cn = go({}, kept)
    s = tn.stats(run, cn, rt.today); cb = cross(run)
    print(f"kept {kept}: ultra {date(np.median(cb))}, P(by end-2028) {np.mean(cb < e28):.0%}, stats ultra {s.get('ultra')}, s3 {s.get('s3')}, China catch by 2031 {s.get('cn_catch_2031')}%", flush=True)
    wp = run["result"]["workflow_progress"]
    ref = (t27, wp["years"], wp["difficulty_stock"]) if "difficulty_stock" in wp else None
    for name, pol in POL.items():
        r, c = go(dict(pol, **({"giveback_ref": ref} if ref else {})), kept)
        cp = cross(r); d = 12 * (np.where(np.isfinite(cp), cp, 99) - cb)
        sp = tn.stats(r, c, rt.today)
        share6 = np.mean(d[np.isfinite(cb)] >= 6)
        print(f"   {name:8s} paired median delay {np.median(d[np.isfinite(cb)]):5.1f} mo (>= 6 mo in {share6:.0%}) | median {date(np.median(cp))} | P(by end-2028) {np.mean(cp < e28):.0%} | China catch by 2031 {sp.get('cn_catch_2031')}%", flush=True)
