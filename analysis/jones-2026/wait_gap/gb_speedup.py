"""Speed-up case of shared give-back: Pacing's *Reallocate compute* (half of training's compute moved to
experiments, total unchanged) from Jan 2027 for two years, at give-back kept 1 / 0.4 / 0.2, sharing applied
both ways or only when behind (GB_SIDED=1 with the numpy loop). Also a 3-month wait for scale.
Usage: [GB_SIDED=1] python gb_speedup.py <repo>   (cpu-slots --slots 2)"""
import sys, os
sys.path.insert(0, os.path.join(os.path.abspath(sys.argv[1]), "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
rt.takeoff_model.COMPILED = False
from tracker.models.takeoff import _TK_ULTRA_ECI, _tk_cut_path
from tracker.models.pacing import _PC_REALLOC_EXP
tn = rt.tn
t27 = rt.yrs_from_today((2027, 1, 1))
def cross(r):
    y = np.asarray(r["result"]["workflow_progress"]["years"]); e = np.asarray(r["eci"]["paths"], float)
    out = np.full(len(e), np.inf)
    for i, row in enumerate(e):
        k = np.flatnonzero(row >= _TK_ULTRA_ECI)
        if len(k):
            j = k[0]; out[i] = y[j] if j == 0 else y[j-1] + (y[j]-y[j-1]) * (_TK_ULTRA_ECI - row[j-1]) / max(row[j]-row[j-1], 1e-9)
    return out
def go(policy, kept):
    rt.POLICY.clear(); rt.POLICY.update(policy); st.cache_data.clear()
    return tn.scenario(rt.today, tk_giveback_kept=kept)[0]
base = go({}, 0.4); wp = base["result"]["workflow_progress"]; cb = cross(base)
years = float(wp["years"][-1])
realloc = {"compute_cut": _tk_cut_path(((t27, t27 + 2, (0.5, _PC_REALLOC_EXP / 100, 1.0)),), years)}
wait3 = {"deploy_lag": (t27, 3.0, None)}
sided = os.environ.get("GB_SIDED") == "1"
for name, pol in (("realloc", realloc), ("wait3", wait3)):
    for kept in (1.0, 0.4, 0.2):
        ref = {"giveback_ref": (t27, wp["years"], wp["difficulty_stock"])} if kept < 1 else {}
        r = go(dict(pol, **ref), min(kept, 0.4)); c = cross(r); ok = np.isfinite(c) & np.isfinite(cb)
        st_own = np.asarray(r["result"]["workflow_progress"]["difficulty_stock"]); k = np.searchsorted(wp["years"], t27 + 2)
        ahead = np.mean(st_own[:, k] > wp["difficulty_stock"][:, k] + 1e-9)
        e29 = rt.yrs_from_today((2029, 1, 1))
        print(f"RESULT sided={sided} {name} kept {kept:g}: median shift {12*np.median((c-cb)[ok]):+.2f} mo, "
              f"P(by end-2028) {np.mean(c < e29):.0%} (base {np.mean(cb < e29):.0%}), stock ahead of no-policy at +2y in {ahead:.0%}", flush=True)
