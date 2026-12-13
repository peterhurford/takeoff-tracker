"""Per-scenario crossings for meta-uncertainty packages: one app-path config (session keys) at each
give-back kept, its no-policy run and the paired 3-month wait, indefinite wait and compute freeze from
Jan 2027. Draws are paired across configs (same seed), so a package mixing configs per scenario is
exact. Writes runs/meta/<tag>.npz (gitignored). Usage: python meta_grid.py <repo> <tag> kept=1,0.4
[tk_key=value ...]   (cpu-slots --slots 2)"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.abspath(sys.argv[1]), "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
from tracker.models.takeoff import _TK_ULTRA_ECI
tn = rt.tn
tag = sys.argv[2]; args = dict(a.split("=", 1) for a in sys.argv[3:])
KEPT = [float(x) for x in args.pop("kept", "1").split(",")]
sets = {k: float(v) for k, v in args.items()}
t27 = rt.yrs_from_today((2027, 1, 1))
POL = {"wait3": {"deploy_lag": (t27, 3.0, None)}, "waitinf": {"deploy_lag": (t27, 600.0, None)},
       "freeze": {"compute_freeze": (t27, None)}}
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
    return tn.scenario(rt.today, tk_giveback_kept=kept, **sets)[0]
out = {}
t0 = time.time()
# Below 1 keeps the stock for the policy runs; the no-policy run itself is the same.
base = go({}, min(KEPT + [0.999])); res = base["result"]; wp = res["workflow_progress"]
out["base"] = cross(base); out["years"] = np.asarray(wp["years"]); out["paths"] = np.asarray(base["eci"]["paths"], float)
out["now"] = float(base["eci"]["now"])
for k, v in res.get("draws", {}).items():
    a = np.asarray(v)
    if a.shape[:1] == out["base"].shape and a.ndim == 1: out["draw_" + k] = a
print(f"{tag} base done {time.time()-t0:.0f}s; draws saved: {[k for k in out if k.startswith('draw_')]}", flush=True)
for kept in KEPT:
    ref = (t27, wp["years"], wp["difficulty_stock"]) if kept < 1 else None
    for name, pol in POL.items():
        r = go(dict(pol, **({"giveback_ref": ref} if ref else {})), kept)
        out[f"{name}_k{kept:g}"] = cross(r)
        print(f"{tag} {name} kept {kept:g} done {time.time()-t0:.0f}s", flush=True)
np.savez(os.path.join(rt._HERE, "runs", "meta", f"{tag}.npz"), **out)
