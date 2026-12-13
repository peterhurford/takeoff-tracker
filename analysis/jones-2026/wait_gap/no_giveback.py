"""Does difficulty give-back keep the tracker's wait cheap? A wait run pays the no-wait run's
difficulty, step for step, from the wait's start, or keeps `keep` of the give-back. Needs the
numpy-loop hook in `no_giveback.patch` applied (`git apply`; never on master).
Usage: python no_giveback.py <repo> [keep=0,0.5] [key=value ...]"""
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
tk = rt.takeoff_model
tk.COMPILED = False
from tracker.models.takeoff import _TK_ULTRA_ECI
args = dict(a.split("=", 1) for a in sys.argv[2:]); KEEP = [float(x) for x in args.pop("keep", "0").split(",")]
sets = {k: float(v) for k, v in args.items()}
t27 = rt.yrs_from_today((2027, 1, 1))
POL = {"base": {}, "wait3": {"deploy_lag": (t27, 3.0, None)}, "waitinf": {"deploy_lag": (t27, 600.0, None)}}
def go(pol, mode=None):
    if mode == "record":
        tk._GB["calls"] = []
    tk._GB.update(mode=mode, k=-1, **{"from": t27})
    rt.POLICY.clear(); rt.POLICY.update(POL[pol]); st.cache_data.clear()
    r, _ = rt.tn.scenario(rt.today, **sets)
    tk._GB.update(mode=None)
    return np.asarray(r["eci"]["paths"], float), np.asarray(r["result"]["workflow_progress"]["years"])
def cross(e, y):
    out = np.full(len(e), np.inf)
    for i in range(len(e)):
        k = np.flatnonzero(e[i] >= _TK_ULTRA_ECI)
        if len(k):
            j = k[0]; out[i] = y[j] if j == 0 else y[j-1] + (y[j]-y[j-1]) * (_TK_ULTRA_ECI - e[i, j-1]) / max(e[i, j] - e[i, j-1], 1e-9)
    return out
def delay(a, b, y):
    ca, cb = cross(a, y), cross(b, y); ok = np.isfinite(ca) & np.isfinite(cb)
    return 12 * np.median((ca - cb)[ok])
base, y = go("base", "record")
same, _ = go("base", "enforce")
print("check 1, base paying its own difficulty: max ECI difference", float(np.nanmax(np.abs(same - base))), flush=True)
for w in ("wait3", "waitinf"):
    own, _ = go(w, "record")
    base, _ = go("base", "record")
    for keep in KEEP:
        tk._GB["keep"] = keep
        nogb, _ = go(w, "enforce")
        print(f"RESULT {sets} {w}: delay with full give-back {delay(own, base, y):.2f} mo, keeping {keep:.0%} of it {delay(nogb, base, y):.2f} mo", flush=True)
    tk._GB["keep"] = 0.0
