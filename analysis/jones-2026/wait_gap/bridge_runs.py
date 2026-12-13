"""Save each scenario's monthly pace, its factors and its ECI path for the Jones bridge.
Usage: python bridge_runs.py <repo> <outdir> <policy>... [--set key=value ...]
Policies: base, wait1, wait3, waitinf (from Jan 2027). Writes <outdir>/<tag>_<policy>.npz."""
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
out_dir = sys.argv[2]; args = sys.argv[3:]
sets = dict(a.split("=", 1) for a in args if "=" in a)
pols = [a for a in args if "=" not in a]
sets = {k: float(v) for k, v in sets.items()}
tag = "_".join(f"{k}{v:g}" for k, v in sets.items()) or "default"
t27 = rt.yrs_from_today((2027, 1, 1))
LAST = {}
_orig = rt._real
def keep(*a, **k):
    out = _orig(*a, **k)
    if k.get("follower") is None:
        wp = out["workflow_progress"]
        LAST.update(pace=np.array(wp["pace"]), validated=np.array(wp["validated_log"]),
                    **{"f_" + key: np.array(v) for key, v in wp["pace_factors"].items()})
    return out
rt._real = keep
SPEC = {"base": {}, "wait1": {"deploy_lag": (t27, 1.0, None)},
        "wait3": {"deploy_lag": (t27, 3.0, None)}, "waitinf": {"deploy_lag": (t27, 600.0, None)}}
os.makedirs(out_dir, exist_ok=True)
for p in pols:
    rt.POLICY.clear(); rt.POLICY.update(SPEC[p]); st.cache_data.clear(); LAST.clear()
    r, _ = rt.tn.scenario(rt.today, **sets)
    res = r["result"]; wp = res["workflow_progress"]
    np.savez_compressed(os.path.join(out_dir, f"{tag}_{p}.npz"), years=np.asarray(wp["years"]),
        eci=np.asarray(r["eci"]["paths"], float), model=np.asarray(r["eci"]["model"], float),
        cap=np.asarray(wp["capability_log"]), real=np.asarray(wp["software_realized_log"]),
        clog=np.asarray(wp["compute_log"]), rsi=np.asarray(res["events"]["RSI"], float),
        beta=np.asarray(res["draws"]["difficulty"]), ceil=np.asarray(res["draws"]["ceiling_oom"]),
        rho=np.asarray(res["draws"]["substitution"]),
        w_sw=res["eci_rates"]["software"], w_c=res["eci_rates"]["compute"], t27=t27, **LAST)
    print("saved", tag, p, flush=True)
