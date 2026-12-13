"""Research rate lost 6 and 12 months into a 3-month wait, per ECI point the model in use trails, per setting case. Usage: python per_point.py <repo>."""
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
t27 = rt.yrs_from_today((2027, 1, 1))
def go(pol, **s):
    rt.POLICY.clear(); rt.POLICY.update(pol); st.cache_data.clear()
    r, _ = rt.tn.scenario(rt.today, **s)
    res = r["result"]; y = np.asarray(res["workflow_progress"]["years"])
    sw = np.asarray(res["workflow_progress"]["rate_quantiles"], float)[:, 1]
    return y, sw, np.asarray(r["eci"]["paths"], float)
import numpy as _np
SCALE = [1.0]
_orig_real = rt._real
def _scaled(*a, **k):
    hc = k.get("human_curve")
    if hc is not None and k.get("follower") is None and SCALE[0] != 1.0:
        k["human_curve"] = (_np.asarray(hc[0]) * SCALE[0],) + tuple(hc[1:])
    return _orig_real(*a, **k)
rt._real = _scaled
for tag, s, sc in [("transfer 30", {"tk_transfer": 30.0}, 1.0), ("transfer 100", {"tk_transfer": 100.0}, 1.0)]:
    SCALE[0] = sc
    y, sb, eb = go({}, **s); _, sw, ew = go({"deploy_lag": (t27, 3.0, None)}, **s)
    for dt in (0.5, 1.0):
        i = np.searchsorted(y, t27 + dt); k = np.searchsorted(y, t27 + dt - 1/12); j = np.searchsorted(y, t27 + dt - .25)
        loss = 1 - sw[i] / sb[i]
        behind = np.median(eb[:, i] - eb[:, j])
        print(f"ROW {tag} t27+{dt}: research rate lost {loss:.0%}, model in use {behind:.1f} ECI behind, {loss/behind*100:.1f}%/pt, {loss/0.25:.0%} per year of lag", flush=True)
