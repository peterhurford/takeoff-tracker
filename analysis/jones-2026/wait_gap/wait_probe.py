"""A 3-month wait from Jan 2027 (paired, interpolated delay to ultraintelligence) and an
indefinite wait, at each value of one Takeoff setting."""
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
from tracker.models.takeoff import _TK_ULTRA_ECI
t27 = rt.yrs_from_today((2027, 1, 1))
def go(pol, **s):
    rt.POLICY.clear(); rt.POLICY.update(pol); st.cache_data.clear()
    r, _ = rt.tn.scenario(rt.today, **s)
    res = r["result"]; y = np.asarray(res["workflow_progress"]["years"])
    return dict(y=y, rate=np.asarray(res["workflow_progress"]["rate_quantiles"], float)[:, 1],
                e=np.asarray(r["eci"]["paths"], float), rsi=np.asarray(res["events"]["RSI"], float))
def cross(o):
    e, y = o["e"], o["y"]; hit = e >= _TK_ULTRA_ECI
    k = hit.argmax(1); out = np.full(len(e), np.inf)
    for r in np.flatnonzero(hit.any(1)):
        j = k[r]
        if j == 0: out[r] = y[0]; continue
        e0, e1 = e[r, j-1], e[r, j]
        out[r] = y[j-1] + (y[j]-y[j-1]) * (_TK_ULTRA_ECI - e0) / max(e1 - e0, 1e-9)
    return out
# Usage: python wait_probe.py <repo> <session-state key, e.g. tk_scale_dependent> <value> ...
KEY = sys.argv[2]
for g in [float(x) for x in sys.argv[3:]]:
    s = {KEY: g}
    b, w = go({}, **s), go({"deploy_lag": (t27, 3.0, None)}, **s)
    inf = go({"deploy_lag": (t27, 600.0, None)}, **s); ci = cross(inf)
    cb, cw = cross(b), cross(w)
    print(f"W3 {KEY}={g}: paired wait3 delay {12*np.median((cw-cb)[np.isfinite(cw)&np.isfinite(cb)]):.2f} mo", flush=True)
    print(f"INF {KEY}={g}: ultra median {np.median(cross(b)):.2f}y no policy, {np.median(ci):.2f}y under an indefinite wait from Jan 2027; reached by 2031 {np.mean(np.isfinite(ci)):.0%}", flush=True)
    continue
    y = b["y"]; i = np.searchsorted(y, t27 + 1); j = np.searchsorted(y, t27 + .75)
    loss = 1 - w["rate"][i] / b["rate"][i]; behind = np.median(b["e"][:, i] - b["e"][:, j])
    cb, cw = cross(b), cross(w)
    q = lambda a, p: np.percentile(a[np.isfinite(a)], p) if np.isfinite(a).any() else np.inf
    print(f"ROW g={g}: ultra median {np.median(cb):.2f}y (10th {q(cb,10):.2f}, 90th {np.percentile(cb,90):.2f}), "
          f"RSI {np.median(b['rsi']):.2f}y | wait3 delays ultra {12*(np.median(cw)-np.median(cb)):.2f} mo (medians), paired median {12*np.median((cw-cb)[np.isfinite(cw)&np.isfinite(cb)]):.2f} mo | "
          f"12 mo in: rate lost {loss:.0%}, {behind:.1f} ECI behind, {100*loss/behind:.1f}%/pt", flush=True)
