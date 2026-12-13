"""A 3-month wait with coding automation pinned to its inherited date vs capability-only (onset at +inf). Usage: python coding_calendar.py <repo>."""
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
from tracker.models.takeoff import _TK_ULTRA_ECI
t27 = rt.yrs_from_today((2027, 1, 1))
MODE = ["calendar"]
_orig = rt._real
def hook(*a, **k):
    if k.get("follower") is None and MODE[0] == "capability" and k.get("onset_years") is not None:
        k["onset_years"] = np.full_like(np.asarray(k["onset_years"], float), np.inf)
    return _orig(*a, **k)
rt._real = hook
def go(pol):
    rt.POLICY.clear(); rt.POLICY.update(pol); st.cache_data.clear()
    r, _ = rt.tn.scenario(rt.today)
    res = r["result"]; y = np.asarray(res["workflow_progress"]["years"])
    return dict(y=y, rate=np.asarray(res["workflow_progress"]["rate_quantiles"], float)[:, 1],
                e=np.asarray(r["eci"]["paths"], float), coding=np.asarray(res["coding_at"], float),
                rsi=np.asarray(res["events"]["RSI"], float))
def cross(o):
    hit = o["e"] >= _TK_ULTRA_ECI
    return np.where(hit.any(1), o["y"][hit.argmax(1)], np.inf)
for mode in ("capability",):
    MODE[0] = mode
    b, w = go({}), go({"deploy_lag": (t27, 3.0, None)})
    y = b["y"]; i = np.searchsorted(y, t27 + 1); j = np.searchsorted(y, t27 + .75)
    loss = 1 - w["rate"][i] / b["rate"][i]; behind = np.median(b["e"][:, i] - b["e"][:, j])
    cb, cw = cross(b), cross(w)
    print(f"ROW {mode}: coding median {np.median(b['coding']):.2f}y -> wait {np.median(w['coding']):.2f}y | "
          f"RSI {np.median(b['rsi']):.2f} -> {np.median(w['rsi']):.2f} | ultra {np.median(cb):.2f}y, wait3 delays it "
          f"{12*(np.median(cw)-np.median(cb)):.1f} mo (medians), reached by 2031 {np.mean(np.isfinite(cb)):.0%} | 12 mo in: rate lost {loss:.0%}, {100*loss/behind:.1f}%/pt", flush=True)
