"""Start-up overshoot: deployed ECI pace by quarter (and 4/8-month windows) for the drawn path (floored, faded)
and the model's own path, breakthroughs off. Usage: python startup.py <repo> [key=value ...]"""
import sys, os, numpy as np
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis/jones-2026"))
import run_takeoff as rt, streamlit as st, takeoff_model as tm, datetime as dt
if os.environ.get("FIX", "1") == "0":
    tm._fast_shipped = lambda p: 0.0  # the old full-backlog fast deploy
sets = {k: float(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
if os.environ.get("JUMPS", "0") == "0":
    sets.setdefault("tk_jump_share", 0.0)
rt.POLICY.clear(); st.cache_data.clear()
r, _ = rt.tn.scenario(rt.today, **sets)
e = r["eci"]; y = np.asarray(r["result"]["workflow_progress"]["years"])
P, M = np.asarray(e["paths"], float), np.asarray(e["model"], float)
dev = np.asarray(e["now_draws"]) - e["now"]
def pace(X, w, t0s):
    return np.array([np.median((np.array([np.interp(t+w, y, x) for x in X]) - np.array([np.interp(t, y, x) for x in X]))/w) for t in t0s])
q = np.arange(0, 1.5, .25)
print(f"today ppy {e['ppy']:.1f}, now {e['now']:.1f}")
print("quarterly pace, drawn path :", np.round(pace(P, .25, q), 1))
print("quarterly pace, model own  :", np.round(pace(M, .25, q), 1))
print("floored lift (path-model) median at 0/.25/.5/.75/1/1.5:", np.round([np.median(P[:, np.searchsorted(y, t)] - M[:, np.searchsorted(y, t)]) for t in (0, .25, .5, .75, 1, 1.5)], 2))
print("share of draws floored at 0.25y:", np.mean(P[:, np.searchsorted(y, .25)] > M[:, np.searchsorted(y, .25)] + 0.05))
print("4-month windows, drawn:", np.round(pace(P, 1/3, np.arange(0, 1.5, 1/3)), 1))
print("8-month windows, drawn:", np.round(pace(P, 2/3, np.arange(0, 1.4, 2/3)), 1))
# first step in the model's own path (first new model) per draw
k = np.argmax(np.diff(M, axis=1) > 0.3, axis=1) + 1
print("first jump in model path: median at", np.round(np.median(y[k]), 2), "y, size", np.round(np.median(M[np.arange(len(M)), k] - M[np.arange(len(M)), k-1]), 1))
from tracker.models import rsi_evidence as rv
d0, v0 = rv._metr_pace_series(); T = rt.today; S = []
for p_ in P:
    keep = np.r_[True, np.diff(p_) > 0.05]
    ts = [T + dt.timedelta(days=365.25*t) for t in y[keep] if t > 0.01]
    S.append([x[0] for x in rv._metr_local_slope(list(d0) + ts, list(v0) + list(p_[keep][y[keep] > 0.01]),
                                                 [T + dt.timedelta(days=365.25*t) for t in (0, 1)])])
S = np.array(S); g = np.log(S[:, 1] / S[:, 0])
print(f"like-for-like slope today {np.median(S[:,0]):.1f}, +1y {np.median(S[:,1]):.1f}; first-year acceleration median {np.median(g):.2f} (25-75% {np.percentile(g,25):.2f} to {np.percentile(g,75):.2f})")
ur = np.asarray(e["ultra"], float); e28 = rt.yrs_from_today((2029, 1, 1))
print(f"ultra median {(T + dt.timedelta(days=365.25*np.median(ur))):%b %Y} ({np.median(ur):.2f}y from today), P(by end-2028) {np.mean(ur < e28):.0%}")
wp = r["result"]["workflow_progress"]; ra = r["result"]["eci_rates"]
sw = np.asarray(wp["software_realized_log"], float); cap = np.asarray(wp["capability_log"], float)
print("quarterly pace, software part:", np.round(pace(ra["software"] * sw, .25, q), 1), " compute part:", np.round(pace(ra["compute"] * (cap - sw), .25, q), 1))
print("monthly software-part pace, first 8 months:", np.round(pace(ra["software"] * sw, 1/12, np.arange(0, 8/12, 1/12)), 1))
np.savez_compressed(os.path.join(REPO, "analysis/jones-2026/runs/startup_last.npz"), y=y, P=P, M=M, sw=sw, cap=cap)
