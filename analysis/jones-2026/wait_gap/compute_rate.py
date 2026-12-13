"""Projected frontier compute growth (each draw's compute_rates) against the historical rate today's pace split
assumes, breakthroughs off. Usage: python compute_rate.py <repo>"""
import sys, os, numpy as np
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis/jones-2026"))
import run_takeoff as rt, streamlit as st
CAP = {}
_o = rt._real
def keep(*a, **k):
    if k.get("follower") is None:
        CAP.update({kk: (np.asarray(v) if v is not None else None) for kk, v in k.items() if kk in ("compute_rates", "historical_compute_rate", "compute_path")})
    return _o(*a, **k)
rt._real = keep
rt.POLICY.clear(); st.cache_data.clear()
r, _ = rt.tn.scenario(rt.today, tk_jump_share=0.0)
res = r["result"]
print("simulate kwargs captured:", {k: (None if v is None else (v.shape, np.round(np.nanmedian(v), 3) if v.dtype != object else '')) for k, v in CAP.items()})
print("hist_compute in result:", res.get("hist_compute"))
wp = res["workflow_progress"]; y = np.asarray(wp["years"]); c = np.asarray(wp["compute_log"], float)
for t in (0.5, 1, 2):
    k = np.searchsorted(y, t); print(f"frontier compute log growth per yr over first {t}y: median {np.median(c[:, k]/y[k]):.3f}")
