"""The pace factors (compute, labor, AI, difficulty) along the median path, by half-year. Usage: python factors_along_path.py <repo>."""
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
st.cache_data.clear()
r, _ = rt.tn.scenario(rt.today)
wp = r["result"]["workflow_progress"]; fm = wp["factor_medians"]
print("FM", type(fm), (list(fm.keys()) if isinstance(fm, dict) else np.shape(fm)))
y = np.asarray(wp["years"]); e = np.median(np.asarray(r["eci"]["paths"], float), 0)
rq = np.asarray(wp["rate_quantiles"])[:, 1]
hq = np.asarray(wp["overall_human_quantiles"])[:, 1] if np.ndim(wp["overall_human_quantiles"])==2 else None
t27 = rt.yrs_from_today((2027,1,1))
for t in (0, t27, t27+.5, t27+1, t27+1.5):
    i = np.searchsorted(y, t)
    extra = {k: round(float(np.asarray(v)[i]), 3) for k, v in fm.items()} if isinstance(fm, dict) else {}
    print(f"T {t:.2f}y ECI {e[i]:.1f} rate {rq[i]:.2f} human share {hq[i] if hq is not None else 'na'} {extra}")
