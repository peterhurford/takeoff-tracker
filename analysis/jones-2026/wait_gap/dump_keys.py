"""Print the shapes of what one Takeoff run returns. Usage: python dump_keys.py <repo>."""
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026"))
import run_takeoff as rt
import numpy as np, streamlit as st
st.cache_data.clear()
r, _ = rt.tn.scenario(rt.today)
def walk(d, pre=""):
    for k, v in d.items():
        if isinstance(v, dict): walk(v, pre + k + ".")
        else: print(pre + k, type(v).__name__, (np.shape(v) if isinstance(v, np.ndarray) else (len(v) if isinstance(v,(list,tuple)) else v)))
walk(r)
