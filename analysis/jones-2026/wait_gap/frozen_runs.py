"""My model at app defaults vs frozen-AI pace pinned at 0.46: base, wait3, waitinf, freeze, aban.
Usage: python frozen_runs.py <repo> def|f46|f4663 (writes runs/frozen/, gitignored); frozen_sum.py <repo> reports."""
import sys, os, pickle, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
REPO = os.path.abspath(sys.argv.pop(1))
sys.path.insert(0, REPO + "/analysis/jones-2026")
import run_takeoff as rt
out_dir = os.path.join(REPO, "analysis/jones-2026/runs/frozen"); os.makedirs(out_dir, exist_ok=True)
t27 = rt.yrs_from_today((2027, 1, 1))
pols = {"base": {}, "wait3": {"deploy_lag": (t27, 3.0, None)}, "waitinf": {"deploy_lag": (t27, 600.0, None)},
        "freeze": {"compute_freeze": (t27, None)}, "aban": {"ai_limit": (t27, 0.0, None)}}
variant = sys.argv[1]
sets = {"def": {}, "f46": {"tk_frozen_pace_low": 0.46, "tk_frozen_pace_high": 0.46},
        "f4663": {"tk_frozen_pace_low": 0.46, "tk_frozen_pace_high": 0.63}}[variant]
for name, pol in pols.items():
    o = rt.run(f"tmp_{variant}_{name}", pol, **sets)
    pickle.dump(o, open(f"{out_dir}/{variant}_{name}.pkl", "wb"))
    os.remove(os.path.join(rt._HERE, "runs", f"run_tmp_{variant}_{name}.pkl"))
