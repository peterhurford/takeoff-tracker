"""Run Peter's takeoff model at app defaults and under Anthropic-paper-style policies;
report ECI-threshold stats comparable to Jones et al. (2026)."""
import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))

import os, sys, json, datetime as dt, pickle
REPO = _REPO
os.chdir(REPO)
sys.path.insert(0, REPO)
os.environ.pop("_VP_SAMPLES", None)
os.environ["_VP_TESTING"] = "1"
import logging, warnings
import streamlit as st
logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
import numpy as np
import takeoff_model
from tracker import run_state
from tracker.dates import _today
from tracker.models import takeoff_numbers as tn

run_state.begin()
today = _today()
_real = takeoff_model.simulate
POLICY = {}

def patched(*a, **k):
    if k.get("follower") is None:
        for key, v in POLICY.items():
            k[key] = v
    return _real(*a, **k)

takeoff_model.simulate = patched
tn.takeoff.simulate = patched  # same module object, belt and braces

def yrs_from_today(d):
    return (dt.datetime(*d) - today).total_seconds() / (365.25 * 86400)

def run(name, policy=None, **settings):
    POLICY.clear(); POLICY.update(policy or {})
    st.cache_data.clear()
    r, cn = tn.scenario(today, **settings)
    eci = r["eci"]; res = r["result"]
    years = np.asarray(res["workflow_progress"]["years"], float)
    paths = np.asarray(eci["paths"], float)
    out = {"years": years, "paths": paths, "now": float(eci["now"]), "ppy": float(eci["ppy"]),
           "rsi": np.asarray(res["events"]["RSI"], float),
           "draws": {k: np.asarray(v) for k, v in res["draws"].items()
                     if np.ndim(v) == 1 and len(np.asarray(v)) == len(paths)},
           "params": {k: v for k, v in res["params"].items() if np.isscalar(v)}}
    _os.makedirs(_os.path.join(_HERE,"runs"), exist_ok=True)
    with open(_os.path.join(_HERE,"runs",f"run_{name}.pkl"), "wb") as f:
        pickle.dump(out, f)
    print(name, "done", paths.shape, "now", out["now"], "ppy", out["ppy"], flush=True)
    return out

if __name__ == "__main__":
    which = sys.argv[1:] or ["base"]
    t27 = yrs_from_today((2027, 1, 1))
    specs = {
        "base": ({}, {}),
        "freeze": ({"compute_freeze": (t27, None)}, {}),
        "wait1": ({"deploy_lag": (t27, 1.0, None)}, {}),
        "wait2": ({"deploy_lag": (t27, 2.0, None)}, {}),
        "wait3": ({"deploy_lag": (t27, 3.0, None)}, {}),
        "freeze_wait3": ({"compute_freeze": (t27, None), "deploy_lag": (t27, 3.0, None)}, {}),
        "nojumps": ({}, {"tk_jump_share": 0.0}),
        "waitinf": ({"deploy_lag": (t27, 600.0, None)}, {}),
        "aban": ({"ai_limit": (t27, 0.0, None)}, {}),
        "wait12": ({"deploy_lag": (t27, 12.0, None)}, {}),
        "base_nt": ({}, {"tk_rsi_trend_weight": 0.0}),
        "wait3_nt": ({"deploy_lag": (t27, 3.0, None)}, {"tk_rsi_trend_weight": 0.0}),
        "freeze_nt": ({"compute_freeze": (t27, None)}, {"tk_rsi_trend_weight": 0.0}),
    }
    for w in which:
        pol, sets = specs[w]
        run(w, pol, **sets)
