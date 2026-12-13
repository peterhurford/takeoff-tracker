"""Observed pace acceleration (d ln pace / dt) on the trained US frontier, Epoch's public US frontier and Anthropic's
AECI, against my model's at the start (app-default base run). Usage: python accel_test.py <repo> [run .pkl]"""
import sys, os, pickle, datetime as dt, numpy as np, logging, warnings
REPO = os.path.abspath(sys.argv[1]); os.chdir(REPO); sys.path.insert(0, REPO)
os.environ["_VP_TESTING"] = "1"; logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
from tracker import run_state; run_state.begin()
from tracker.models import rsi_evidence as rv
from tracker.dates import _today
today = _today()
at = [dt.datetime(y, m, 1) for y, m in ((2024, 7), (2025, 1), (2025, 7), (2026, 1), (2026, 7))] + [None]
def report(name, d, v):
    d = list(d); v = list(v); pts = [a or d[-1] for a in at]
    s = [x[0] for x in rv._metr_local_slope(d, v, pts)]
    yrs = np.array([(p - pts[0]).days/365.25 for p in pts]); k = yrs >= (dt.datetime(2025, 1, 1) - pts[0]).days/365.25
    g = np.polyfit(yrs[k], np.log(np.maximum(s, .1))[k], 1)[0]
    print(f"{name:34s} pace " + " ".join(f"{x:5.1f}" for x in s) + f" | d ln pace/dt 2025-latest {g:5.2f}/yr")
print(f"{'':34s} at   2024-07 2025-01 2025-07 2026-01 2026-07 latest")
report("trained US frontier (model's own)", *rv._metr_pace_series())
import csv
P_ = lambda x: dt.datetime.strptime(x[:10], "%Y-%m-%d")
rows = sorted((P_(r["Release date"]), float(r["ECI Score"])) for r in csv.DictReader(open("epoch_capabilities_index.csv"))
              if r["Release date"] and r["ECI Score"] and "United States" in r["Country"])
fr, best = [], -1e9
for d, v in rows:
    if v >= best: fr.append((d, v)); best = v
report("Epoch public US frontier", [d for d, _ in fr], [v for _, v in fr])
ar = sorted((P_(r["date"]), 0.76*float(r["aeci"])) for r in csv.DictReader(l for l in open("anthropic_aeci.csv") if not l.startswith("#")) if r["kind"] == "frontier")
report("Anthropic AECI (x0.76 for ECI pts)", [d for d, _ in ar], [v for _, v in ar])
p = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "analysis/jones-2026/runs/frozen/def_base.pkl")
o = pickle.load(open(p, "rb")); y, P = o["years"], o["paths"]
pace = np.gradient(P, y, axis=1); med = np.median(pace, 0)
for lo, hi in ((0, .5), (0, 1), (.5, 1.5)):
    k = (y >= lo) & (y <= hi); g = np.median([np.polyfit(y[k], np.log(np.maximum(r[k], .1)), 1)[0] for r in pace])
    print(f"model, years {lo}-{hi} from today: median pace {np.median(med[k]):5.1f} ECI/yr, median per-scenario d ln pace/dt {g:5.2f}/yr")
# Two-period identity (reduced form, same input term I in both): accel = I - b y + a y (a ~ 0 in 2024-25), so
# a y_now = accel_now - accel_2024-25 + b (y_now - y_2024-25); with AI frozen today accel = accel_2024-25 - b (y_now - y_then),
# and the pace settles where I = b y: y_then + accel_then / b.
S = {"trained US frontier": (19.8, 17.6, 16.6, 26.3, 0.25), "Epoch public US": (18.9, 17.3, 16.0, 17.5, 0.02), "AECI (ECI pts)": (12.3, 13.2, 13.8, 20.7, 0.27)}
print("\nseries               b      implied a/pt  frozen accel today  frozen level (x today)  a/(b-a)")
for n, (p1, p2, p3, pn, an) in S.items():
    at = np.log(p3/p1)
    for b in (0.053, 0.07, 0.086):
        a = (an - at + b*(pn - p2))/pn
        print(f"{n:20s} {b:.3f} {a:9.3f} {at - b*(pn - p2):14.2f} {(p2 + at/b)/pn:18.2f} {a/(b-a):16.2f}")
