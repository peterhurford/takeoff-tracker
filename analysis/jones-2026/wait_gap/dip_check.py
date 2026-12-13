"""Like-for-like early acceleration: the app's kernel slope (_metr_local_slope) on the trained US frontier's
history joined to each scenario's deployed ECI path (breakthroughs off run, accel_weight.py), read at today and
6/12/18 months on. Usage: python dip_check.py <repo>"""
import sys, os, pickle, numpy as np, datetime as dt, logging, warnings
REPO = os.path.abspath(sys.argv[1]); os.chdir(REPO); sys.path.insert(0, REPO)
os.environ["_VP_TESTING"] = "1"; logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
from tracker import run_state; run_state.begin()
from tracker.models import rsi_evidence as rv
from tracker.dates import _today
today = _today()
d, v = rv._metr_pace_series()
o = pickle.load(open("analysis/jones-2026/runs/accel_proto/nj_base.pkl", "rb")); y, P = o["years"], o["paths"]
print(f"history: {len(d)} models, last {d[-1]:%b %Y} at {v[-1]:.1f}; model now {o['now']:.1f}, paths[:,0] median {np.median(P[:,0]):.1f}")
sl_hist = [x[0] for x in rv._metr_local_slope(d, v, [today])][0]
reads = (0, .5, 1, 1.5); S = []
for p in P:
    keep = np.r_[True, np.diff(p) > 0.05]  # one point per deployed model
    ts = [today + dt.timedelta(days=365.25*t) for t in y[keep] if t > 0.01]
    vs = list(p[keep][y[keep] > 0.01])
    S.append([x[0] for x in rv._metr_local_slope(list(d) + ts, list(v) + vs, [today + dt.timedelta(days=365.25*t) for t in reads])])
S = np.array(S)
print(f"history-only slope today {sl_hist:.1f}")
print("joined slope at +0/+0.5/+1/+1.5y, median:", np.round(np.median(S, 0), 1))
for a, b in ((0, 1), (0, 2), (1, 3)):
    g = np.log(S[:, b] / S[:, a]) / (reads[b] - reads[a])
    print(f"accel {reads[a]}->{reads[b]}y: median {np.median(g):.2f}, 25-75% {np.percentile(g,25):.2f} to {np.percentile(g,75):.2f}")
q = np.array([[(np.interp(t+.25, y, p) - np.interp(t, y, p))/.25 for t in np.arange(0, 1.5, .25)] for p in P])
print("raw quarterly deployed pace, median:", np.round(np.median(q, 0), 1))
