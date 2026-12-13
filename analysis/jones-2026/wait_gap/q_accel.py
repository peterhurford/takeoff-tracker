"""Does the pace respond to the AI in use (Peter's point) or to time? Reduced form: ln y = a E_use - b E + c t,
y the software pace (total less compute's 3.3 ECI/yr), E the frontier ECI. With E_use = E lagged L, ln y is linear
in E (slope a - b, plus a's lag term) and in t. Fits ln y on (t), (E), (E, t) on the trained US frontier, Epoch's
public US frontier and AECI, quarterly kernel-smoothed pace; then the same fit on the model's own deployed paths.
Usage: python q_accel.py <repo> [model run .pkl]"""
import sys, os, pickle, csv, datetime as dt, numpy as np, logging, warnings
REPO = os.path.abspath(sys.argv[1]); os.chdir(REPO); sys.path.insert(0, REPO)
os.environ["_VP_TESTING"] = "1"; logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
from tracker import run_state; run_state.begin()
from tracker.models import rsi_evidence as rv
from tracker.dates import _today
today = _today(); COMPUTE = 3.3
def level(d, v, at):  # kernel local-linear level, same weights as the slope
    t = np.array([(x - at).days/365.25 for x in d]); w = np.exp(-.5*(t/.5)**2); X = np.c_[np.ones_like(t), t]
    return np.linalg.solve(X.T @ (w[:, None]*X), X.T @ (w*np.asarray(v)))[0]
def fits(t, E, y, label):
    ly = np.log(y); n = len(t); out = {}
    for name, X in (("time", np.c_[np.ones(n), t]), ("ECI", np.c_[np.ones(n), E]), ("ECI+time", np.c_[np.ones(n), E, t]),
                    ("time2", np.c_[np.ones(n), t, t**2])):
        c, *_ = np.linalg.lstsq(X, ly, rcond=None); r = ly - X @ c
        out[name] = (c, 1 - r.var()/ly.var())
    c = out["ECI+time"][0]
    print(f"{label:30s} n={n:2d} R2 time {out['time'][1]:.2f} | ECI {out['ECI'][1]:.2f} | ECI+time {out['ECI+time'][1]:.2f}"
          f" (per point {c[1]:+.4f}, per year {c[2]:+.2f}) | time+time^2 {out['time2'][1]:.2f}")
    return out
def series(d, v, start, label):
    qs = [start]
    while qs[-1] + dt.timedelta(days=91) <= d[-1]: qs.append(qs[-1] + dt.timedelta(days=91))
    s = np.array([x[0] for x in rv._metr_local_slope(d, v, qs)]); E = np.array([level(d, v, q) for q in qs])
    t = np.array([(q - qs[0]).days/365.25 for q in qs]); y = np.maximum(s - COMPUTE, .5)
    print(f"{label}: pace by quarter from {qs[0]:%b %Y}: " + " ".join(f"{x:.0f}" for x in s))
    fits(t, E, y, label)
    k = qs.index(min(qs, key=lambda q: abs((q - dt.datetime(2025, 7, 1)).days)))
    fits(t[k:], E[k:], y[k:], label + ", from mid-2025")
    return t, E, y
P_ = lambda x: dt.datetime.strptime(x[:10], "%Y-%m-%d")
d, v = rv._metr_pace_series(); d = [dt.datetime(x.year, x.month, x.day) for x in d]
series(d, v, dt.datetime(2023, 7, 1), "trained US frontier")
rows = sorted((P_(r["Release date"]), float(r["ECI Score"])) for r in csv.DictReader(open("epoch_capabilities_index.csv"))
              if r["Release date"] and r["ECI Score"] and "United States" in r["Country"])
fr, best = [], -1e9
for a, b in rows:
    if b >= best: fr.append((a, b)); best = b
series([a for a, _ in fr], [b for _, b in fr], dt.datetime(2023, 7, 1), "Epoch public US")
ar = sorted((P_(r["date"]), .76*float(r["aeci"])) for r in csv.DictReader(l for l in open("anthropic_aeci.csv") if not l.startswith("#")) if r["kind"] == "frontier")
series([a for a, _ in ar], [b for _, b in ar], dt.datetime(2024, 1, 1), "AECI (x0.76)")
p = sys.argv[2] if len(sys.argv) > 2 else "analysis/jones-2026/runs/frozen/def_base.pkl"
o = pickle.load(open(p, "rb")); y, P = o["years"], o["paths"]
qs = np.arange(0, 2.01, .25); per = []
for path in P:
    E = np.interp(qs, y, path); pace = np.gradient(E, qs); sw = np.maximum(pace - COMPUTE, .5)
    X = np.c_[np.ones_like(qs), E, qs]; c, *_ = np.linalg.lstsq(X, np.log(sw), rcond=None); per.append(c[1:])
per = np.array(per)
print(f"model's deployed paths, first 2 years, ln(software pace) on ECI + time: per point median {np.median(per[:,0]):+.4f}"
      f" (25-75% {np.percentile(per[:,0],25):+.4f} to {np.percentile(per[:,0],75):+.4f}), per year {np.median(per[:,1]):+.2f}")
