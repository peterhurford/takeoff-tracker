"""Prototype I: weight scenarios by how close their early acceleration (breakthroughs off, same draws) comes to
the observed. Saves the breakthroughs-off base run's research pace and ECI paths, then reports weighted headline
and policy delays for windows of half a year and a year, on research pace (software terms, target 0.29) and on
ECI pace (target 0.25). Usage: python accel_weight.py <repo> run|report"""
import sys, os, pickle, numpy as np, datetime as dt
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis/jones-2026"))
import run_takeoff as rt, takeoff_model as tm
OUT = os.path.join(REPO, "analysis/jones-2026/runs/accel_proto")
C = 3.17 * 1.045
ACC_THEN, RATIO = -0.18 * 17.6 / (17.6 - C), (17.6 - C) / (26.3 - C)
if sys.argv[2] == "run":
    LAST = {}; _orig = rt._real
    def keep(*a, **k):
        out = _orig(*a, **k)
        if k.get("follower") is None:
            LAST.update(pace=np.array(out["workflow_progress"]["pace"], float), years=np.array(out["workflow_progress"]["years"], float))
        return out
    rt._real = keep
    tm._PROTO.clear(); tm._PROTO.update(accel_then=ACC_THEN, pace_ratio=RATIO)
    o = rt.run("tmp_w", {}, tk_jump_share=0.0); os.remove(os.path.join(rt._HERE, "runs", "run_tmp_w.pkl"))
    o.update(LAST); pickle.dump(o, open(os.path.join(OUT, "nj_base.pkl"), "wb")); sys.exit()
e28 = rt.yrs_from_today((2029, 1, 1))
def cross(o, thr=250.):
    y, P = o["years"], o["paths"]; out = np.full(len(P), np.inf)
    for i, p in enumerate(P):
        k = np.argmax(p >= thr)
        if p[k] >= thr: out[i] = y[k-1] + (thr-p[k-1])*(y[k]-y[k-1])/(p[k]-p[k-1]) if k else y[0]
    return out
def wq(x, w, q):
    i = np.argsort(x); c = np.cumsum(w[i]) / w.sum(); return x[i][np.searchsorted(c, q)]
date = lambda x: (rt.today + dt.timedelta(days=365.25*x)).strftime("%b %Y")
nj = pickle.load(open(os.path.join(OUT, "nj_base.pkl"), "rb"))
def slope_pace(win):
    y, P = nj["years"], nj["pace"]; k = (y >= 0) & (y <= win + 1e-9)
    return np.polyfit(y[k], np.log(np.maximum(P[:, k], 1e-9)).T, 1)[0]
def slope_eci(win):  # ECI pace from quarterly differences of the deployed path, then its log slope
    y, E = nj["years"], nj["paths"]; ts = np.arange(0, win + 1e-9, 0.25)
    pace = np.array([[(np.interp(t+.25, y, e) - np.interp(t, y, e))/.25 for t in ts] for e in E])
    return np.polyfit(ts + .125, np.log(np.maximum(pace, .1)).T, 1)[0]
b = pickle.load(open(os.path.join(OUT, "fz_base.pkl"), "rb")); cb = cross(b); r = 0.5 / b["beta"]; ok = np.isfinite(cb)
pols = {p: cross(pickle.load(open(os.path.join(OUT, f"fz_{p}.pkl"), "rb"))) for p in ("wait3", "waitinf", "freeze", "aban")}
print("Unweighted:", f"ultra {date(np.median(cb))}, P(by end-2028) {np.mean(cb < e28):.0%}")
for name, s, tgt in (("research pace, 1 yr", slope_pace(1), .29), ("research pace, 0.5 yr", slope_pace(.5), .29),
                     ("ECI pace, 1 yr", slope_eci(1), .25), ("ECI pace, 1.5 yr", slope_eci(1.5), .25)):
    for sd in (.3, .2):
        w = np.exp(-0.5 * ((s - tgt) / sd) ** 2); ess = w.sum()**2 / (w**2).sum()
        dl = " | ".join(f"{p} {wq(12*(np.where(np.isfinite(c),c,99)-cb)[ok], w[ok], .5):.1f}" for p, c in pols.items())
        print(f"{name:22s} median slope {np.median(s):5.2f} sd {sd}: ESS {ess:4.0f} | P(r>1.4) {w[r>1.4].sum()/w.sum():.0%} | ultra {date(wq(cb,w,.5))}, P(by end-2028) {w[cb<e28].sum()/w.sum():.0%} | {dl}", flush=True)
