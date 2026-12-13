"""First-year research-pace acceleration by r tercile, split by pace factor (log pace = resources + judgment -
difficulty; resources = compute + labor + ai), with the frozen share from r (accel_proto's fz). Each variant is
one app setting; also reports the ultraintelligence median and P(by end-2028).
Usage: python highr_accel.py <repo> name[:key=value,...] ...   (needs claude/accel-proto's _PROTO hooks)"""
import sys, os, numpy as np, datetime as dt
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis/jones-2026"))
import run_takeoff as rt, takeoff_model as tm
C = 3.17 * 1.045
RATIO, ACC_THEN = (17.6 - C) / (26.3 - C), -0.18 * 17.6 / (17.6 - C)
LAST = {}; _orig = rt._real
def keep(*a, **k):
    out = _orig(*a, **k)
    if k.get("follower") is None:
        wp = out["workflow_progress"]
        LAST.update(pace=np.array(wp["pace"], float), years=np.array(wp["years"], float),
                    beta=np.array(out["draws"]["difficulty"], float),
                    **{"f_" + q: np.array(v, float) for q, v in wp["pace_factors"].items()})
    return out
rt._real = keep
e28 = rt.yrs_from_today((2029, 1, 1))
def cross(o, thr=250.):
    y, P = o["years"], o["paths"]; out = np.full(len(P), np.inf)
    for i, p in enumerate(P):
        k = np.argmax(p >= thr)
        if p[k] >= thr: out[i] = y[k-1] + (thr-p[k-1])*(y[k]-y[k-1])/(p[k]-p[k-1]) if k else y[0]
    return out
FACT = ("compute", "labor", "ai", "judgment", "difficulty")
for spec in sys.argv[2:]:
    name, _, kv = spec.partition(":")
    sets = {k: float(v) for k, v in (x.split("=") for x in kv.split(",") if x)}
    tm._PROTO.clear(); tm._PROTO.update(accel_then=ACC_THEN, pace_ratio=RATIO)
    o = rt.run("tmp_highr", {}, **sets); os.remove(os.path.join(rt._HERE, "runs", "run_tmp_highr.pkl"))
    y = LAST["years"]; k = (y >= 0) & (y <= 1)
    sl = lambda M: np.polyfit(y[k], M[:, k].T, 1)[0]
    s = sl(np.log(np.maximum(LAST["pace"], 1e-9))); f = {q: sl(LAST["f_" + q]) for q in FACT}
    resid = s - (f["compute"] + f["labor"] + f["ai"] + f["judgment"] - f["difficulty"])
    r = 0.5 / LAST["beta"]; cb = cross(o)
    med = (rt.today + dt.timedelta(days=365.25*np.median(cb))).strftime("%b %Y")
    print(f"{name} {sets}: ultra {med}, P(by end-2028) {np.mean(cb < e28):.0%}, accel all {np.median(s):.2f}")
    for lo, hi in ((0, .7), (.7, 1.4), (1.4, 99)):
        m = (r >= lo) & (r < hi)
        g = lambda q: np.median((-1 if q == "difficulty" else 1) * f[q][m])
        inp = np.median((f["compute"] + f["labor"] - f["difficulty"])[m]); hlp = np.median((f["ai"] + f["judgment"])[m])
        print(f"   r {lo}-{hi}: accel {np.median(s[m]):5.2f} | medians: " + " ".join(f"{q} {g(q):+.2f}" for q in FACT)
              + f" | inputs-difficulty {inp:+.2f}, help (ai+judgment) {hlp:+.2f}", flush=True)
