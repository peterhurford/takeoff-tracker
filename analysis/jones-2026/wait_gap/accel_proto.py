"""Prototype: each scenario's frozen-AI share from its own difficulty (pace_ratio + accel_then / (beta x software
rate)) and its help per point (per-draw general_speedup) solved so its research pace accelerates at accel_now over
its first year. Needs the _PROTO hooks in takeoff_model.py (branch claude/accel-proto).
Usage: python accel_proto.py <repo> fit|policies   (runs/accel_proto/, gitignored)"""
import sys, os, pickle, numpy as np
REPO = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.join(REPO, "analysis/jones-2026"))
import run_takeoff as rt
import takeoff_model as tm
OUT = os.path.join(REPO, "analysis/jones-2026/runs/accel_proto"); os.makedirs(OUT, exist_ok=True)
# Software part of the trained US frontier's pace (compute adds 3.17 ECI per log x 1.045 = 3.3 a year):
# 14.3 in early 2025, 23.0 now; acceleration -0.18 x 17.6/14.3 then, 0.25 x 26.3/23.0 since 2025.
C = 3.17 * 1.045
ACC_THEN, ACC_NOW, RATIO, WIN = -0.18 * 17.6 / (17.6 - C), 0.25 * 26.3 / (26.3 - C), (17.6 - C) / (26.3 - C), 1.0
LAST = {}
_orig = rt._real
def keep(*a, **k):
    out = _orig(*a, **k)
    if k.get("follower") is None:
        wp = out["workflow_progress"]
        LAST.update(pace=np.array(wp["pace"], float), years=np.array(wp["years"], float),
                    beta=np.array(out["draws"]["difficulty"], float))
    return out
rt._real = keep
def slope():
    y, P = LAST["years"], LAST["pace"]; k = (y >= 0) & (y <= WIN)
    return np.polyfit(y[k], np.log(np.maximum(P[:, k], 1e-9)).T, 1)[0]
def run(name, pol=None, general=None, **sets):
    tm._PROTO.clear(); tm._PROTO.update(accel_then=ACC_THEN, pace_ratio=RATIO)
    if general is not None: tm._PROTO["general"] = general
    o = rt.run("tmp_proto", pol or {}, **sets); os.remove(os.path.join(rt._HERE, "runs", "run_tmp_proto.pkl"))
    o.update(slope=slope(), beta=LAST["beta"], frozen=tm._PROTO.get("frozen_out"), general=general)
    pickle.dump(o, open(os.path.join(OUT, name + ".pkl"), "wb")); return o
t27 = rt.yrs_from_today((2027, 1, 1))
NJ = {"tk_jump_share": 0.0}
if sys.argv[2] == "fit":
    n = 1000
    o0 = run("fit_g0", general=np.zeros(n), **NJ); o1 = run("fit_g1", general=np.ones(n), **NJ)
    ga, sa, gb, sb = np.zeros(n), o0["slope"], np.ones(n), o1["slope"]
    for it in range(2):  # secant steps per draw
        d = sb - sa; g = np.where(np.abs(d) > 1e-4, gb + (ACC_NOW - sb) * (gb - ga) / np.where(np.abs(d) > 1e-4, d, 1), gb)
        g = np.clip(g, -6, 6); o2 = run(f"fit_it{it}", general=g, **NJ)
        ga, sa, gb, sb = gb, sb, g, o2["slope"]
    o2 = run("fit_gfit", general=g, **NJ); s0 = o0["slope"]
    print(f"targets: ratio {RATIO:.2f}, accel then {ACC_THEN:.2f}, now {ACC_NOW:.2f}")
    r = 0.5 / o2["beta"]
    print(f"slope at general 0: median {np.median(s0):.2f}; fitted: median {np.median(o2['slope']):.2f} (10-90% {np.percentile(o2['slope'],10):.2f}-{np.percentile(o2['slope'],90):.2f})")
    for lo, hi in ((0, .7), (.7, 1.4), (1.4, 99)):
        m = (r >= lo) & (r < hi)
        print(f"  r {lo}-{hi}: n {m.sum()} | frozen share median {np.median(o2['frozen'][m]):.2f} | general median {np.median(g[m]):.2f} (clipped {np.mean(np.abs(g[m])>=6):.0%}, off by >0.1: {np.mean(np.abs(o2['slope'][m]-ACC_NOW)>0.1):.0%}) | slope at g0 {np.median(s0[m]):.2f}")
elif sys.argv[2] == "policies":
    g = pickle.load(open(os.path.join(OUT, "fit_gfit.pkl"), "rb"))["general"]
    POLS = (("base", {}), ("wait3", {"deploy_lag": (t27, 3.0, None)}), ("waitinf", {"deploy_lag": (t27, 600.0, None)}),
            ("freeze", {"compute_freeze": (t27, None)}), ("aban", {"ai_limit": (t27, 0.0, None)}))
    for tag, gg in (("fz", None), ("fzg", g)):
        for name, pol in POLS:
            run(f"{tag}_{name}", pol, gg); print("done", tag, name, flush=True)
else:
    import datetime as dt
    e28 = rt.yrs_from_today((2029, 1, 1))
    def cross(o, thr=250.):
        y, P = o["years"], o["paths"]; out = np.full(len(P), np.inf)
        for i, p in enumerate(P):
            k = np.argmax(p >= thr)
            if p[k] >= thr: out[i] = y[k-1] + (thr-p[k-1])*(y[k]-y[k-1])/(p[k]-p[k-1]) if k else y[0]
        return out
    date = lambda x: "never" if not np.isfinite(x) else (rt.today + dt.timedelta(days=365.25*x)).strftime("%b %Y")
    D = {"def": os.path.join(REPO, "analysis/jones-2026/runs/frozen/def_{}.pkl"), "fz": os.path.join(OUT, "fz_{}.pkl"), "fzg": os.path.join(OUT, "fzg_{}.pkl")}
    beta = pickle.load(open(D["fz"].format("base"), "rb"))["beta"]; r = 0.5 / beta
    for v, path in D.items():
        b = pickle.load(open(path.format("base"), "rb")); cb = cross(b)
        print(f"{v}: ultra median {date(np.median(cb))}, P(by end-2028) {np.mean(cb < e28):.0%}")
        for pol in ("wait3", "waitinf", "freeze", "aban"):
            c = cross(pickle.load(open(path.format(pol), "rb"))); d = 12*(np.where(np.isfinite(c), c, 99) - cb)
            ok = np.isfinite(cb)
            by = " | ".join(f"r {lo}-{hi} {np.median(d[ok & (r>=lo) & (r<hi)]):5.1f}" for lo, hi in ((0, .7), (.7, 1.4), (1.4, 99)))
            print(f"   {pol:8s} paired median delay {np.median(d[ok]):6.1f} mo | P(by end-2028) {np.mean(c < e28):.0%} | {by}")
