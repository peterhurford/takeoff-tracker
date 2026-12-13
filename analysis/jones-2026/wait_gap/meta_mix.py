"""Meta-uncertainty packages as per-scenario mixtures of meta_grid.py configs (paired draws, so exact):
headline, paired delays, share of Jones/AIFP-like waits, and like-for-like first-year acceleration
(dip_check.py's method). Usage: python meta_mix.py <repo>"""
import sys, os, datetime as dt, numpy as np, logging, warnings
REPO = os.path.abspath(sys.argv[1]); os.chdir(REPO); sys.path.insert(0, REPO)
os.environ["_VP_TESTING"] = "1"; logging.disable(logging.CRITICAL); warnings.filterwarnings("ignore")
from tracker import run_state; run_state.begin()
from tracker.models import rsi_evidence as rv
from tracker.dates import _today
today = _today(); D = "analysis/jones-2026/runs/meta/"
C = {t: dict(np.load(D + t + ".npz")) for t in ("def", "g3", "r100") if os.path.exists(D + t + ".npz")}
n = len(C["def"]["base"]); rng = np.random.default_rng(7)
u_k, u_g = rng.random(n), rng.random(n)   # one assignment per scenario, shared by every package
def kept_of(p_k):  # p_k: probabilities of kept 1 / 0.4 / 0.2
    return np.where(u_k < p_k[0], 1.0, np.where(u_k < p_k[0] + p_k[1], 0.4, 0.2))
def pick(cfg, kept, key):
    ks = {float(k.split("_k")[1]) for k in C[cfg] if k.startswith(key + "_k")}
    kk = np.array([min(ks, key=lambda z: abs(z - x)) for x in kept])
    return np.choose(np.searchsorted(sorted(ks), kk), [C[cfg][f"{key}_k{z:g}"] for z in sorted(ks)])
def package(rows, p_k=(1, 0, 0)):
    """rows: list of (config, share of scenarios); kept drawn per scenario."""
    kept = kept_of(p_k); cfg = np.empty(n, object); edge = 0
    for c, sh in rows: cfg[(u_g >= edge) & (u_g < edge + sh)] = c; edge += sh
    out = {"base": np.empty(n), "paths": np.empty_like(C["def"]["paths"])}
    for key in ("wait3", "waitinf", "freeze"): out[key] = np.empty(n)
    for c in set(cfg):
        m = cfg == c
        out["base"][m] = C[c]["base"][m]; out["paths"][m] = C[c]["paths"][m]
        for key in ("wait3", "waitinf", "freeze"): out[key][m] = pick(c, kept, key)[m]
    return out
d, v = rv._metr_pace_series()
def accel(years, P):
    reads = (0, 1); S = []
    for p in P[:300]:
        keep = np.r_[True, np.diff(p) > 0.05]
        ts = [today + dt.timedelta(days=365.25*t) for t in years[keep] if t > 0.01]
        vs = list(p[keep][years[keep] > 0.01])
        S.append([x[0] for x in rv._metr_local_slope(list(d) + ts, list(v) + vs, [today + dt.timedelta(days=365.25*t) for t in reads])])
    S = np.array(S); return np.median(np.log(S[:, 1] / S[:, 0]))
e28 = (dt.datetime(2029, 1, 1) - today).days / 365.25
date = lambda x: (today + dt.timedelta(days=365.25*x)).strftime("%b %Y") if np.isfinite(x) else "never"
def report(name, o):
    b = o["base"]; ok = np.isfinite(b); q = np.quantile(np.where(ok, b, 99), [.1, .5, .9])
    dl = {k: 12 * (np.where(np.isfinite(o[k]), o[k], 99) - b)[ok] for k in ("wait3", "waitinf", "freeze")}
    print(f"{name:34s} ultra {date(q[1])} ({date(q[0])}-{date(q[2])}), P<=2028 {np.mean(b < e28):.0%} | "
          f"wait3 {np.median(dl['wait3']):.1f} (>=6: {np.mean(dl['wait3'] >= 6):.0%}) | waitinf {np.median(dl['waitinf']):.1f} "
          f"(>=60: {np.mean(dl['waitinf'] >= 60):.0%}) | freeze {np.median(dl['freeze']):.1f} | accel 0-1y {accel(C['def']['years'], o['paths']):.2f}", flush=True)
report("current (kept 1)", package([("def", 1)]))
for k in (0.4, 0.2):
    if f"wait3_k{k:g}" in C["def"]: report(f"kept {k} everywhere", package([("def", 1)], (0, 1, 0) if k == .4 else (0, 0, 1)))
PK = (.5, .3, .2)
report("A: kept drawn 1/.4/.2 at 50/30/20%", package([("def", 1)], PK))
if "g3" in C:
    report("general_speedup 3 everywhere, kept 1", package([("g3", 1)]))
    report("B: A + 25% of scenarios g3", package([("g3", .25), ("def", .75)], PK))
if "r100" in C:
    report("r spread 100, kept 1", package([("r100", 1)]))
    report("C: B with r spread 100", package([("g3", .25), ("r100", .75)], PK) if "g3" in C else package([("r100", 1)], PK))
# Step 1: where Jones/AIFP difficulty falls in the drawn r, and which scenarios wait long at default.
o = C["def"]; beta = o.get("draw_difficulty")
if beta is not None:
    r = 0.5 / beta; b_pp = 0.068 / r   # README: b per point 0.053-0.086 around r ~ 1 (0.5 / r)
    for nm, b in (("Jones b 0.093", .093), ("AIFP b 0.038", .038)):
        print(f"{nm}: percentile in drawn b per point {np.mean(b_pp < b):.0%}")
    b0 = o["base"]; ok = np.isfinite(b0); w = 12 * (np.where(np.isfinite(o["wait3_k1"]), o["wait3_k1"], 99) - b0)
    for lo, hi in ((0, .7), (.7, 1.4), (1.4, 99)):
        m = ok & (r >= lo) & (r < hi); print(f"r {lo}-{hi}: {m.mean():.0%} of scenarios, median wait3 {np.median(w[m]):.1f}, >=6 {np.mean(w[m] >= 6):.0%}")
