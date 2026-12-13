import os
import numpy as np, sys
D = os.environ.get("BRIDGE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/bridge")) + "/"
tag = sys.argv[1] if len(sys.argv) > 1 else "tk_jump_share0"
L = {p: dict(np.load(f"{D}{tag}_{p}.npz")) for p in ("base","wait1","wait3","waitinf")}
b = L["base"]; y = b["years"]; t27 = float(b["t27"]); n = len(b["eci"]); wsw = float(b["w_sw"])
c = b["ceil"][:,None] * np.log(10); beta = b["beta"][:,None]
gained = lambda pen: c * (1 - np.exp(-np.minimum(pen, 1e4) / (beta * c)))
pen_of = lambda g: -beta * c * np.log1p(-np.minimum(g / c, 1 - 1e-12))
for p in L:
    L[p]["R"] = L[p]["f_resources"] + L[p]["f_judgment"]
    L[p]["g"] = gained(L[p]["f_difficulty"])
LAG = {"wait1": 1/12, "wait3": .25, "waitinf": 100.}
def euse_shift(M, lag):
    tu = np.where(y >= t27, np.maximum(y - lag, t27), y)
    return np.array([np.interp(tu, y, M[i]) for i in range(n)])
def cross(e, lvl=250.):
    out = np.full(len(e), np.inf)
    for r in range(len(e)):
        k = np.flatnonzero(e[r] >= lvl)
        if len(k)==0: continue
        j=k[0]; out[r] = y[j] if j==0 else y[j-1]+(y[j]-y[j-1])*(lvl-e[r,j-1])/max(e[r,j]-e[r,j-1],1e-9)
    return out
cb = cross(b["eci"])
def paired(e):
    cw = cross(e); ok = np.isfinite(cw)&np.isfinite(cb); return 12*np.median((cw-cb)[ok])
# 1. How ECI follows the research stock: dE(t) = wsw * sum_k kappa_k dg(t-k)
w = L["waitinf"]; dg = w["g"]-b["g"]; dE = w["eci"]-b["eci"]
K = 13; rows=[]; tgt=[]
J = np.flatnonzero((y > t27) & (y < t27 + 2.0))
for j in J:
    rows.append(np.stack([dg[:, j-k] if j-k>=0 else 0*dg[:,0] for k in range(K)], 1)); tgt.append(dE[:, j])
X = np.concatenate(rows); T = np.concatenate(tgt); ok = np.isfinite(X).all(1)&np.isfinite(T)
kap, *_ = np.linalg.lstsq(wsw*X[ok], T[ok], rcond=None)
print("ECI per unit stock gap, by months of lag:", np.round(kap, 2), "sum", kap.sum().round(2))
# 2. help elasticity a(t) per scenario, from a reference policy
def a_from(p):
    w = L[p]; Eu = euse_shift(w["model"], LAG[p]); dEu = Eu - b["model"]; dR = w["R"] - b["R"]
    with np.errstate(all="ignore"):
        a = np.where(dEu < -0.3, dR / dEu, np.nan)
    # fill per scenario forward/backward in time, then median-fill
    a = np.where(np.isfinite(a), a, np.nanmedian(a, 0)[None, :])
    return np.nan_to_num(a, nan=0.0)
def emulate(lag, a, kappa=kap, ceiling=True, a_scale=1.0, bmul=1.0, gtar=None):
    """Weekly ODE per scenario around the base path."""
    dt = 1/52; tt = np.arange(0, y[-1], dt)
    gb = np.array([np.interp(tt, y, b["g"][i]) for i in range(n)])
    gdot = np.gradient(gb, dt, axis=1)
    Mb = np.array([np.interp(tt, y, b["model"][i]) for i in range(n)])
    Eb = np.array([np.interp(tt, y, b["eci"][i]) for i in range(n)])
    A = np.array([np.interp(tt, y, a[i]) for i in range(n)]) * a_scale
    dgh = np.zeros_like(gb); dM = np.zeros_like(gb)
    lagk = int(round(lag/dt)); k27 = int(np.ceil(t27/dt))
    step = 4  # weeks per month for kappa
    for k in range(1, len(tt)):
        # model gap now: kappa-weighted past stock gaps
        idx = k - 1 - step*np.arange(len(kappa))
        dM[:, k] = wsw * sum(kappa[m] * dgh[:, idx[m]] for m in range(len(kappa)) if idx[m] >= 0)
        if tt[k] < t27: continue
        ku = max(k - lagk, k27)
        dEuse = (Mb[:, ku] + dM[:, ku]) - Mb[:, k]
        g = gb[:, k-1] + dgh[:, k-1]
        if ceiling:
            dpen = (pen_of(g) - pen_of(gb[:, k-1]))[:, 0] if False else (pen_of(g) - pen_of(gb[:, k-1])).diagonal() if False else None
        gcol = g[:, None]; gbcol = gb[:, k-1][:, None]
        dpen = ((pen_of(gcol) - pen_of(gbcol)) if ceiling else beta*(gcol-gbcol))[:, 0] * bmul
        rate = gdot[:, k-1] * np.exp(np.clip(A[:, k]*dEuse - dpen, -50, 50))
        dgh[:, k] = dgh[:, k-1] + (rate - gdot[:, k-1]) * dt
    E = Eb + dM
    return np.array([np.interp(y, tt, E[i]) for i in range(n)])
a3, ainf = a_from("wait3"), a_from("waitinf")
print("median a(t) per ECI pt, wait3 / waitinf:", [(round(t-t27,2), round(np.median(a3[:,np.searchsorted(y,t)]),3), round(np.median(ainf[:,np.searchsorted(y,t)]),3)) for t in (t27+.25, t27+.5, t27+1, t27+1.5)])
print("tracker paired delays: wait3", round(paired(L['wait3']['eci']),2), "waitinf", round(paired(L['waitinf']['eci']),2))
for nm, lag, a in (("wait3, a from wait3", .25, a3), ("wait3, a from waitinf", .25, ainf),
                   ("waitinf, a from waitinf", 100., ainf), ("waitinf, a from wait3", 100., a3)):
    print(nm, "emulated delay", round(paired(emulate(lag, a)), 2))
print("--- stock->deployed map variants: kappa (share of stock gap that shows), lag months")
for kap_s in (0.4, 0.7, 1.0):
    for lagm in (0, 4, 8):
        kv = np.zeros(lagm+1); kv[lagm] = kap_s
        print(f"kappa {kap_s} lag {lagm}: wait3 {paired(emulate(.25, ainf, kappa=kv)):.2f}  waitinf {paired(emulate(100., a3, kappa=kv)):.2f}", flush=True)
