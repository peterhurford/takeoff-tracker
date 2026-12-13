import os
"""Reduced form shared by both models, in Epoch-ECI points:
ln y(t) = ln y_b(t) + a(t) [E_use(t) - E_b(t)] - b(t) [E(t) - E_b(t)],  y = software part of E'.
Each model supplies its base path E_b(t), compute part, a(t), b(t). Delay to its own target."""
import numpy as np, sys, contextlib, io
sys.path.insert(0, "" + os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../..")) + "/analysis/jones-2026")
sys.path.insert(0, "" + os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../..")) + "/analysis/jones-2026/wait_gap")
R = "" + os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../..")) + ""
sys.argv = ["x", R]
with contextlib.redirect_stdout(io.StringIO()):
    import jones_wait as jw, jones_rising as jr
K = 0.76  # ECI per AECI
dt = 1/365
# ---- Jones: rising, lambda .5, c 6 (Fig. 14/15 case), plus constant sK .75 lambda .5
def jones_case(kind, lam=0.5, c=6.0, sK=0.75):
    if kind == "rising":
        A0, ly0, b0 = jw.rising_fit(lam, c); beta = lam*.75 - c*b0
    else:
        gk = sK*jw.gK + (1-sK)*jw.gL; x, _ = jw.jc.fit(lam*gk); A0, ly0, bt = x; beta = lam*sK - c*bt
    T, A = jw.ode(A0, np.exp(ly0), lam, c, beta, sK, kind == "rising", t_end=20, dt=dt)
    # s path for rising (recompute) — a(t) = lam*s/c per AECI
    s = np.full_like(T, sK)
    if kind == "rising":
        rho = 1-1/1.1; lo = np.log(sK/(1-sK)); gq = np.gradient(A, T)/c
        lo_path = lo + np.cumsum(rho*(gq + jw.gK - jw.gL))*dt; s = 1/(1+np.exp(-lo_path))
    Tt = T - jw.t27  # years from Jan 2027
    ok = np.isfinite(A) & (A < 1500); T, Tt, A, s = T[ok], Tt[ok], A[ok], s[ok]
    E = K*A
    for L in (.25, 50.):
        T2, A2 = jw.ode(A0, np.exp(ly0), lam, c, beta, sK, kind == "rising", lag=L, t_end=20, dt=dt)
        print(f"  direct Jones ODE {kind}: wait {L} delay {12*(jw.hit(T2, A2) - jw.hit(*jw.ode(A0, np.exp(ly0), lam, c, beta, sK, kind == 'rising', t_end=20, dt=dt))):.1f} mo")
    return dict(T=Tt, E=E, yc=np.zeros_like(T), a=lam*s/c/K, b=np.full_like(T, beta/c/K), target=K*300, name=f"Jones {kind}")
# ---- Tracker: median path, breakthroughs off
import os; D = os.environ.get("BRIDGE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/bridge")) + "/" + os.environ.get("TAG", "tk_jump_share0") + "_"
b = dict(np.load(D+"base.npz")); w3 = dict(np.load(D+"wait3.npz")); wi = dict(np.load(D+"waitinf.npz"))
y = b["years"]; t27 = float(b["t27"]); wsw = float(b["w_sw"]); wc = float(b["w_c"])
c_ = b["ceil"][:,None]*np.log(10); be = b["beta"][:,None]
g = c_*(1-np.exp(-np.minimum(b["f_difficulty"],1e4)/(be*c_)))
KAP = 0.73
bE = np.nanmedian(be/(1-np.minimum(g/c_, .999))/(wsw*KAP), 0)
def a_of(wr, lag):
    tu = np.where(y >= t27, np.maximum(y-lag, t27), y)
    Eu = np.array([np.interp(tu, y, wr["model"][i]) for i in range(len(y) and len(wr["model"]))])
    dEu = Eu - b["model"]; dR = (wr["f_resources"]+wr["f_judgment"]) - (b["f_resources"]+b["f_judgment"])
    with np.errstate(all="ignore"): a = np.where(dEu < -0.3, dR/dEu, np.nan)
    return np.nanmedian(a, 0)
aT = np.nan_to_num(a_of(wi, 100.), nan=0.02)
Emed = np.median(b["eci"], 0)
ycm = np.median(wc*np.gradient(b["cap"]-b["real"], y, axis=1), 0)
TT = np.arange(y[0], y[-1], dt)
tracker = dict(T=TT - t27, E=np.interp(TT, y, Emed), yc=np.interp(TT, y, ycm), a=np.interp(TT, y, aT),
               b=np.interp(TT, y, bE), target=250., name="Tracker")
def delay(m, lag, a=None, b=None, path=None):
    """Delay (months) to the path owner's target under a wait of `lag` years from Jan 2027."""
    P = path or m
    T, Eb, yc = P["T"], P["E"], P["yc"]
    A_ = np.interp(T, m["T"] if a is None else a["T"], (m if a is None else a)["a"])
    B_ = np.interp(T, m["T"] if b is None else b["T"], (m if b is None else b)["b"])
    yb = np.maximum(np.gradient(Eb, T) - yc, 1e-6)
    E = Eb.copy(); k0 = np.searchsorted(T, 0.0); kl = int(round(lag/dt))
    for k in range(k0, len(T)-1):
        ku = max(k - kl, k0)
        lr = A_[k]*(E[ku] - Eb[k]) - B_[k]*(E[k] - Eb[k])
        E[k+1] = E[k] + (yb[k]*np.exp(min(lr, 50)) + yc[k])*dt
    hit = lambda e: T[np.argmax(e >= P["target"])] if (e >= P["target"]).any() else np.inf
    return 12*(hit(E) - hit(Eb))
J = jones_case("rising"); Jc = jones_case("constant")
for m in (Jc, tracker):
    k = np.minimum(np.searchsorted(m["T"], [0, .5, 1, 1.5]), len(m['T'])-1)
    yb = np.gradient(m["E"], m["T"])
    print(f"{m['name']:16s} ECI at Jan27/+.5/+1/+1.5: {np.round(m['E'][k],1)} | ECI/yr {np.round(yb[k],1)} | a/pt {np.round(m['a'][k],3)} | b/pt {np.round(m['b'][k],3)} | wait3 {delay(m,.25):.1f} mo, wait1 {delay(m,1/12):.1f}, indefinite {delay(m,50):.1f}")
print("\nSwaps (3-month wait / indefinite), months:")
for base, other in ((Jc, tracker), (tracker, Jc)):
    for nm, kw in (("own", {}), ("a from other", dict(a=other)), ("b from other", dict(b=other)),
                   ("a,b from other", dict(a=other, b=other)), ("path from other", dict(path=other)),
                   ("path+a from other", dict(path=other, a=other)), ("path+b from other", dict(path=other, b=other))):
        print(f"  {base['name']:16s} {nm:18s} {delay(base,.25,**kw):6.1f} {delay(base,50,**kw):7.1f}")
# ---- AIFP: default scenario, Anthropic lab; a, b pooled from its 3-month and 120-month lag runs
exec(open("" + os.path.dirname(os.path.abspath(__file__)) + "/aifp.py").read().split("rows, rhs")[0])
TA = np.arange(tB[0], tB[-1], dt)
aifp = dict(T=TA - 2027.0, E=np.interp(TA, tB, Be), yc=np.zeros_like(TA), a=np.full_like(TA, 0.077), b=np.full_like(TA, 0.038), target=258.933, name="AIFP")
def gap_at(m, lag, t_end, **kw):
    P = kw.get("path") or m
    T, Eb, yc = P["T"], P["E"], P["yc"]
    A_ = np.interp(T, (kw.get("a") or m)["T"], (kw.get("a") or m)["a"]); B_ = np.interp(T, (kw.get("b") or m)["T"], (kw.get("b") or m)["b"])
    yb = np.maximum(np.gradient(Eb, T) - yc, 1e-6); E = Eb.copy(); k0 = np.searchsorted(T, 0.0); kl = int(round(lag/dt))
    for k in range(k0, len(T)-1):
        ku = max(k - kl, k0); lr = A_[k]*(E[ku]-Eb[k]) - B_[k]*(E[k]-Eb[k]); E[k+1] = E[k] + (yb[k]*np.exp(min(lr,50)) + yc[k])*dt
    return np.interp(t_end, T, E)
print("\nAIFP check, ECI under the wait (emulated / actual):")
for te in (.5, .75, .9):
    print(f"  2027+{te}: wait3 {gap_at(aifp,.25,te):.1f} / {np.interp(2027+te, tB, W3e):.1f}   indefinite {gap_at(aifp,50,te):.1f} / {np.interp(2027+te, tB, Ie):.1f}   base {np.interp(2027+te, tB, Be):.1f}")
print("\nWith AIFP's a and b (3-month wait / indefinite), months:")
for base in (Jc, tracker):
    print(f"  {base['name']:16s} {delay(base,.25,a=aifp,b=aifp):6.1f} {delay(base,50,a=aifp,b=aifp):7.1f}   (a only: {delay(base,.25,a=aifp):.1f} / {delay(base,50,a=aifp):.1f})")
def trace(m, lag, times):
    T, Eb, yc = m["T"], m["E"], m["yc"]; A_, B_ = m["a"], m["b"]
    yb = np.maximum(np.gradient(Eb, T) - yc, 1e-6); E = Eb.copy(); LR = np.zeros_like(T); k0 = np.searchsorted(T, 0.0); kl = int(round(lag/dt))
    for k in range(k0, len(T)-1):
        ku = max(k-kl, k0); LR[k] = A_[k]*(E[ku]-Eb[k]) - B_[k]*(E[k]-Eb[k]); E[k+1] = E[k] + (yb[k]*np.exp(min(LR[k],50)) + yc[k])*dt
    k = np.searchsorted(T, times)
    return [(round(float(Eb[i]-E[i]),1), f"{1-np.exp(LR[i]):.0%}", round(float(np.gradient(Eb,T)[i]),0)) for i in k]
print("\n(ECI gap, rate lost, base ECI/yr) at Jan27 + .25/.5/1/1.5 years, 3-month wait:")
for m in (Jc, tracker): print(f"  {m['name']:16s}", trace(m, .25, [.25,.5,1,1.5]), " target", m["target"], "reached at +", round(float(m["T"][np.argmax(m["E"]>=m["target"])]),2), "y")
