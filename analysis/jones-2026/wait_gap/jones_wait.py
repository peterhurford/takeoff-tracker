"""Jones et al.'s two models (constant and rising s_K) under a wait of L months from Jan 2027:
labs research with the model as it stood max(t - L, Jan 2027), so the used model's log growth
is the frontier's L earlier, and zero for the wait's first L months. Prints the median delay to
AECI 300 over the paper's grid (constant: 3 s_K x 36 lambda at scale c; rising: 3 c x 36 lambda).
Usage: python jones_wait.py <repo> [months ...]"""
import sys, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026"))
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import jones_constant as jc
T0 = pd.Timestamp("2026-04-21"); t27 = (pd.Timestamp("2027-01-01") - T0).days / 365.25
t, yv = jc.t, jc.y
gK, gL = np.log(5), np.log(2)
def ode(A0, y0, lam, c, beta, s0, rising, lag=None, freeze=False, t_end=20.0, dt=1/365, gk=gK):
    """Forward from T0 (t=0). Returns times and AECI."""
    rho = 1 - 1/1.1
    n = int(t_end / dt) + 1; T = np.arange(n) * dt
    A = np.empty(n); gq = np.empty(n)
    a, ly, lo = A0, np.log(y0), np.log(s0 / (1 - s0))
    k_lag = None if lag is None else int(round(lag / dt))
    for i in range(n):
        A[i] = a; y = np.exp(ly); gq[i] = y / c
        tt = T[i]
        s = 1 / (1 + np.exp(-lo)) if rising else s0
        gk_, gl_ = (0.0, 0.0) if (freeze and tt >= t27) else (gk, gL)
        gqu = gq[i]
        if lag is not None and tt >= t27:
            j = i - k_lag
            gqu = gq[j] if T[max(j, 0)] >= t27 and j >= 0 else 0.0
        dly = lam * (s * gk_ + (1 - s) * gl_) + lam * s * gqu - beta * gq[i]
        if rising: lo += dt * rho * (gqu + gk_ - gl_)
        ly += dt * dly; a += dt * y
        if a > 2000 or ly > 20:
            A[i+1:] = np.inf; break
    return T, A
def hit(T, A, L=300.):
    k = np.flatnonzero(A >= L)
    return T[k[0]] if len(k) else np.inf
def rising_fit(lam, c):
    def res(p):
        T, A = ode_back(p[0], np.exp(p[1]), lam, c, p[2])
        return np.interp(t, T, A) - yv
    s = least_squares(res, [168, np.log(30), 0.0], diff_step=1e-3)
    return s.x
def ode_back(A0, y0, lam, c, b0):
    # jones_rising's own sim over the data window (backward and to +0.7y)
    import jones_rising as jr
    T, A, _ = jr.sim(A0, y0, lam, c, b0, t_end=0.7, dt=1/200)
    return T, A
if __name__ == "__main__":
    lags = [float(x) for x in sys.argv[2:]] or [3.0]
    with contextlib.redirect_stdout(io.StringIO()):
        import jones_rising as jr
    rows = []
    for sK in (0.5, 0.75, 0.9):                       # constant grid, scale c = 6
        gk = sK * gK + (1 - sK) * gL
        for lam in np.linspace(0.1, 1, 36):
            x, _ = jc.fit(lam * gk); A0, ly0, bt = x
            for c in (6.0,):
                beta = lam * sK - c * bt
                T, A = ode(A0, np.exp(ly0), lam, c, beta, sK, False, gk=None or gK)
                rows.append(("const", sK, lam, c, beta, hit(T, A), A0, ly0))
    for c in (4.0, 6.0, 8.0):                          # rising grid
        for lam in np.linspace(0.1, 1, 36):
            x = rising_fit(lam, c); A0, ly0, b0 = x
            beta = lam * .75 - c * b0
            T, A = ode(A0, np.exp(ly0), lam, c, beta, .75, True)
            rows.append(("rising", .75, lam, c, beta, hit(T, A), A0, ly0))
    print("cases", len(rows), "base 300 median", T0 + pd.Timedelta(days=365.25*np.median([r[5] for r in rows])))
    for L in lags:
        d = []
        for kind, sK, lam, c, beta, tb, A0, ly0 in rows:
            T, A = ode(A0, np.exp(ly0), lam, c, beta, sK, kind == "rising", lag=L / 12 if L < 500 else 100.)
            d.append((kind, 12 * (hit(T, A) - tb)))
        dd = np.array([x[1] for x in d])
        for kind in ("const", "rising", "all"):
            sel = dd if kind == "all" else np.array([x[1] for x in d if x[0] == kind])
            print(f"wait {L:g} mo, {kind}: median delay {np.median(sel):.1f} mo (finite {np.isfinite(sel).mean():.0%})")
