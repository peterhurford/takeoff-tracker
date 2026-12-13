"""Jones's 216 cases one by one under a 3-month wait from Jan 2027: delay to AECI 300 against
help per ECI point (lambda s / c / 0.76), the difficulty/help ratio (beta / lambda s) and input growth.
Usage: python jones_cases.py <repo> [compute growth per year, default 5]"""
import sys, os, contextlib, io
sys.path.insert(0, os.path.join(sys.argv[1], "analysis/jones-2026")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import jones_wait as jw
gx = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
jw.gK = np.log(gx)
rows = []
for sK in (0.5, 0.75, 0.9):
    gk = sK * jw.gK + (1 - sK) * jw.gL
    for lam in np.linspace(0.1, 1, 36):
        x, _ = jw.jc.fit(lam * gk); A0, ly0, bt = x; c = 6.0; beta = lam * sK - c * bt
        T, A = jw.ode(A0, np.exp(ly0), lam, c, beta, sK, False, gk=jw.gK)
        T3, A3 = jw.ode(A0, np.exp(ly0), lam, c, beta, sK, False, lag=.25, gk=jw.gK)
        tb = jw.hit(T, A); d = 12 * (jw.hit(T3, A3) - tb)
        rows.append((sK, lam, lam * sK / c / .76, beta / (lam * sK), lam * gk, tb - jw.t27, d))
r = np.array(rows)
print(f"compute {gx}x/yr: constant grid, c 6. Delay (months) by help per ECI point:")
for lo, hi in ((0, .02), (.02, .035), (.035, .05), (.05, .08), (.08, .2)):
    m = (r[:, 2] >= lo) & (r[:, 2] < hi) & np.isfinite(r[:, 6])
    if m.any():
        print(f"  a {lo:.3f}-{hi:.3f}: n {m.sum():3d} | delay median {np.median(r[m,6]):5.1f} (range {r[m,6].min():.1f}-{r[m,6].max():.1f}) | b/a {np.median(r[m,3]):.2f} | input growth {np.median(r[m,4]):.2f}/yr | 300 reached {np.median(r[m,5]):.2f}y after Jan 2027")
print("  delay / 3-month lag, all cases: median", round(float(np.median(r[np.isfinite(r[:,6]),6]) / 3), 2))
