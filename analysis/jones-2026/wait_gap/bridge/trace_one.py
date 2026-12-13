"""One median scenario, monthly: what the 3-month wait does to each pace factor. Usage: python trace_one.py <tag>."""
import os, sys, numpy as np
D = os.environ.get("BRIDGE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/bridge")) + "/" + sys.argv[1] + "_"
b, w = dict(np.load(D + "base.npz")), dict(np.load(D + "wait3.npz")); y = b["years"]; t27 = float(b["t27"])
def cross(e, lvl=250.):
    k = np.argmax(e >= lvl, 1); return np.where((e >= lvl).any(1), y[k], np.inf)
cb, cw = cross(b["eci"]), cross(w["eci"]); d = 12 * (cw - cb); ok = np.isfinite(d)
i = np.flatnonzero(ok)[np.argsort(cb[ok])][ok.sum() // 2]
print(f"scenario {i}: ultra {cb[i]:.2f}y, wait3 delay {d[i]:.1f} mo, RSI base {b['rsi'][i]:.2f} wait {w['rsi'][i]:.2f}, beta {b['beta'][i]:.2f}")
c = b["ceil"][i] * np.log(10); g = lambda r: c * (1 - np.exp(-np.minimum(r["f_difficulty"][i], 1e4) / (b["beta"][i] * c)))
print(" mo  ECI_b  ECI_w | use gap | dlabor  dai  djudg dcomp | dR     dpen  dlnpace | dstock dreal")
for j in np.flatnonzero((y >= t27) & (y <= cb[i] + 0.25))[::1]:
    tu = max(y[j] - .25, t27); use_w = np.interp(tu, y, w["model"][i])
    f = {k: w["f_" + k][i, j] - b["f_" + k][i, j] for k in ("labor", "ai", "judgment", "compute")}
    dR = (w["f_resources"] + w["f_judgment"])[i, j] - (b["f_resources"] + b["f_judgment"])[i, j]
    dp = w["f_difficulty"][i, j] - b["f_difficulty"][i, j]
    print(f"{12*(y[j]-t27):3.0f} {b['eci'][i,j]:6.1f} {w['eci'][i,j]:6.1f} | {use_w - b['model'][i,j]:6.1f} | {f['labor']:+.2f} {f['ai']:+.2f} {f['judgment']:+.2f} {f['compute']:+.2f} | {dR:+.2f} {-dp:+.2f} {np.log(w['pace'][i,j]/b['pace'][i,j]):+.2f} | {g(w)[j]-g(b)[j]:+.2f} {w['real'][i,j]-b['real'][i,j]:+.2f}")
