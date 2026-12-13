import os
import numpy as np, sys
D = os.environ.get("BRIDGE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/bridge")) + "/"
tag = sys.argv[1] if len(sys.argv) > 1 else "default"
L = {p: dict(np.load(f"{D}{tag}_{p}.npz")) for p in ("base","wait1","wait3","waitinf")}
def cross(e, y, lvl=250.):
    out = np.full(len(e), np.inf)
    for r in range(len(e)):
        k = np.flatnonzero(e[r] >= lvl)
        if len(k)==0: continue
        j=k[0]; out[r] = y[j] if j==0 else y[j-1]+(y[j]-y[j-1])*(lvl-e[r,j-1])/max(e[r,j]-e[r,j-1],1e-9)
    return out
y = L["base"]["years"]; print("keys", list(L["base"].keys()))
print("pace shape", L["base"]["pace"].shape, "t27", L["base"]["t27"], "grid", y[:4], y[-1])
cb = cross(L["base"]["eci"], y)
for p in ("wait1","wait3","waitinf"):
    c = cross(L[p]["eci"], y); ok = np.isfinite(c)&np.isfinite(cb)
    print(p, "paired delay mo", round(12*np.median((c-cb)[ok]),2), "median ultra", np.median(cb), "->", np.median(c))
