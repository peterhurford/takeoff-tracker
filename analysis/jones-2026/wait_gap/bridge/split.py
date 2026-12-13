import os
import numpy as np, sys
D = os.environ.get("BRIDGE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../runs/bridge")) + "/" + sys.argv[1] + "_"
b = dict(np.load(D+"base.npz")); wi = dict(np.load(D+"waitinf.npz")); y = b["years"]; t27 = float(b["t27"])
R = lambda r: r["f_resources"] + r["f_judgment"]
for t in (.5, 1, 1.5):
    j0, j = np.searchsorted(y, t27), np.searchsorted(y, t27+t)
    gross = np.median(R(b)[:, j] - R(b)[:, j0]); help_ = -np.median(R(wi)[:, j] - R(b)[:, j])
    diff = np.median(b["f_difficulty"][:, j] - b["f_difficulty"][:, j0])
    dE = np.median(b["eci"][:, j] - b["eci"][:, j0])
    print(f"{sys.argv[1]} Jan27+{t}: research_log +{gross:.2f} = help {help_:.2f} + inputs {gross-help_:.2f}; difficulty -{diff:.2f}; ECI +{dE:.1f}; help share {help_/gross:.0%}")
