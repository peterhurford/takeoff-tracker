"""Ultra median, P(by end-2028) and paired delays from frozen_runs.py. Usage: python frozen_sum.py <repo>"""
import pickle, numpy as np, datetime as dt, sys
sys.path.insert(0, sys.argv[1] + "/analysis/jones-2026")
D = sys.argv[1] + "/analysis/jones-2026/runs/frozen/"
def cross(o, thr=250.):
    y, P = o["years"], o["paths"]; out = np.full(len(P), np.inf)
    for i, p in enumerate(P):
        k = np.argmax(p >= thr)
        if p[k] >= thr: out[i] = y[k-1] + (thr-p[k-1])*(y[k]-y[k-1])/(p[k]-p[k-1]) if k else y[0]
    return out
import run_takeoff as rt
e28 = rt.yrs_from_today((2029, 1, 1)); today = rt.today
def date(x): return "never" if not np.isfinite(x) else (today + dt.timedelta(days=365.25*x)).strftime("%b %Y")
for v in sys.argv[2:] or ("def", "f46"):
    b = pickle.load(open(D+f"{v}_base.pkl", "rb")); cb = cross(b)
    print(f"{v}: ultra median {date(np.median(cb))}, P(by end-2028) {np.mean(cb < e28):.0%}, frozen draw median {np.median(b['draws'].get('frozen_pace', [np.nan])):.2f}")
    for pol in ("wait3", "waitinf", "freeze", "aban"):
        c = cross(pickle.load(open(D+f"{v}_{pol}.pkl", "rb")))
        d = 12*(np.where(np.isfinite(c), c, 99) - cb)
        print(f"   {pol:8s} paired median delay {np.median(d[np.isfinite(cb)]):6.1f} mo | median date {date(np.median(c))} | P(by end-2028) {np.mean(c < e28):.0%}")
