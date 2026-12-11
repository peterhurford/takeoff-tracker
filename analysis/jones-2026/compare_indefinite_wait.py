import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import pickle, numpy as np, datetime as dt
D=_os.path.join(_HERE,"runs")+"/"
today=dt.datetime(2026,12,10,12)
ld=lambda n: pickle.load(open(D+f"run_{n}.pkl","rb"))
yf=lambda y,m=1,d=1:(dt.datetime(y,m,d)-today).days/365.25
y=ld("base")["years"]; e28=yf(2028,12,31)
def reach(P,L):
    hit=P>=L; k=np.argmax(hit,1); return np.where(hit.any(1),y[k],np.inf)
mo=lambda t:"never(≤2040)" if not np.isfinite(t) else (today+dt.timedelta(days=t*365.25)).strftime("%b %Y")
for n in ("base","waitinf","aban","wait12"):
    P=ld(n)["paths"]; a,b2=np.argmin(abs(y-yf(2027))),np.argmin(abs(y-yf(2028)))
    g=P[:,b2]-P[:,a]
    print(f"{n:8s} 2027 gain median {np.median(g):.1f} | 263: P28 {np.mean(reach(P,263.3)<=e28):.0%} med {mo(np.median(reach(P,263.3)))} | 293.5: P28 {np.mean(reach(P,293.5)<=e28):.0%} med {mo(np.median(reach(P,293.5)))} | ECI 2030 med {np.median(P[:,np.argmin(abs(y-yf(2030)))]):.0f}")
