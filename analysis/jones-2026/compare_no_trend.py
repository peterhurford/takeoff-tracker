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
    out=np.full(len(P),np.inf)
    for i,row in enumerate(P):
        k=np.argmax(row>=L)
        if row[k]>=L: out[i]=y[0] if k==0 else y[k-1]+(L-row[k-1])/(row[k]-row[k-1])*(y[k]-y[k-1])
    return out
def mo(t): return "never" if not np.isfinite(t) else (today+dt.timedelta(days=t*365.25)).strftime("%b %Y")
for L in (263.3,293.5):
  for base,pol in (("base_nt","wait3_nt"),("base_nt","freeze_nt")):
    t0=reach(ld(base)["paths"],L); t=reach(ld(pol)["paths"],L); ok=np.isfinite(t0)
    d=np.where(np.isfinite(t),(t-t0)*12,1e9)[ok]
    print(L,pol,"base P end28",np.mean(t0<=e28).round(2),"median",mo(np.median(t0)),"| policy P",np.mean(t<=e28).round(2),"delay median",np.median(d).round(2))
