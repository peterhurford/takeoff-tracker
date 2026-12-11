import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import pickle, numpy as np, datetime as dt
D=_os.path.join(_HERE,"runs")+"/"
today=dt.datetime(2026,12,10,12)
def ld(n): return pickle.load(open(D+f"run_{n}.pkl","rb"))
def yf(y,m,d): return (dt.datetime(y,m,d)-today).days/365.25
def date(t): return "never" if not np.isfinite(t) else (today+dt.timedelta(days=t*365.25)).strftime("%b %Y")
def reach(r,L):
    p,y=r["paths"],r["years"]; hit=p>=L; k=np.argmax(hit,1)
    t=np.where(hit.any(1),y[k],np.inf); return t
b=ld("base"); y=b["years"]; p=b["paths"]
print("draw keys:",sorted(b["draws"]))
print("params:",{k:b["params"][k] for k in ("parallelization","returns","substitution","compute_growth","hiring_growth") if k in b["params"]})
e28=yf(2028,12,31)
TH={"ultra 250":250,"AECI300 slope-map 263":263.3,"mid 278":278,"AECI300 const-gap 293.5":293.5}
for nm,L in TH.items():
    t=reach(b,L); print(f"{nm:26s} P(by end-2028)={np.mean(t<=e28):.0%}  median {date(np.median(t))}  p10 {date(np.quantile(t,.1))} p90 {date(np.quantile(t,.9))}")
k=np.argmin(abs(y-e28)); q=np.percentile(p[:,k],[10,25,50,75,90]); print("ECI end-2028 pctl 10/25/50/75/90:",q.round(0))
for yr in (2027,2028,2029):
    a,c=np.argmin(abs(y-yf(yr,1,1))),np.argmin(abs(y-yf(yr+1,1,1)))
    g=p[:,c]-p[:,a]; print(yr,"ECI gain pctl10/50/90",np.percentile(g,[10,50,90]).round(1))
# slope accel: ECI/yr over Jan-Jun 2027 vs today 26.5
a,c=np.argmin(abs(y-yf(2027,7,1))),np.argmin(abs(y-yf(2028,7,1)))
s=(p[:,c]-p[:,a]); print("median slope mid27-mid28",np.median(s),"-> d ln slope/dt vs 26.5 over 1.05y:",np.log(np.median(s)/26.5)/1.05)
# their linear benchmarks on Epoch scale: 2026 pace from now
print("linear 26.5/yr from",round(b['now'],1),"-> end 2028:",round(b['now']+26.5*e28,1))
for L in (263.3,293.5):
  base=reach(b,L)
  for n in ("freeze","wait1","wait2","wait3","freeze_wait3","nojumps"):
    r=ld(n); t=reach(r,L); d=(t-base)*12
    d=np.where(np.isfinite(base)&~np.isfinite(t),np.inf,d)
    print(f"L={L} {n:13s} P(by end-28)={np.mean(t<=e28):.0%} median {date(np.median(t))} paired median delay {np.median(d[np.isfinite(base)]):.1f} mo")
