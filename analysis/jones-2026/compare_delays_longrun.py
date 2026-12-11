import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import pickle, numpy as np, datetime as dt
D=_os.path.join(_HERE,"runs")+"/"
today=dt.datetime(2026,12,10,12)
ld=lambda n: pickle.load(open(D+f"run_{n}.pkl","rb"))
yf=lambda y,m=1,d=1:(dt.datetime(y,m,d)-today).days/365.25
b=ld("base"); y=b["years"]; p=b["paths"]; dr=b["draws"]
r=0.5/dr["difficulty"]; sig=1/(1-dr["substitution"])
print("r pctl",np.percentile(r,[10,50,90]).round(2),"P(r>1)",np.mean(r>1).round(2),"P(r>2)",np.mean(r>2).round(2))
print("sigma pctl",np.percentile(sig,[10,50,90]).round(2),"P(sig>=1)",np.mean(sig>=1).round(2))
print("exp_software pctl",np.percentile(dr["exp_software"],[10,50,90]).round(2),"speed_slope",np.percentile(dr["speed_slope"],[10,50,90]).round(2))
for yr in range(2027,2036):
    a,c=np.argmin(abs(y-yf(yr))),np.argmin(abs(y-yf(yr+1)))
    g=p[:,c]-p[:,a]; print(yr,"gain p10/50/90",np.percentile(g,[10,50,90]).round(0), "median ECI Jan",round(np.median(p[:,a])))
# per-year gain in 'years of 2025 progress' (Epoch 2025 unit 13.3)
def interp_reach(P,L):
    out=np.full(len(P),np.inf)
    for i,row in enumerate(P):
        k=np.argmax(row>=L)
        if row[k]>=L:
            if k==0: out[i]=y[0]
            else: out[i]=y[k-1]+(L-row[k-1])/(row[k]-row[k-1])*(y[k]-y[k-1])
    return out
import glob,os
for L in (263.3,293.5):
    t0=interp_reach(p,L)
    for n in ("freeze","wait1","wait2","wait3","freeze_wait3","wait12"):
        if not os.path.exists(D+f"run_{n}.pkl"): continue
        t=interp_reach(ld(n)["paths"],L); d=(t-t0)*12; ok=np.isfinite(t0)
        d=np.where(ok&~np.isfinite(t),1e9,d)[ok]
        print(f"L={L} {n:13s} delay months median {np.median(d):.2f} mean(finite) {np.mean(d[d<1e8]):.2f} p90 {np.percentile(d,90):.1f}")
    # split by r>1 (explosive-ish) for freeze & wait1
    for n in ("freeze","wait1","wait3"):
        t=interp_reach(ld(n)["paths"],L); d=(t-t0)*12
        for lab,m in (("r>1",r>1),("r<=1",r<=1)):
            mm=m&np.isfinite(t0); dd=np.where(np.isfinite(t[mm]),d[mm],1e9)
            print(f"   {n} {lab}: median delay {np.median(dd):.1f} mo")
