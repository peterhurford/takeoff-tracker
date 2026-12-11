import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import numpy as np, pandas as pd
from scipy.optimize import least_squares
R=_REPO+"/"
a=pd.read_csv(R+"anthropic_aeci.csv",comment="#")
e=pd.read_csv(R+"epoch_capabilities_index.csv")
c=a[a.lab=="Anthropic"].copy(); c["date"]=pd.to_datetime(c.date)
c=c[(c.date>="2024-01-01")&(c.kind!="other")|(c.model=="Mythos Preview")].sort_values(["date","aeci"])
best=-1;rows=[]
for _,r in c.iterrows():
    if r.aeci>best: rows.append(r); best=r.aeci
f=pd.DataFrame(rows); print(f[["model","date","aeci"]].to_string()); print(len(f))
t=(f.date-pd.Timestamp("2026-04-21")).dt.days.values/365.25; y=f.aeci.values
# one break
def brk(tb):
    X=np.c_[np.ones_like(t),t,np.maximum(t-tb,0)]; b,*_=np.linalg.lstsq(X,y,rcond=None); r=y-X@b; return np.sqrt(np.mean(r**2)),b
grid=np.linspace(-1.2,0.3,600); best=min(grid,key=lambda g:brk(g)[0]); rm,b=brk(best)
print("break", pd.Timestamp("2026-04-21")+pd.Timedelta(days=best*365.25), "slopes",b[1],b[1]+b[2],"rmse",rm)
def path(p,tt,a_,bt):
    A0,ly0=p; y0=np.exp(ly0)
    if abs(bt)<1e-12: return A0+y0*(np.exp(a_*tt)-1)/a_
    u=1+(bt*y0/a_)*(1-np.exp(a_*tt))
    return np.where(u>0,A0-np.log(np.maximum(u,1e-300))/bt,np.inf)
def fit(a_):
    def res(p): return path(p[:2],t,a_,p[2])-y
    s=least_squares(res,[165,np.log(25),0.0]); return s.x, np.sqrt(np.mean(s.fun**2))
def inf_date(p,a_,bt):
    A0,ly0=p;y0=np.exp(ly0)
    if bt<=0: return None
    T=np.log(1+a_/(bt*y0))/a_; return pd.Timestamp("2026-04-21")+pd.Timedelta(days=T*365.25)
def reach(p,a_,bt,level):
    tt=np.linspace(0,15,150001); pp=path(p,tt,a_,bt); k=np.argmax(pp>=level)
    return pd.Timestamp("2026-04-21")+pd.Timedelta(days=tt[k]*365.25) if (pp>=level).any() else None
for sK in (0.5,0.75,0.9):
    gk=sK*np.log(5)+(1-sK)*np.log(2)
    for lam in (0.1,0.25,0.5,1):
        a_=lam*gk; x,rm=fit(a_); bt=x[2]
        lr = -a_/bt if bt<0 else np.inf
        print(f"sK={sK} lam={lam} a={a_:.2f} b~={bt:+.4f} rmse={rm:.2f} inf={inf_date(x[:2],a_,bt)} LR ppy={lr:.0f} 300@{reach(x[:2],a_,bt,300)}")
# free fit
def res(p): return path(p[:2],t,p[3],p[2])-y
s=least_squares(res,[165,np.log(25),0.0,0.5]); print("free a,b~",s.x[3],s.x[2],np.sqrt(np.mean(s.fun**2)))
# AECI vs Epoch ECI for matched Claude
m=a[(a.lab=="Anthropic")&a.epoch_model.notna()].merge(e[["Model version","ECI Score"]].rename(columns={"ECI Score":"eci_score"}),left_on="epoch_model",right_on="Model version")
m["gap"]=m.aeci-m.eci_score; m["date"]=pd.to_datetime(m.date)
print(m[["model","date","aeci","eci_score","gap"]].to_string())
r=m[m.date>="2025-01-01"]; print("slope ECI on AECI since 2025:",np.polyfit(r.aeci,r.eci_score,1))
print("=== constant-sK grid: share of 108 cases reaching 300 by end-2028 ===")
end28=(pd.Timestamp("2028-12-31")-pd.Timestamp("2026-04-21")).days/365.25
for gKx in (5.0,2.9):
    hits=0;n=0;dates=[]
    for sK in (0.5,0.75,0.9):
        gk=sK*np.log(gKx)+(1-sK)*np.log(2)
        for lam in np.linspace(0.1,1,36):
            a_=lam*gk; x,rm=fit(a_); bt=x[2]
            tt=np.linspace(0,12,24001); pp=path(x[:2],tt,a_,bt); k=np.argmax(pp>=300)
            T=tt[k] if (pp>=300).any() else np.inf; dates.append(T); hits+=T<=end28; n+=1
    print(f"compute {gKx}x/yr: {hits}/{n} = {hits/n:.0%}; median 300-date {pd.Timestamp('2026-04-21')+pd.Timedelta(days=np.median(dates)*365.25):%b %Y}")
