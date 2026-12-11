import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import numpy as np, pandas as pd
from scipy.optimize import least_squares
R=_REPO+"/"
a=pd.read_csv(R+"anthropic_aeci.csv",comment="#"); c_=a[a.lab=="Anthropic"].copy(); c_["date"]=pd.to_datetime(c_.date)
c_=c_[((c_.date>="2024-01-01")&(c_.kind!="other"))|(c_.model=="Mythos Preview")].sort_values(["date","aeci"])
best=-1;rows=[]
for _,r in c_.iterrows():
    if r.aeci>best: rows.append(r); best=r.aeci
f=pd.DataFrame(rows); T0=pd.Timestamp("2026-04-21")
t=(f.date-T0).dt.days.values/365.25; yv=f.aeci.values
gK,gL=np.log(5),np.log(2); sig=1.1; rho=1-1/sig
def sim(A0,y0,lam,c,b0,s0=.75,t_end=6,dt=1/365,t_start=-2.3,wait_from=None,freeze_from=None,cap=2000):
    beta=lam*s0-c*b0
    out={}
    for direction,tend in ((-1,t_start),(1,t_end)):
        A,ly,lo=A0,np.log(y0),np.log(s0/(1-s0)); tt=0.0; ts=[0.0];As=[A0]
        Aw=None
        while (tt>tend if direction<0 else tt<tend):
            s=1/(1+np.exp(-lo)); y=np.exp(ly)
            gk_,gl_=gK,gL
            if freeze_from is not None and tt>=freeze_from: gk_,gl_=0.,0.
            gkap=s*gk_+(1-s)*gl_
            gQ=y/c; gQlag=gQ
            if wait_from is not None and tt>=wait_from: gQlag=0.0
            dly=lam*gkap+lam*s*gQlag-beta*gQ
            dlo=rho*(gQlag+gk_-gl_)
            h=direction*dt
            ly+=h*dly; lo+=h*dlo; A+=h*y; tt+=h
            ts.append(tt); As.append(A)
            if A>cap or ly>20: break
        out[direction]=(np.array(ts),np.array(As))
    tb,Ab=out[-1]; tf,Af=out[1]
    T=np.r_[tb[::-1],tf[1:]]; Aa=np.r_[Ab[::-1],Af[1:]]; return T,Aa,beta
def fit(lam,c):
    def res(p):
        T,Aa,_=sim(p[0],np.exp(p[1]),lam,c,p[2],t_end=0.7,dt=1/200)
        return np.interp(t,T,Aa)-yv
    s=least_squares(res,[168,np.log(30),0.0],diff_step=1e-3); return s.x,np.sqrt(np.mean(s.fun**2))
def when(T,A,L):
    k=np.argmax(A>=L); return (T0+pd.Timedelta(days=T[k]*365.25)).strftime("%b %Y") if (A>=L).any() else "never<horizon"
t27=(pd.Timestamp("2027-01-01")-T0).days/365.25
for lam,c in ((0.5,6),(0.25,6),(1,6),(0.5,8)):
    x,rm=fit(lam,c); A0,ly0,b0=x
    T,A,beta=sim(A0,np.exp(ly0),lam,c,b0,t_end=9)
    print(f"lam={lam} c={c}: b0={b0:+.4f} beta={beta:.3f} r=lam/beta={lam/beta if beta>0 else float('inf'):.2f} rmse={rm:.2f} | 300 at {when(T,A,300)}")
    for nm,kw in (("freeze",dict(freeze_from=t27)),("wait-forever",dict(wait_from=t27))):
        T2,A2,_=sim(A0,np.exp(ly0),lam,c,b0,t_end=12,dt=1/365,**kw)
        k=np.argmin(abs(T2-t27)); k2=np.argmin(abs(T2-(t27+1)))
        print(f"    {nm}: 300 at {when(T2,A2,300)}; AECI gain in 2027 = {A2[k2]-A2[k]:.1f} (no policy: {np.interp(t27+1,T,A)-np.interp(t27,T,A):.1f})")
