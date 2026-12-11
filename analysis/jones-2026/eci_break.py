import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import numpy as np, pandas as pd
e=pd.read_csv(_os.path.join(_REPO,"epoch_capabilities_index.csv"))
e["d"]=pd.to_datetime(e["Release date"],errors="coerce"); e=e.dropna(subset=["d","ECI Score"])
for name,mask in (("all US",e.Country.str.contains("United States",na=False)),("Anthropic",e.Organization.str.contains("Anthropic",na=False))):
    f=e[mask&(e.d>="2024-01-01")].sort_values("d"); best=-1; R=[]
    for _,r in f.iterrows():
        if r["ECI Score"]>best: R.append(r); best=r["ECI Score"]
    f=pd.DataFrame(R); t=(f.d-pd.Timestamp("2026-01-01")).dt.days.values/365.25; y=f["ECI Score"].values
    def brk(tb):
        X=np.c_[np.ones_like(t),t,np.maximum(t-tb,0)]; b,*_=np.linalg.lstsq(X,y,rcond=None); return np.sqrt(np.mean((y-X@b)**2)),b
    g=np.linspace(-1.5,0.5,800); tb=min(g,key=lambda v:brk(v)[0]); rm,b=brk(tb)
    print(name,len(f),"break",pd.Timestamp("2026-01-01")+pd.Timedelta(days=tb*365.25),"slopes %.1f -> %.1f ratio %.2f"%(b[1],b[1]+b[2],(b[1]+b[2])/b[1]), "last",f.iloc[-1]["Model version"],y[-1])
print("--- fixed break 2025-10-03 ---")
for name,mask in (("all US",e.Country.str.contains("United States",na=False)),("Anthropic",e.Organization.str.contains("Anthropic",na=False)),("OpenAI",e.Organization.str.contains("OpenAI",na=False))):
    f=e[mask&(e.d>="2024-01-01")].sort_values("d"); best=-1; R=[]
    for _,r in f.iterrows():
        if r["ECI Score"]>best: R.append(r); best=r["ECI Score"]
    f=pd.DataFrame(R); tb=(pd.Timestamp("2025-10-03")-pd.Timestamp("2026-01-01")).days/365.25
    t=(f.d-pd.Timestamp("2026-01-01")).dt.days.values/365.25; y=f["ECI Score"].values
    X=np.c_[np.ones_like(t),t,np.maximum(t-tb,0)]; b,*_=np.linalg.lstsq(X,y,rcond=None)
    print(name,"slopes %.1f -> %.1f ratio %.2f"%(b[1],b[1]+b[2],(b[1]+b[2])/b[1]))
