import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import numpy as np, pandas as pd, runpy, sys
src=open(_os.path.join(_HERE,"jones_constant.py")).read()
# swap data: METR all-developer frontier (record-setters), Anthropic's Model 5 appended at METR scale (~-2.5 vs Kaplan)
hdr=src.split("t=(f.date")[0]
body="t=(f.date"+src.split("t=(f.date",1)[1]
body=body.split("# AECI vs Epoch ECI")[0]+src.split("# AECI vs Epoch ECI")[1].split('print("=== constant')[0].replace("print(","0 and print(") if False else body.split("# AECI vs Epoch ECI")[0]+'print("=== constant'+src.split('print("=== constant')[1]
pre='''import numpy as np, pandas as pd
from scipy.optimize import least_squares
m=pd.read_csv(_os.path.join(_REPO,"metr_aeci.csv"),comment="#")
m=m[m.chart=="all_developers"].copy(); m["date"]=pd.to_datetime(m.date); m=m.sort_values("date")
best=-1;R=[]
for _,r in m.iterrows():
    if r.aeci>best: R.append(r); best=r.aeci
f=pd.DataFrame(R); import sys
if len(sys.argv)>1: f=pd.concat([f,pd.DataFrame([dict(model="Model 5",date=pd.Timestamp("2026-11-10"),aeci=float(sys.argv[1]))])])
print(len(f),"points, last",f.iloc[-1].model,f.iloc[-1].aeci)
'''
exec(pre+body)
