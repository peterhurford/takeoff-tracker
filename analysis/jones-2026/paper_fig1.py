import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import fitz, numpy as np, datetime as dt
doc=fitz.open(_PDF); pg=doc[1]
ticks=sorted([(d["rect"].y0+d["rect"].y1)/2 for d in pg.get_drawings() if 2<d["rect"].width<2.3 and d["rect"].height<2.3],reverse=True)
yv=np.arange(110,201,10); a,b=np.polyfit(ticks,yv,1); print("y fit resid",np.abs(np.polyval([a,b],ticks)-yv).max())
# x: tick marks near axis? list thin vertical lines
for d in pg.get_drawings():
    r=d["rect"]
    if r.width<0.6 and 1<r.height<8: print("xtick?",round(r.x0,2),round(r.y0,1),round(r.height,1))
pts=[]
for d in pg.get_drawings():
    r=d["rect"]
    if 4.5<r.width<5.5 and len(d["items"])==8:
        pts.append(((r.x0+r.x1)/2,(r.y0+r.y1)/2,"hollow" if d["fill"]==(1.0,1.0,1.0) else "filled",d["fill"]))
for x,y,k,c in sorted(pts): print(round(x,2),round(np.polyval([a,b],y),2),k,tuple(round(v,2) for v in c))
tx=[140.13,194.86,250.19,304.62,359.95,414.38,469.71]
td=[dt.date(2024,1,1),dt.date(2024,7,1),dt.date(2025,1,1),dt.date(2025,7,1),dt.date(2026,1,1),dt.date(2026,7,1),dt.date(2027,1,1)]
ords=[d.toordinal() for d in td]
print("px/day per half-year:",[round((tx[i+1]-tx[i])/(ords[i+1]-ords[i]),4) for i in range(6)])
for x,y,k,c in sorted(pts):
    o=np.interp(x,tx,ords); print(dt.date.fromordinal(int(round(o))), round(np.polyval([a,b],y),2), k)
