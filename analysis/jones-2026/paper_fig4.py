import os as _os
_HERE=_os.path.dirname(_os.path.abspath(__file__))
_REPO=_os.path.abspath(_os.path.join(_HERE,"..",".."))
_PDF=_os.environ.get("JONES_PDF",_os.path.join(_HERE,"paper.pdf"))
import fitz, numpy as np, datetime as dt
pg=fitz.open(_PDF)[11]
ds=pg.get_drawings()
yt=sorted([(d["rect"].y0+d["rect"].y1)/2 for d in ds if 2<d["rect"].width<2.4 and d["rect"].height<2.4],reverse=True)
a,b=np.polyfit(yt,np.arange(120,201,10),1)
xt=sorted([d["rect"].x0 for d in ds if d["rect"].width<0.6 and 1<d["rect"].height<8])
print("xticks",[round(x,1) for x in xt])
td=[dt.date(2024,1,1),dt.date(2024,7,1),dt.date(2025,1,1),dt.date(2025,7,1),dt.date(2026,1,1),dt.date(2026,7,1),dt.date(2027,1,1)]
o=[d.toordinal() for d in td]
X=lambda x: dt.date.fromordinal(int(round(np.interp(x,xt,o))))
for d in ds:
    r=d["rect"]
    if 2.5<r.width<8 and 2.5<r.height<8: print("pt",X((r.x0+r.x1)/2),round(np.polyval([a,b],(r.y0+r.y1)/2),2),d.get("fill"))
for w in pg.get_text("words"):
    if w[4] in ("Model","4","7") and w[1]<200: print("label",w[4],X(w[0]),X(w[2]),round(np.polyval([a,b],(w[1]+w[3])/2),1))
