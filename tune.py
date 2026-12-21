import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_prep import load_split
from pipeline import vesselness, metrics, remove_small_components
from skimage.filters import threshold_otsu
from skimage.morphology import opening, disk
if len(sys.argv) == 1:
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "archive", "DRIVE")
elif len(sys.argv) == 2:
    root = sys.argv[1]
else:
    raise SystemExit("Cach dung: python tune.py [thu_muc_DRIVE]")
tr=load_split(root,"training"); V=[]
if not tr:
    raise SystemExit(f"Khong tim thay anh training trong: {root}")
for it in tr:
    v,fi=vesselness(it['rgb'],it['fov']); v=v/(v[fi].max()+1e-9); V.append((np.sqrt(v),fi,v))
def seg(s,fi,t,ms):
    m=(s>t)&fi; m=opening(m,disk(1)); return remove_small_components(m,ms)
fac=[0.3,0.4,0.5,0.6,0.7,0.8,1.0]; ms_list=[30,60,100]
def avg(idx,f,ms):
    d=[]
    for i in idx:
        s,fi,v=V[i]; t=threshold_otsu(s[fi])*f
        d.append(metrics(seg(s,fi,t,ms),tr[i]['gt'],v,tr[i]['fov'])['Dice'])
    return np.mean(d)
A=list(range(0,20,2)); B=list(range(1,20,2))
best=max(((avg(A,f,ms),f,ms) for f in fac for ms in ms_list))
print("Tune tren nhom A (10 anh): best Dice=%.4f factor=%.1f min_size=%d"%best)
for f in fac: print(" f=%.1f A=%.4f B=%.4f"%(f,avg(A,f,60),avg(B,f,60)))
_,f,ms=best
print("Kiem tra tren nhom B (10 anh): Dice=%.4f"%avg(B,f,ms))
