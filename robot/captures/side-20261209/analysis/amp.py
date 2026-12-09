import json,sys,numpy as np
import os; R=os.path.abspath(os.path.join(os.path.dirname(__file__),"../../../..")); sys.path.insert(0,R)
from spider.stock import CALIBRATION
def amps(f):
    L=json.load(open(f))['log']; n=len(L); L=L[n//4:]
    rd=np.array([e[1] for e in L],float); cm=np.array([e[2] for e in L],float)
    return rd.std(0)*0.24*2.83, cm.std(0)*0.24*2.83  # ~peak-to-peak deg for sine
for f in sys.argv[1:]:
    r,c=amps(f); print(f)
    for j,nm in enumerate(['coxa','femur','tibia']):
        print(f"  {nm:5s} read "+" ".join(f"{r[i*3+j]:5.1f}" for i in range(6))+" | cmd "+" ".join(f"{c[i*3+j]:5.1f}" for i in range(6)))
