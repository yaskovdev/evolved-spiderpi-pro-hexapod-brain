import json, sys, numpy as np
def sim(tt, d, v, tau, step):
    # target filtered first-order (tau) then rate-limited (v rad/s), after dead time d; dt 1 ms
    t=np.arange(0,0.6,0.001); x=0.0; f=0.0; ys=[]
    for ti in t:
        tgt = step if ti>=d else 0.0
        f += (tgt-f)*min(1,0.001/tau) if tau>0 else (tgt-f)
        x += np.clip(f-x, -v*0.001, v*0.001); ys.append(x)
    return np.interp(tt,t,ys)/step
def data(t):
    r=np.array(t["reads"]); a,b=t["from"],t["to"]; res=[]
    for t0,x0,x1 in [(t["t_out"],a,b),(t["t_back"],b,a)]:
        m=(r[:,0]>=t0)&(r[:,0]<t0+0.6); res.append((r[m,0]-t0,(r[m,1]-x0)/(x1-x0),abs(x1-x0)))
    return res
D=json.load(open(sys.argv[1]))
keys=sys.argv[2:]
best=None
for d in np.arange(0.0,0.07,0.005):
  for v in np.radians(np.arange(120,500,20)):
    for tau in [0.001,0.01,0.02,0.03,0.05,0.08,0.1,0.14]:
      e=0
      for k in keys:
        for tt,y,step in data(D[k]):
          e+=np.mean((sim(tt,d,v,tau,step)-y)**2)
      if best is None or e<best[0]: best=(e,d,v,tau)
e,d,v,tau=best
print("dead %.0f ms, speed %.0f deg/s (60 deg in %.2f s), tau %.3f s, rms %.3f"%(d*1e3,np.degrees(v),np.radians(60)/v,tau,np.sqrt(e/len(keys)/2)))
