import json, math, numpy as np
d=json.load(open('calib.json')); w=json.load(open('calib-walk.json'))
bz=w['gyro_bias'][2]
ts=np.array([r[0] for r in w['log']]); gz=np.array([r[3][5] for r in w['log']])-bz
yaw=np.concatenate([[0],np.cumsum(gz[1:]*np.diff(ts))])
s=np.array([(t-d['start'], x[0][1], x[0][2]) for t,x,c in d['tags'] if x])
t, braw, draw = s.T
f62=320/math.tan(math.radians(31)); xpix=-f62*np.tan(braw)
def model(p, o):
    fov, X, Y, vx, vy, cx = p
    f=320/math.tan(math.radians(fov/2))
    psi=np.radians(np.interp(t-o, ts, yaw, left=0, right=yaw[-1]))
    tt=np.clip(t-o,0,None)
    rx, ry = vx*tt, vy*tt  # robot centre drift (world)
    cxw=rx+cx*np.cos(psi); cyw=ry+cx*np.sin(psi)
    vxw, vyw = X-cxw, Y-cyw
    bx=np.cos(psi)*vxw+np.sin(psi)*vyw; by=-np.sin(psi)*vxw+np.cos(psi)*vyw
    bpred=np.arctan2(by,bx); dpred=np.hypot(bx,by)
    bmeas=-np.arctan2(xpix,f); dmeas=draw*np.hypot(f,xpix)/np.hypot(f62,xpix)
    return np.concatenate([(bpred-bmeas)/np.radians(0.5), (dpred-dmeas)/0.01])
best=None
for o in np.arange(2.6,4.6,0.1):
  for cx0 in (0.05,0.15,0.25):
    p=np.array([70.0,0.6,-0.1,0.0,0.0,cx0])
    for it in range(60):
        r=model(p,o); J=np.zeros((len(r),len(p)))
        for k in range(len(p)):
            q=p.copy(); q[k]+=1e-5*max(1,abs(p[k])); J[:,k]=(model(q,o)-r)/(q[k]-p[k])
        step=np.linalg.lstsq(J,-r,rcond=None)[0]; p=p+0.7*step
    c=(model(p,o)**2).sum()
    if best is None or c<best[0]: best=(c,o,p)
c,o,p=best
print(f"cost {c:.1f} offset {o:.1f}s fov {p[0]:.1f} tag ({p[1]:.3f},{p[2]:.3f}) drift ({p[3]*1000:.1f},{p[4]*1000:.1f}) mm/s camera ahead of turn centre {p[5]:.3f} m")
r=model(p,o); n=len(t); print("rms bearing deg", round(float(np.sqrt((r[:n]**2).mean()))*0.5,2), "rms distance cm", round(float(np.sqrt((r[n:]**2).mean())),2))
# fov fit by bearings only vs by distances only
for fov in (62,66,70,73,76,80):
    pp=p.copy(); pp[0]=fov
    for it in range(40):
        r=model(pp,o); J=np.zeros((len(r),5))
        for k in range(1,6):
            q=pp.copy(); q[k]+=1e-5; J[:,k-1]=(model(q,o)-r)/1e-5
        pp[1:]+=0.7*np.linalg.lstsq(J,-r,rcond=None)[0]
    r=model(pp,o); print(fov, "bearing rms", round(float(np.sqrt((r[:n]**2).mean()))*0.5,2), "dist rms", round(float(np.sqrt((r[n:]**2).mean())),2), "cam", round(pp[5],3))
