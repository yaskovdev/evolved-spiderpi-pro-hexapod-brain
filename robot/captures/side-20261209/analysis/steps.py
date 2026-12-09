import json, sys, numpy as np
def analyse(t):
    r=np.array(t["reads"]); a,b=t["from"],t["to"]; d=b-a
    out=[]
    for t0,x0,x1 in [(t["t_out"],a,b),(t["t_back"],b,a)]:
        m=(r[:,0]>=t0)&(r[:,0]<t0+0.6); tt=r[m,0]-t0; y=(r[m,1]-x0)/(x1-x0)
        def cross(f):
            i=np.argmax(y>=f); return tt[i] if (y>=f).any() else np.nan
        dead=cross(0.05); t63=cross(0.63); t90=cross(0.9)
        final=np.median(y[tt>0.4]); over=y.max()
        out.append((dead,t63,t90,final,over))
    o=np.array(out).mean(0)
    return "dead %4.0f ms  63%% %4.0f ms  90%% %4.0f ms  final %.2f  peak %.2f  (step %.0f°)"%(o[0]*1e3,o[1]*1e3,o[2]*1e3,o[3],o[4],np.degrees(d))
for p in sys.argv[1:]:
    print("==",p); d=json.load(open(p))
    for k,t in d.items(): print("  %-17s"%k, analyse(t))
