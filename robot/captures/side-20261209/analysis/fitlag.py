import json, sys, numpy as np
P=0.04
def fit(p):
    L=json.load(open(p))['log'][5:]
    r=np.array([e[1] for e in L],float); c=np.array([e[2] for e in L],float)
    out={}
    for j,n in enumerate(["coxa","femur","tibia"]):
        best=[]
        for i in range(j,18,3):
            errs=[]
            for tau in np.arange(0.02,0.4,0.01):
                for d in range(0,4):
                    a=1-np.exp(-P/tau); y=np.zeros(len(c)); y[0]=r[0,i]
                    for k in range(1,len(c)): y[k]=y[k-1]+a*(c[k-1-d if k-1-d>=0 else 0,i]-y[k-1])
                    # only fresh reads: servo i is read at periods k with k%2==i%2
                    ks=np.arange(len(c)); m=(ks%2)==(i%2)
                    e=np.sqrt(np.mean((y[m]-r[m,i])**2)); errs.append((e,tau,d))
            e,tau,d=min(errs); best.append((tau,d,e, np.std(r[:,i])))
        b=np.array(best); out[n]=b
        print("  %-5s tau %s  delay(periods) %s  rms/std %.2f"%(n, np.round(b[:,0],2), b[:,1].astype(int), np.mean(b[:,2]/b[:,3])))
for p in sys.argv[1:]:
    print(p.split('/')[-1]); fit(p)
