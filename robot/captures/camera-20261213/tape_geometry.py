"""Camera height, pitch and floor coverage per arm pose, from frames of the taped floor.

The floor had two tape lines lengthwise, 0.3 m either side of the robot's axis. Their vanishing
point gives the horizon (so pitch), and their spacing in a row gives the depth there (z = F*0.6/dx),
from which the camera height follows. F is calibrated on the rest-pose frame against tape strips
across the floor at known distances (far edges at 1.0, 1.5, 2.0, 2.5 m from the lens).

    python tape_geometry.py calibrate calibration_stand.jpg   # prints the distance error per F
    python tape_geometry.py poses FRAME...                    # 640x480 frames, e.g. sweep_*.jpg
"""
import sys

import cv2
import numpy as np


CY = 240


def tape(path):
    """Tape pixels: brighter and less saturated than their neighbourhood."""
    im = cv2.imread(path)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    S, V = hsv[..., 1], hsv[..., 2]
    m = ((V > cv2.blur(V, (61, 61)) + 12) & (S < cv2.blur(S, (61, 61)) - 8)).astype(np.uint8)
    return im, cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 5), np.uint8))


def floor_mask(img):
    """The floor-coloured region connected to the patches beside the claws (to drop tape-like furniture edges)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    h=img.shape[0]
    patch = np.concatenate([lab[h-80:h-40, 60:220].reshape(-1, 3), lab[h-80:h-40, 420:580].reshape(-1, 3)])
    mu, cov = patch.mean(0), np.cov(patch.T) + np.eye(3) * 4
    diff = lab - mu
    dist = np.einsum('hwi,ij,hwj->hw', diff, np.linalg.inv(cov), diff)
    f=(dist<25).astype(np.uint8)
    f=cv2.morphologyEx(f,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
    n,lab2,st,_=cv2.connectedComponentsWithStats(f)
    if n>1:
        big=1+np.argmax(st[1:,4]); f=(lab2==big).astype(np.uint8)
    return f
def side_lines(path):
    im,m=tape(path)
    m[360:,200:460]=0
    floor=floor_mask(im)
    m=m*floor
    segs=cv2.HoughLinesP(m*255,1,np.pi/360,40,minLineLength=50,maxLineGap=12)
    if segs is None: return None
    L,R=[],[]
    for x1,y1,x2,y2 in segs.reshape(-1,4):
        if y1==y2: continue
        b=(x2-x1)/(y2-y1); ang=np.degrees(np.arctan2(abs(y2-y1),abs(x2-x1)))
        if not 20<ang<75: continue
        if floor[(y1+y2)//2,(x1+x2)//2]==0: continue
        ln=np.hypot(x2-x1,y2-y1)
        (L if b<0 else R).append((ln,x1,y1,x2,y2))
    if not L or not R: return None
    def fit(S):
        S=sorted(S,reverse=True)[:4]; ys=[];xs=[]
        for ln,x1,y1,x2,y2 in S:
            t=np.linspace(0,1,10); ys+=list(y1+t*(y2-y1)); xs+=list(x1+t*(x2-x1))
        return np.polyfit(ys,xs,1), min(min(s[2],s[4]) for s in S), max(max(s[2],s[4]) for s in S)
    return fit(L),fit(R)
def geometry(path,F,W=0.6):
    r=side_lines(path)
    if r is None: return None
    (bl,l0,l1),(br,r0,r1)=r
    yv=(br[1]-bl[1])/(bl[0]-br[0])
    th=np.arctan((CY-yv)/F)
    out=[]
    for y in np.arange(max(l0,r0),min(l1,r1),5):
        dx=np.polyval(br,y)-np.polyval(bl,y)
        if dx<=0: continue
        z=F*W/dx; a=(y-CY)*z/F
        # h cos - d sin = a ; d cos + h sin = z
        d=z*np.cos(th)-a*np.sin(th); h=a*np.cos(th)+z*np.sin(th)
        out.append((y,d,h))
    return yv,np.degrees(th),np.array(out)
def floor_distance(y, h, pitch, F):
    a = np.arctan((y - CY) / F) + pitch
    return h / np.tan(a) if a > 0 else np.inf

def calibrate(path):
    known = [(379, 1.0), (316, 1.5), (283, 2.0), (262, 2.5)]
    for F in range(420, 621, 20):
        yv, th, o = geometry(path, F)
        err = [np.interp(y, o[:, 0], o[:, 1]) - (d - 0.025) for y, d in known if o[0, 0] <= y <= o[-1, 0]]
        print(F, 'horizon %.0f pitch %.1f h=%.3f' % (yv, th, np.median(o[:, 2])), 'err', np.round(err, 3))

def poses(paths, F=505.0):
    for p in paths:
        g = geometry(p, F)
        if g is None:
            print(p, 'no tape lines found'); continue
        yv, th, o = g
        h, t = np.median(o[:, 2]), np.radians(th)
        res = [abs(F * (np.tan(np.arctan(h / (D * 1.01)) - t) - np.tan(np.arctan(h / D) - t))) for D in (2.0, 3.0)]
        print(f'{p}: h={h:.3f} m pitch={th:.1f}° horizon row {yv:.0f}; nearest floor: sides '
              f'{floor_distance(479, h, t, F):.2f} m, centre (above the claws) {floor_distance(375, h, t, F):.2f} m; '
              f'rows per 1% of distance at 2 m {res[0]:.2f}, at 3 m {res[1]:.2f}')

if __name__ == '__main__':
    if sys.argv[1] == 'calibrate':
        calibrate(sys.argv[2])
    else:
        poses(sys.argv[2:])
