"""
Which senses a walking brain uses: its fitness in the model (walker.Walker.episode, 16 seeds, 8 s) with groups of its
inputs held fixed, the joints at the stand, gravity level, the gyro still. A brain that loses nothing without a sense
does not use it (gait4 used none: a pattern generator).

    python -m spider.senses_used gaits/omni5.npz [omni|turn|walk]
"""
import sys, numpy as np
from multiprocessing import Pool
from spider import walker, brains
path = sys.argv[1]; task = sys.argv[2] if len(sys.argv) > 2 else "omni"
z = np.load(path, allow_pickle=True)
kind = str(z["brain"]) if "brain" in z.files else "flat"; hidden = int(z["hidden"]); params = z["params"]
BASE = brains.BRAINS[kind]
GROUPS = {"none": [], "joints": ["joints"], "imu": ["gravity", "spin"], "gravity": ["gravity"], "spin": ["spin"],
          "all": ["joints", "gravity", "spin"]}
def job(arg):
    which, seed = arg
    base = BASE
    def wrapped(p, h):
        b = base(p, h)
        def call(x):
            x = x.copy()
            if "joints" in GROUPS[which]: x[2:20] = 0.0
            if "gravity" in GROUPS[which]: x[20:23] = (0.0, 0.0, -1.0)
            if "spin" in GROUPS[which]: x[23:26] = 0.0
            return b(x)
        return call
    walker.BRAINS[kind] = wrapped
    w = walker.Walker()
    return which, w.episode(params, hidden, seed, 8.0, kind=kind, task=task)
if __name__ == "__main__":
    seeds = range(1000001, 1000017)
    with Pool(4) as pool:
        res = pool.map(job, [(g, s) for g in GROUPS for s in seeds])
    for g in GROUPS:
        v = [r for w, r in res if w == g]
        print(f"{g:8} {np.mean(v):.3f} ± {np.std(v) / 4:.3f}")
