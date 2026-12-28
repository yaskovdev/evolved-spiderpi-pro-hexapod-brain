import sys, numpy as np
from spider import pose_fix, planner2d
rec = {"t": [], "walls": [], "look": [], "true": [], "pos": [], "alive": []}
orig = pose_fix.PoseFix.__call__
def call(self, o):
    if "walls" in o:
        rec["t"].append(float(o["time"])); rec["walls"].append(np.asarray(o["walls"], float))
        rec["look"].append(np.asarray(o["heading"]) + np.asarray(o.get("pan", 0.0)))
        rec["true"].append(o["truth"]["heading"] + np.asarray(o.get("pan", 0.0)))
        rec["pos"].append(np.asarray(o["truth"]["pos"], float)); rec["alive"].append(np.asarray(o["alive"], bool))
    return orig(self, o)
pose_fix.PoseFix.__call__ = call
pose_fix.GAIN = 0.0
OUT = sys.argv[1]
sys.argv = ["planner2d"] + sys.argv[2:]
try: planner2d.main()
finally: np.savez(OUT, **{k: np.array(v) for k, v in rec.items()})
