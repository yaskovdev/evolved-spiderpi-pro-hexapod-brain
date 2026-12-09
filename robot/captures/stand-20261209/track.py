import subprocess, sys, json, math
import numpy as np
from PIL import Image
W, H, S = 480, 270, 4          # downscaled frame, scale factor
MM = 1.04 * S                  # mm per downscaled pixel
def frames(path, fps=6):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps},scale={W}:{H}", "-f", "rawvideo",
                        "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(p, np.uint8).reshape(-1, H, W)
def mask(f):
    m = f < 70
    m[:, :28] = False                       # the box at the left edge
    m[int(780 / S):, :int(400 / S)] = False # the dark bar bottom-left
    return m
def crop(m, c, r=70):
    y, x = int(round(c[1])), int(round(c[0]))
    out = np.zeros((2 * r, 2 * r), bool)
    y0, x0 = y - r, x - r
    ys, xs = slice(max(y0, 0), min(y0 + 2 * r, H)), slice(max(x0, 0), min(x0 + 2 * r, W))
    out[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = m[ys, xs]
    return out
def rot(a, deg):
    return np.asarray(Image.fromarray(a.astype(np.uint8) * 255).rotate(deg, resample=Image.BILINEAR)) > 127
def track(path, start, fps=6, reverse=False):
    F = frames(path, fps)
    if reverse: F = F[::-1]
    out = []
    ref = None; prev = 0.0
    c = (start[0] * 1000 / MM, start[1] * 1000 / MM)
    yy, xx = np.mgrid[:H, :W]
    for i, f in enumerate(F):
        m0 = mask(f)
        if f.mean() < 60: continue      # dark frames while the exposure settles
        for _ in range(3):              # only the dark pixels near where the robot was
            m = m0 & ((xx - c[0]) ** 2 + (yy - c[1]) ** 2 < 75 ** 2)
            if m.sum() < 300: break
            ys, xs = np.nonzero(m); c = (xs.mean(), ys.mean())
        if m.sum() < 300: continue
        cm = crop(m, c)
        if ref is None: ref = cm; ang = 0.0
        else:
            # PIL rotates counterclockwise on screen; seen from above that is a left turn
            cands = np.arange(prev - 30, prev + 30.1, 1.0)
            sc = [np.logical_and(rot(ref, a), cm).sum() / np.logical_or(rot(ref, a), cm).sum() for a in cands]
            ang = float(cands[int(np.argmax(sc))])
        prev = ang
        out.append(((len(F) - 1 - i if reverse else i) / fps, c[0] * MM / 1000, c[1] * MM / 1000, ang, int(m.sum())))
    return out[::-1] if reverse else out
if __name__ == "__main__":
    res = {}
    pos = (0.567, 0.519)
    for name in sys.argv[1:]:
        if name == "back": pos = res["forward"][-1][1:3]
        if name == "turn-left": pos = (0.742, 0.62)
        if name == "forward": t = track(f"/tmp/rs/{name}.mov", (1.523, 0.41), reverse=True)
        else: t = track(f"/tmp/rs/{name}.mov", pos)
        pos = t[-1][1:3]
        res[name] = t
        a = np.array(t)
        print(name, "frames", len(a), "start (x,y,deg)", a[0, 1:4].round(3), "end", a[-1, 1:4].round(3),
              "moved %.3f m" % math.hypot(*(a[-1, 1:3] - a[0, 1:3])), "turned %.0f deg" % (a[-1, 3] - a[0, 3]), "dir %.0f deg" % math.degrees(math.atan2(-(a[-1,2]-a[0,2]), a[-1,1]-a[0,1])))
    json.dump(res, open("/tmp/rs/tracks.json", "w"))
