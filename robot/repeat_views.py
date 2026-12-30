"""Exp327. A second of treading after a missed disc, measured on the fixed camera clock."""
import argparse
from functools import lru_cache
from itertools import combinations, product
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from robot import echo_clock, guard_report, mat_detector, mat_echo, start_views, target_search
from robot.mat_replay import write
from spider import forage2d, landing, mat_slam, world2d

PHASES = (.5, .25, .75)
PITCHES = (19., 16.9)
MODELS = ("independent", "rate", "previous")


def clock(times, phase):
    ticks = phase + np.arange(4)
    indices = np.searchsorted(times, ticks, side="right") - 1
    if (len(set(indices)) != 4 or indices[0] < 0 or not np.all(np.diff(times) > 0.)
            or (ticks - times[indices] > .2).any()):
        raise ValueError("missing or stale frame")
    return indices


def paths():
    films = sorted((echo_clock.CAPTURES / "disc-20261227").glob("disc-*.npz"))
    if len(films) != 22:
        raise ValueError("incomplete disc session")
    for name in start_views.CONTROLS:
        films.append(echo_clock.CAPTURES / "ranges-20261219" / f"{name}.npz")
    return films


def readings(path):
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        times = z["times"] - meta["start"]
    log = meta["log"]
    if path.stem.startswith("disc-") and any(any(r[5]) for r in log):
        raise ValueError("nonzero travel command")
    clocks = {phase: clock(times, phase) for phase in PHASES}
    selected = set(np.concatenate(list(clocks.values())))
    frames = {i: frame for i, frame in enumerate(mat_detector.frames_of(path)) if i in selected}
    for phase, indices in clocks.items():
        yaw = start_views.gyro(log, times[indices] - .1, 0.)
        for pitch in PITCHES:
            for k, i in enumerate(indices):
                found = mat_detector.detect(frames[i], .39, pitch)
                angle, distance, score = found or (None, None, None)
                yield dict(film=path.stem, phase=phase, pitch=pitch, step=k, frame=i, time=times[i], yaw=yaw[k],
                           angle=angle, distance=distance, score=score, usable=int(start_views.vector(found) is not None))


@lru_cache(maxsize=None)
def chance(name):
    """Marginalise the simulator's measurement gate, including the near limit along the camera axis."""
    x, y = mat_echo.placement(name)
    x += world2d.SONAR_X - forage2d.CAMERA_X
    a, d = math.atan2(y, x), math.hypot(x, y)
    if not forage2d.in_mat_sight(a, d):
        return 0.
    sigma = math.radians(4.)
    far = ndtr((forage2d.REACH / d - 1.) / .08)

    def integrand(z):
        near = forage2d.MAT_NEAR / math.cos(a + sigma * z)
        return math.exp(-.5 * z * z) / math.sqrt(math.tau) * (far - ndtr((near / d - 1.) / .08))

    lo, hi = (-forage2d.FIELD - a) / sigma, (forage2d.FIELD - a) / sigma
    return target_search.DETECT * quad(integrand, lo, hi)[0]


def sequence(frames):
    film = frames[0]["film"]
    if [int(f["step"]) for f in frames] != list(range(4)) or len({f["frame"] for f in frames}) != 4:
        raise ValueError("incomplete sequence")
    disc = film.startswith("disc-")
    place, exposure = film.rsplit("-", 1) if disc else (film, "control")
    p = chance(film) if disc else 0.
    obs = [start_views.read_view(r) for r in frames]
    views = [start_views.vector(v) for v in obs]
    usable = [int(v is not None) for v in views]
    if usable != [int(r["usable"]) for r in frames]:
        raise ValueError("inconsistent sighting cut")
    gaps = [start_views.disagreement(views[i], views[j], float(frames[j]["yaw"]) - float(frames[i]["yaw"]))
            for i, j in combinations(range(4), 2)]
    return dict(film=film, place=place, exposure=exposure, pitch=float(frames[0]["pitch"]),
                phase=float(frames[0]["phase"]), visible=int(p > 0), independent=p,
                raw=sum(v is not None for v in obs), usable=sum(usable), pattern="".join(map(str, usable)),
                pair=int(min(gaps) <= mat_slam.MERGE), close=int(min(gaps) <= landing.DISC))


def forecasts(sequences):
    for row in sequences:
        other = [r["pattern"] for r in sequences if r["place"] != row["place"] and r["exposure"] == row["exposure"]]
        training = [(int(a), int(b)) for pattern in other for a, b in zip(pattern, pattern[1:])]
        rate = (1 + sum(b for _, b in training)) / (2 + len(training))
        for k in range(1, 4):
            last, actual = map(int, row["pattern"][k - 1:k + 1])
            same = [b for a, b in training if a == last]
            yield dict(film=row["film"], place=row["place"], exposure=row["exposure"], pitch=row["pitch"],
                       phase=row["phase"], step=k, last=last, actual=actual, independent=row["independent"],
                       rate=rate, previous=(1 + sum(same)) / (2 + len(same)))


def summary(sequences, predictions, exposure):
    films = [r for r in sequences if exposure in ("all", r["exposure"])]
    test = [r for r in predictions if exposure in ("all", r["exposure"])]
    counts = dict(exposure=exposure, pitch=films[0]["pitch"], phase=films[0]["phase"], n=len(films),
                  raw=sum(r["raw"] for r in films), usable=sum(r["usable"] for r in films),
                  pair=sum(r["pair"] for r in films), close=sum(r["close"] for r in films),
                  blank=sum(not r["usable"] for r in films), expected=sum((1 - r["independent"])**4 for r in films))
    for last in (0, 1):
        part = [r for r in test if r["last"] == last]
        counts.update({f"after{last}": len(part), f"places{last}": len({r["place"] for r in part}),
                       f"seen{last}": sum(r["actual"] for r in part), f"predicted{last}": sum(r["independent"] for r in part)})
    return dict(**counts, **{m: np.mean([(r["actual"] - r[m])**2 for r in test]) for m in MODELS})


def report(out, measured):
    out.mkdir(parents=True, exist_ok=True)
    if not measured:
        cv2.setNumThreads(1)
        write(out / "readings.tsv", [r for path in paths() for r in readings(path)])
    groups = {}
    for r in guard_report.read(out / "readings.tsv"):
        groups.setdefault((float(r["pitch"]), float(r["phase"]), r["film"]), []).append(r)
    series = [sequence(batch) for batch in groups.values()]
    predictions, totals = [], []
    for pitch, phase in product(PITCHES, PHASES):
        films = [r for r in series if r["pitch"] == pitch and r["phase"] == phase]
        visible = [r for r in films if r["visible"]]
        if len(films) != 27 or len(visible) != 16 or len({r["place"] for r in visible}) != 8:
            raise ValueError("unexpected recordings or field of view")
        test = list(forecasts(visible))
        predictions.extend(test)
        totals.extend(summary(visible, test, exposure) for exposure in ("all", "e100", "eauto"))
        print(totals[-3])
    for name, table in (("sequences", series), ("forecasts", predictions), ("summary", totals)):
        write(out / f"{name}.tsv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--measured", action="store_true", help="use the published readings instead of the camera films")
    args = parser.parse_args()
    report(args.out, args.measured)
