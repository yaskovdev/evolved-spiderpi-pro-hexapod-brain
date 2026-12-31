"""Exp411. Cover parts of an old camera image without changing its detector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np

from robot import guard_report, lie_check, mat_detector, repeat_views, start_views
from robot.mat_replay import write
from spider import landing

COLOURS = dict(black=(25, 25, 25), brown=(60, 90, 120))
WIDTHS = (.25, .5, .75)
OFFSETS = (0., -.2, .2, -.3, .3, -.5, .5, -.9, .9)


def patch(frame):
    """Use the original green component, not the peak found by the detector under test."""
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(lie_check.green_mask(frame))
    h, w = labels.shape
    for j in np.argsort(-boxes[:, 4]):
        x, y, width, height, area = boxes[j]
        if (j and area >= 300 and min(width, height) >= 12 and x > 0 and y > 0
                and x + width < w and y + height < h):
            return x + width / 2, width, np.count_nonzero(labels == j, axis=0)
    return None


def strip(centre, diameter, width, offset, columns):
    middle = centre + diameter * offset
    lo, hi = np.clip(np.rint(middle + np.array([-.5, .5]) * diameter * width), 0, columns).astype(int)
    return lo, hi


def masks(frame, source, original, box):
    centre, diameter, pixels = box
    for width, offset in product(WIDTHS, OFFSETS):
        lo, hi = strip(centre, diameter, width, offset, frame.shape[1])
        fraction = 1. - pixels[lo:hi].sum() / pixels.sum() if pixels is not None else None
        for colour, bgr in COLOURS.items():
            altered = frame.copy()
            altered[:, lo:hi] = bgr
            found = start_views.detect(altered)
            v = start_views.vector(found)
            error = None if v is None or original is None else np.linalg.norm(v - original)
            yield dict(**source, colour=colour, width=width, offset=offset, lo=lo, hi=hi,
                       ray=int(not lo <= centre < hi), fraction=fraction, raw=int(found is not None),
                       usable=int(v is not None), shift=error, kept=int(error is not None and error <= landing.DISC))


def replay(job):
    path, expected = job
    cv2.setNumThreads(1)
    with np.load(path) as z:
        times = z["times"] - json.loads(str(z["meta"]))["start"]
    clocks = {p: repeat_views.clock(times, p) for p in repeat_views.PHASES}
    chosen = set(np.concatenate(list(clocks.values())))
    frames = {i: f for i, f in enumerate(mat_detector.frames_of(path)) if i in chosen}
    control = path.stem in start_views.CONTROLS
    visible = not control and repeat_views.chance(path.stem) > 0.
    sources, comparisons = [], []
    for phase, indices in clocks.items():
        for step, i in enumerate(indices):
            ref = expected.pop((phase, step))
            frame = frames[i]
            found = start_views.detect(frame)
            original = start_views.vector(found)
            if (int(ref["frame"]) != i or float(ref["time"]) != times[i] or found != start_views.read_view(ref)
                    or int(ref["usable"]) != (original is not None)):
                raise ValueError(f"changed parent reading: {path.stem} frame {i}")
            box = (frame.shape[1] / 2, 100, None) if control else patch(frame)
            centre, diameter, pixels = box or (None, None, None)
            row = dict(film=path.stem, phase=phase, step=step, frame=i, visible=int(visible), control=int(control),
                       centre=centre, diameter=diameter, area=None if pixels is None else pixels.sum(),
                       parent_raw=int(found is not None), parent=int(original is not None))
            sources.append(row)
            if box is not None:
                comparisons.extend(masks(frame, row, original, box))
    if expected:
        raise ValueError("unmatched reference readings")
    return sources, comparisons


def summarize(rows):
    for phase, colour in product(repeat_views.PHASES, COLOURS):
        batch = [r for r in rows if r["phase"] == phase and r["colour"] == colour]
        for width in (None, *WIDTHS):
            selected = [r for r in batch if r["visible"] and (width is None or r["width"] == width)]
            matched = [r for r in selected if r["parent"]]
            places = np.array([r["film"].rsplit("-", 1)[0] for r in matched])
            targets = np.array([r["kept"] for r in matched], bool)
            visible = np.array([r["fraction"] for r in matched])
            predictions = dict(ray=np.array([r["ray"] for r in matched], bool), half=visible >= .5,
                               quarter=visible >= .25, threequarters=visible >= .75)
            errors = {k: v != targets for k, v in predictions.items()}
            for rule, values in errors.items():
                base = errors["ray"]
                rates = [(values[places == p].mean(), base[places == p].mean()) for p in np.unique(places)]
                yield dict(phase=phase, colour=colour, width=width or "all", rule=rule,
                           n=len(values), places=len(rates), kept=targets.sum(),
                           false_veto=(values & targets).sum(), false_permit=(values & ~targets).sum(),
                           error=np.mean([v for v, _ in rates]), better=sum(v < b for v, b in rates),
                           worse=sum(v > b for v, b in rates),
                           new=sum(r["usable"] for r in selected if not r["parent"]),
                           controls=sum(r["usable"] for r in batch if r["control"]
                                        and (width is None or r["width"] == width)))


def main(reference, out, workers):
    expected = {}
    for r in guard_report.read(reference / "readings.tsv"):
        if float(r["pitch"]) == 19.:
            expected.setdefault(r["film"], {})[float(r["phase"]), int(r["step"])] = r
    paths = repeat_views.paths()
    if set(expected) != {p.stem for p in paths}:
        raise ValueError("wrong recordings")
    out.mkdir(exist_ok=True, parents=True)
    sources, comparisons = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch, rows in pool.map(replay, [(p, expected[p.stem]) for p in paths]):
            sources.extend(batch)
            comparisons.extend(rows)
    if len(sources) != 324:
        raise ValueError("incomplete frame clocks")
    write(out / "frames.tsv", sources)
    write(out / "masks.tsv", comparisons)
    write(out / "mask-summary.tsv", list(summarize(comparisons)))
    print(len(sources), "parent readings checked,", len(comparisons), "masked frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="exp327 with readings.tsv")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.reference, args.out, args.workers)
