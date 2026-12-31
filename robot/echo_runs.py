"""Exp357. Predict a short return with and without the previous recorded bit."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from robot import echo_clock, gap_replay, guard_report, low_echo, mat_echo
from robot.mat_replay import write

ARMS = ("rate", "beam", "previous", "both")
PAIRS = tuple(str(i) for i in range(1, 7))


def series(rows, high, rim, valid):
    beam = np.where(mat_echo.short(high), 1, np.where(mat_echo.short(rim), 2, 0))
    result = defaultdict(list)
    for row, cell in zip(rows, np.where(valid, beam, -1), strict=True):
        walk = result[row["walk"]]
        if int(row["tick"]) != len(walk) * echo_clock.EVERY:
            raise ValueError("missing or unordered sonar slot")
        walk.append((int(cell), int(0. < float(row["echo"]) < .6)))
    return result


def alignments(root):
    rows = guard_report.read(root / "exp350/samples.tsv")
    poses = guard_report.read(root / "exp312/poses.tsv")
    table = {(r["walk"], r["tick"], float(r["height"]), float(r["shift"])): r for r in poses}
    if len(rows) != 642 or len(table) != len(poses) or len(table) != len(rows) * len(low_echo.ALIGNMENTS):
        raise ValueError("incomplete poses")
    pitch = np.radians([float(r["pitch_deg"]) for r in rows])
    common = np.array([bool(int(r["common"])) for r in rows])
    masks = []
    for projection, shift in low_echo.ALIGNMENTS:
        group = [table[r["walk"], r["tick"], projection, shift] for r in rows]
        for key in ("time", "echo", "first"):
            np.testing.assert_array_equal([r[key] for r in rows], [r[key] for r in group])
        high, distance, bearing = np.array([low_echo.target(r) for r in group]).T
        rim = low_echo.predict(high, distance, bearing, *low_echo.PRIMARY, pitch)["rim"]
        valid = np.isfinite(high)
        masks.append(valid)
        if (projection, shift) == low_echo.ALIGNMENTS[0]:
            for values, key in ((high, "nod_high"), (rim, "nod_rim")):
                np.testing.assert_allclose(values, [float(r[key] or "nan") for r in rows], atol=1e-12, rtol=0.)
            yield "nominal", rows, series(rows, high, rim, valid)
            yield "common", rows, series(rows, high, rim, common)
        else:
            yield f"{projection:g}/{shift:+g}", rows, series(rows, high, rim, valid)
    np.testing.assert_array_equal(common, np.logical_and.reduce(masks))


def fit(walks):
    counts = np.zeros((3, 3, 2), dtype=int)
    for samples in walks:
        previous = None
        for cell, short in samples:
            if cell < 0:
                previous = None
                continue
            counts[cell, 2, short] += 1
            if previous is not None:
                counts[cell, previous, short] += 1
            previous = short
    return counts


def probabilities(counts, arm):
    if arm in ("rate", "previous"):
        counts = np.broadcast_to(counts.sum(axis=0), counts.shape)
    p = (counts[:, :, 1] + 1.) / (counts.sum(axis=2) + 2.)
    if arm in ("rate", "beam"):
        p[:, :2] = p[:, 2:]
    return p


def generate(cells, p):
    """Marginal short, onset, first triple. States are lengths 0, 1, 2, 3+ of the current run."""
    state = None
    for cell in cells:
        if cell < 0:
            state = None
            yield None
            continue
        start, stay, initial = p[cell]
        if state is None:
            state = (1. - initial, initial, 0., 0.)
            yield initial, 0., 0.
            continue
        quiet, one, two, many = state
        onset, third = quiet * start, two * stay
        marginal = onset + (one + two + many) * stay
        state = (1. - marginal, onset, one * stay, third + many * stay)
        yield marginal, onset, third


def distribution(cells, p):
    """Exact total short count for an uninterrupted control recording."""
    initial = p[cells[0], 2]
    quiet, short = np.zeros((2, len(cells) + 1))
    quiet[0], short[1] = 1. - initial, initial
    for cell in cells[1:]:
        start, stay = p[cell, :2]
        next_short = start * quiet + stay * short
        quiet = (1. - start) * quiet + (1. - stay) * short
        short[1:] = next_short[:-1]
    return quiet + short


def score(samples, p):
    marginal = generate((cell for cell, _ in samples), p)
    run, actual, expected = 0, np.zeros(3, int), np.zeros(3)
    errors, forecasts = defaultdict(list), []
    previous = None
    for (cell, short), result in zip(samples, marginal, strict=True):
        if result is None:
            run, previous = 0, None
            forecasts.append((None, None))
            continue
        run = run + 1 if short else 0
        actual += (short, previous == 0 and short, run == 3)
        expected += result
        chance = p[cell, 2 if previous is None else previous]
        if previous is not None:
            loss = (chance - short) ** 2
            errors["next"].append(loss)
            errors["after_short" if previous else "after_quiet"].append(loss)
        errors["marginal"].append((result[0] - short) ** 2)
        forecasts.append((chance, result[0]))
        previous = short
    stats = dict(timed=len(errors["marginal"]), adjacent=len(errors["next"]), quiet=len(errors["after_quiet"]),
                 short=actual[0], onset=actual[1], triple=actual[2],
                 expected_short=expected[0], expected_onset=expected[1], expected_triple=expected[2])
    for key in ("next", "after_quiet", "after_short", "marginal"):
        stats[key] = mean(errors[key]) if errors[key] else None
    return stats, forecasts


def crossfit(root, traces, fits):
    for alignment, rows, walks in alignments(root):
        if set(walks) != {side + pair for side in "ab" for pair in PAIRS}:
            raise ValueError("incomplete pairs")
        for pair in PAIRS:
            counts = fit(w for name, w in walks.items() if name[1:] != pair)
            for cell, bucket in np.ndindex(counts.shape[:2]):
                fits.append(dict(alignment=alignment, excluded=pair, beam=cell, previous=bucket,
                                 quiet=counts[cell, bucket, 0], short=counts[cell, bucket, 1]))
            for side in "ab":
                name = side + pair
                part = [r for r in rows if r["walk"] == name]
                for arm in ARMS:
                    result, forecasts = score(walks[name], probabilities(counts, arm))
                    yield dict(alignment=alignment, pair=pair, walk=name, arm=arm, **result)
                    if alignment == "nominal":
                        for r, (cell, short), (chance, marginal) in zip(part, walks[name], forecasts, strict=True):
                            traces.append(dict(walk=name, tick=r["tick"], time=r["time"], echo=r["echo"],
                                               short=short, first=r["first"], beam=cell, arm=arm, next=chance,
                                               marginal=marginal))


def controls(root, traces):
    _, _, train = next(alignments(root))
    counts = fit(train.values())
    rows = guard_report.read(root / "exp350/slots.tsv")
    high = np.full(len(rows), 4.)
    rim = np.array([float(r["nod_rim"]) if r["walk"].startswith("disc-") else 4. for r in rows])
    samples = series(rows, high, rim, np.ones(len(rows), bool))
    if (len(samples) != 28 or {w for w in samples if not w.startswith("disc-")} != set(gap_replay.FREE)
            or {w for w in samples if w.startswith("disc-c0.5-")} != {"disc-c0.5-e100", "disc-c0.5-eauto"}):
        raise ValueError("unexpected controls")
    for name, walk in samples.items():
        group = "free" if name in gap_replay.FREE else "near" if name.startswith("disc-c0.5-") else "other"
        if group != "free" and len(walk) != 20:
            raise ValueError("incomplete taped repeat")
        for arm in ARMS:
            p = probabilities(counts, arm)
            result, forecasts = score(walk, p)
            mass = distribution([cell for cell, _ in walk], p)
            np.testing.assert_allclose([mass.sum(), mass @ np.arange(len(mass))], [1., result["expected_short"]])
            yield dict(group=group, walk=name, arm=arm, **result, low=mass[:6].sum(), high=mass[15:].sum())
            for i, ((cell, short), (chance, marginal)) in enumerate(zip(walk, forecasts, strict=True)):
                traces.append(dict(walk=name, tick=i * echo_clock.EVERY, short=short, beam=cell,
                                   arm=arm, next=chance, marginal=marginal))


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    traces, fits, slots = [], [], []
    scores = list(crossfit(root, traces, fits))
    checks = list(controls(root, slots))
    for name, rows in (("scores", scores), ("fits", fits), ("traces", traces), ("controls", checks), ("slots", slots)):
        write(out / f"{name}.tsv", rows)
    for arm in ARMS:
        group = [r for r in scores if r["arm"] == arm and r["alignment"] == "nominal"]
        print(arm, *(round(mean(r[k] for r in group if r[k] is not None), 5)
                     for k in ("next", "after_quiet", "after_short", "marginal")),
              *(round(sum(r[k] for r in group), 2) for k in ("expected_short", "expected_onset", "expected_triple")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="runs with exp312 and exp350")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.root, args.out)
