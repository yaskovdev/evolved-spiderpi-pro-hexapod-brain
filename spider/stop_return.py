"""Exp289 and exp290: compare local stopping rules on identical approaches to a round mat."""
import argparse
from pathlib import Path

import numpy as np

from robot.mat_replay import write
from spider import fast_reflex, forage2d, gaze_return, guard_return, local_mat, planner2d
from spider.landing import overlap

SEEDS = range(289000, 289512)
VIEWS = {"forward": "full", "glance": "glance_hold"}
RULES = {"face2": (0.02, True), "free2": (0.02, False), "face10": (0.10, True), "free10": (0.10, False)}


def batch(deadline):
    if deadline:
        return range(290000, 290512), ("face2", "face10", "deadline")
    return SEEDS, tuple(RULES)


def rule(radius, face):
    def ready(vector, turn):
        close = np.linalg.norm(vector, axis=1) < radius
        return close & (np.abs(planner2d.wrap(turn)) < fast_reflex.FACE_OK) if face else close
    return ready


def first_overlap(track):
    """At decision times, including the instant the robot lies down. For scoring only."""
    delta = [3., 0.] - track["pos"]
    body = forage2d.turned(delta.reshape(-1, 2), -track["yaw"].ravel()).reshape(delta.shape)
    inside = overlap(body) >= 0.
    return np.where(inside.any(axis=0), inside.argmax(axis=0), -1)


def same_approach(reference, track):
    # All relaxed rules include the original one, so none can stop later than the reference.
    asleep = track["asleep"]
    if np.any(reference["asleep"] & ~asleep):
        raise ValueError("a relaxed stop was later")
    through = np.ones_like(asleep)
    through[1:] = ~asleep[:-1]
    earlier = through & asleep & ~reference["asleep"]
    if np.any(earlier & ~track["use"]):
        raise ValueError("early stop without a local target")
    for k in ("pos", "yaw", "use", "target", "seen", "echo", "walls"):
        np.testing.assert_array_equal(track[k][through], reference[k][through], err_msg=k)
    for k in ("command", "push", "blows"):
        np.testing.assert_array_equal(track[k][~asleep], reference[k][~asleep], err_msg=k)
    return earlier.any(axis=0)


def audit_stop(row, reference_seen):
    """Only the scorer can see what the original walk would have measured after an early stop."""
    row.update(age=None, later=0)
    if not row["earlier"]:
        return
    t = row["lay"]
    last = np.flatnonzero(reference_seen[:t + 1])[-1]
    row.update(age=int(t - last), later=int(reference_seen[t + 1:].any()))
    if row["arm"] == "deadline":
        extended = row["view"] == "glance" and last <= row["stop"]
        if row["age"] != local_mat.WINDOW + (gaze_return.PAUSE if extended else 0):
            raise ValueError(f"premature or expired stop on seed {row['seed']}")


def compare(seeds, layout, slip, view, table, directory, *, deadline=False):
    rows = []
    for name in batch(deadline)[1]:
        settings = RULES["face10" if name == "deadline" else name]
        stop = None if name == "face2" else rule(*settings)
        sample, track = gaze_return.returns(seeds, layout, VIEWS[view], slip, table, guard="narrow",
                                            local_stop=stop, at_expiry=name == "deadline")
        if name == "face2":
            reference = track
        earlier = same_approach(reference, track)
        entry = first_overlap(track)
        for i, r in enumerate(sample):
            r.update(arm=name, view=view, earlier=int(earlier[i]), entry=int(entry[i]),
                     arrived=int(entry[i] >= 0), left=int(entry[i] >= 0 and not r["belly"]),
                     timeout=int(r["lay"] is None))
            if deadline:
                audit_stop(r, reference["seen"][:, i])
        np.savez_compressed(directory / f"{layout}-{slip}-{view}-{name}.npz", **track)
        rows.extend(sample)
        print(layout, slip, view, name, {k: sum(r[k] for r in sample) for k in ("earlier", "left", "clean", "pad3")})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="exp281 measurements.npz")
    parser.add_argument("out", type=Path)
    parser.add_argument("--deadline", action="store_true", help="exp290: relax range only just before expiry")
    args = parser.parse_args()
    gaze_return.check_camera(parser)
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.measurements) as data:
        table = data["rim50"]
    seeds, _ = batch(args.deadline)
    results = []
    for slip in (0, 1):
        for layout in guard_return.LAYOUTS:
            for view in VIEWS:
                results.extend(compare(seeds, layout, slip, view, table, args.out, deadline=args.deadline))
    write(args.out / "returns.tsv", results)
