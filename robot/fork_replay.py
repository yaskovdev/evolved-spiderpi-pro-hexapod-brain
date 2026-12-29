"""Continue both maps after a disputed anonymous sighting (exp275). No correction to the live filter."""
import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from robot import mat_replay as replay, room_check as room
from robot.local_replay import walk_data
from spider import forage2d, mat_slam, world2d

HORIZON = 30.
BLIND = 20
CARDINAL = np.arange(4) * math.pi / 2


def empty(slam):
    return SimpleNamespace(known=np.zeros_like(slam.known), food=np.zeros((slam.n, slam.limit, 3)))


class Condition:
    """Use MatSlam's normal prediction and measurement code, conditioning just this one association."""
    def __init__(self, marks):
        self.marks = marks

    def begin(self, *args):
        pass

    def associate(self, slam, key, q, w, perp, r):
        return self.marks[q]

    def remember(self, *args):
        pass


class Fork(NamedTuple):
    old: mat_slam.MatSlam
    new: mat_slam.MatSlam
    marks: np.ndarray

    @property
    def active(self):
        return self.marks >= 0


def fork(before, o, modes):
    """Each branch inherits the entire prior, including pose/mark cross covariances, exactly once."""
    known = before.known
    old, new = np.full(before.n, -1), np.full(before.n, -1)
    for (key, q), choices in modes.items():
        free = np.flatnonzero(~known[q])
        if key == "which" and len(free) and len(choices) == 2:
            old[q], new[q] = choices[0].mark, free[0]
    branches = []
    for marks in (old, new):
        state = copy.deepcopy(before)
        state.belief = Condition(marks)
        out = state(o, empty(state))
        np.testing.assert_array_equal(out["which"], marks)
        state.belief = None
        # The disputed sighting is no longer tentative *inside* either conditional map.
        state.count[marks >= 0] = 0
        branches.append(state)
    return Fork(*branches, old)


def forks(inputs):
    """N remains the source of proposals, never conditioned on the outcome of a previous fork."""
    base = mat_slam.MatSlam(len(inputs[0]["pos"]), 4, confirm=2, belief=True)
    memory = empty(base)
    last = {}
    for i, o in enumerate(inputs):
        if (o["which"] >= 0).any():
            before = copy.deepcopy(base)
        match = base(o, memory)["which"]
        if base.belief.modes:
            yield i, fork(before, o, base.belief.modes), last.copy()
        for q in np.flatnonzero(match >= 0):
            last[q, match[q]] = i, base.mean[q, :3].copy()


def advance(pair, o):
    for branch in pair[:2]:
        branch(o, empty(branch))


def echo(pos, headings, half, rng, dropout=world2d.SONAR_DROPOUT):
    """Sensor only. Neither the true position nor the box size reaches the predictor."""
    n = len(pos)
    sensor = dict(spread=world2d.SONAR_RAYS[-1], noise=world2d.SONAR_NOISE, blind=0., reach=world2d.SONAR_MAX,
                  dropout=dropout)
    return np.column_stack([world2d.sonar(pos, np.full(n, h), half, np.zeros((n, 1, 2)), np.zeros((n, 1)),
                                          rng, sensor) for h in headings])


def valid(d):
    return (d > 0.02) & (d < 3.90)


def forecast(reference, pos, angles):
    """Wall supports along +x,+y,-x,-y learned at the origin. A missing wall cannot cast a vote."""
    axes = np.column_stack((np.cos(CARDINAL), np.sin(CARDINAL)))
    bearing = np.column_stack((np.cos(angles), np.sin(angles)))
    origin = pos[:, None] + world2d.SONAR_X * bearing
    gaps = np.where(valid(reference), reference + world2d.SONAR_X, np.nan)[:, None] - origin @ axes.T
    rays = np.asarray(angles)[:, None] + world2d.SONAR_RAYS
    dot = np.stack((np.cos(rays), np.sin(rays)), axis=-1) @ axes.T
    distances = np.full((len(pos), *dot.shape), np.inf)
    np.divide(gaps[:, :, None, :], dot, out=distances, where=dot > 1e-8)
    distances[distances < 0.] = np.nan
    return np.minimum(world2d.SONAR_MAX, distances.min(axis=(2, 3)))


def decide(predictions, ranges):
    old, new = predictions
    usable = valid(ranges) & np.isfinite(old) & np.isfinite(new)

    def loss(pred):
        return np.where(usable, np.minimum(((pred - ranges) / 0.22) ** 2, 9.), 0.).sum(axis=1)

    lead = loss(new) - loss(old)
    return np.where(lead >= 4, "old", np.where(lead <= -4, "new", "open")), lead, usable.sum(axis=1)


def histories(inputs):
    """First branch point per trial, if any. Keep the two poses and maps for the whole blind interval."""
    n = len(inputs[0]["pos"])
    final = replay.estimate(inputs, "B")[-1]
    starts = np.full(n, -1)
    means = np.full((2, n, mat_slam.BASE + 8), np.nan)
    counts = np.zeros((2, n), int)
    history = []
    last = inputs[-1]
    blind = [replay.reading(last["time"] + t + 1, last["pos"], last["heading"]) for t in range(BLIND)]
    for start, pair, _ in forks(inputs):
        use = pair.active & (starts < 0)
        if not use.any():
            continue
        starts[use] = start
        for o in [None, *inputs[start + 1:], *blind]:
            if o is not None:
                advance(pair, o)
            for b in pair[:2]:
                history.extend((b.mean[use], b.p[use], b.known[use], b.which["which"][use]))
        for j, b in enumerate(pair[:2]):
            means[j, use] = b.mean[use]
            counts[j, use] = b.known[use].sum(axis=1)
    return starts, means, counts, final, history


def box(seeds):
    return np.array([np.random.default_rng([s, 271]).uniform(2.3, 2.9) for s in seeds])


def probe(poses, reference, ranges):
    predictions = [forecast(reference, p, CARDINAL) for p in poses]
    choice, lead, usable = decide(predictions, ranges)
    return predictions, choice, lead, usable


def values(a):
    return json.dumps([float(v) if np.isfinite(v) else None for v in a], separators=(",", ":"))


def controls(out):
    seeds = replay.SEEDS
    half = box(seeds)
    rows = []
    for case in ("return", "twin", "distinct", "move", "false"):
        inputs, pos, target = replay.histories(case)
        starts, means, counts, single, trace = histories(inputs)
        if case == "return":
            first = (starts, means, counts, *single, *trace)
        elif case == "twin":
            for a, b in zip(first, (starts, means, counts, *single, *trace), strict=True):
                np.testing.assert_array_equal(a, b)
        sounds = case in ("return", "twin")
        if sounds:
            rng = np.random.default_rng(275)
            reference = echo(np.zeros_like(pos), CARDINAL, half, rng)
            ranges = echo(pos, CARDINAL, half, rng)
            predicted, choice, lead, beams = probe(means[:, :, :2], reference, ranges)
            print(case, "delayed", Counter(choice))
        print(case, "forks", (starts >= 0).sum(), "of", len(seeds))
        for q, seed in enumerate(seeds):
            match = single.match[q]
            active = starts[q] >= 0
            result = choice[q] if sounds and active else "open"
            row = dict(case=case, seed=seed, fork=starts[q], prior="open" if match < 0 else "old" if match == 0 else "new",
                       prior_marks=single.known[q].sum(), prior_error=np.linalg.norm(single.pos[q] - pos[q]),
                       actual=values(pos[q]), disc=values(target[q]), reference=values(reference[q]) if sounds else None,
                       probe=values(ranges[q]) if sounds else None, choice=result, lead=lead[q] if sounds else None,
                       beams=beams[q] if sounds else None)
            for k, name in enumerate(("old", "new")):
                m = means[k, q]
                row[name + "_marks"] = counts[k, q] if active else None
                row[name + "_state"] = values(m) if active else None
                row[name + "_error"] = np.linalg.norm(m[:2] - pos[q]) if active else None
                row[name + "_ranges"] = values(predicted[k][q]) if sounds and active else None
            row["chosen_error"] = row["prior_error"] if result == "open" else row[result + "_error"]
            rows.append(row)
    replay.write(out / "controls.tsv", rows)


def patch(views):
    def cloud(field):
        points = [getattr(v, field) for v in views]
        return room.cells(np.concatenate(points) if points else np.empty((0, 2)))

    return room.Patch(cloud("hits"), cloud("free"))


def project(scan, o, pose, anchor):
    """Place this one scan using the conditional pose at acquisition, not the final correction."""
    def transform(x):
        return pose[:2] - anchor + forage2d.turned(x - o["pos"][0], np.full(len(x), pose[2]))

    return room.Scan(transform(scan.hits), transform(scan.free), scan.masked)


def trajectory(log, inputs, scans, start, pair, last):
    j, reference = last[0, pair.marks[0]]
    old_visit = room.patch(log, scans, j, min(room.WINDOW, room.elapsed(log[start], log[j])))
    clouds, fixed = [[], []], [[], []]
    pose_at_fork = [b.mean[0, :3].copy() for b in pair[:2]]
    path = []
    for i in range(start, len(inputs)):
        if room.elapsed(log[i], log[start]) > HORIZON:
            break
        if i > start:
            advance(pair, inputs[i])
        step = dict(index=i, time=log[i]["time"])
        for k, branch in enumerate(pair[:2]):
            name = ("old", "new")[k]
            state = branch.mean[0]
            if i > start and scans[i] is not None:
                clouds[k].append(project(scans[i], inputs[i], state, reference[:2]))
                # Diagnostic: the same scenes, but save two transforms instead of updating two filters.
                pose = pose_at_fork[k].copy()
                pose[:2] += forage2d.turned(inputs[i]["pos"] - inputs[start]["pos"], pose[2:3])[0]
                fixed[k].append(project(scans[i], inputs[i], pose, reference[:2]))
            step[name + "_state"] = values(state)
            step[name + "_known"] = json.dumps(np.flatnonzero(branch.known[0]).tolist())
            step[name + "_match"] = int(branch.which["which"][0])
            step[name + "_cov"] = values(branch.p[0, :2, :2].ravel())
        path.append(step)
    fits = [room.fit(old_visit, patch(cloud), np.zeros(2)) for cloud in clouds]
    frozen = [room.fit(old_visit, patch(cloud), np.zeros(2)) for cloud in fixed]
    which = room.choose(*fits)
    fixed_choice = room.choose(*frozen)
    result = dict(reference=j, index=start, time=log[start]["time"], end=path[-1]["index"],
                  end_time=path[-1]["time"], seconds=round(path[-1]["time"] - log[start]["time"], 2),
                  frames=len(clouds[0]), old_pairs=fits[0].pairs, new_pairs=fits[1].pairs,
                  old_score=fits[0].score, new_score=fits[1].score, old_span=fits[0].span, new_span=fits[1].span,
                  choice=("old", "new")[which] if which >= 0 else "open",
                  fixed_old=frozen[0].score, fixed_new=frozen[1].score,
                  fixed_choice=("old", "new")[fixed_choice] if fixed_choice >= 0 else "open")
    return result, path


def walks(out):
    looks, paths = [], []
    for walk in range(2, 7):
        log, positions, mat = walk_data(walk)
        inputs = replay.measurements(log)
        scans = room.scans(log, replay.CAPTURES / f"frames{walk}")
        baseline = replay.estimate(inputs, "B")
        for i, pair, last in forks(inputs):
            if not pair.active[0]:
                raise ValueError("expected exactly one candidate and a free slot")
            marks = {name: int(b.which["which"][0]) for name, b in zip(("old", "new"), pair[:2], strict=True)}
            row, trace = trajectory(log, inputs, scans, i, pair, last)
            for step in trace:
                index = step["index"]
                pos = positions[index]
                fields = replay.errors(baseline[index], 0, pos, mat)
                step.update(N_pose=fields["pose"], N_vector=fields["vector"], truth=None if pos is None else values(pos))
                for name in ("old", "new"):
                    mean = np.array(json.loads(step[name + "_state"]))
                    start = mat_slam.BASE + 2 * marks[name]
                    step[name + "_pose"] = None if pos is None else np.linalg.norm(mean[:2] - pos)
                    step[name + "_vector"] = (None if pos is None else
                                              np.linalg.norm(mean[start:start + 2] - mean[:2] - (mat - pos)))
                paths.append(dict(walk=walk, fork=i, disc=values(mat), **step))
            for name in ("N", "old", "new"):
                for metric in ("_pose", "_vector"):
                    row[name + metric] = trace[-1][name + metric]
                    row["start_" + name + metric] = trace[0][name + metric]
            looks.append(dict(walk=walk, **row))
    replay.write(out / "walks.tsv", looks)
    replay.write(out / "paths.tsv", paths)
    print("walks", Counter(r["choice"] for r in looks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", choices=("controls", "walks"))
    args = parser.parse_args()
    if mat_slam.SLAM != "6,0.10,0.008,2,0.15":
        parser.error("use SPIDER_MAT_SLAM=6,0.10,0.008,2,0.15")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.only != "walks":
        controls(args.out)
    if args.only != "controls":
        walks(args.out)


if __name__ == "__main__":
    main()
