"""Exp317. Compare observations at the same real poses. No controller sees the reference.

    python -m robot.camera_replay runs/exp297 runs/exp317 [--measured]
"""
import argparse
from contextlib import closing
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from robot import apartment, body_camera, echo_poses, guard_report, leg_trial, mat_detector
from robot import paired_report, return_body, settle_trial, start_views
from robot.floor_replay import floor_seg, live_brain
from robot.mat_replay import write
from spider import forage2d, model

NEAR = .70


def projection():
    """Only in this optical bench scene: locate the centres of small spheres in rendered pixels."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="body", pos=[0., 0., model.STAND_HEIGHT])
    body_camera.mount(spec)
    points = [(.55, -.21), (.80, .33), (1., 0.), (1.5, -.65), (2.2, .92)]
    for x, y in points:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[x + forage2d.CAMERA_X, y, 0.],
                                size=[.009, 0., 0.], rgba=[1., 0., 0., 1.])
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, body_camera.HEIGHT, body_camera.WIDTH) as renderer:
        renderer.update_scene(d, camera="eye")
        red, green, _ = cv2.split(renderer.render())
    mask = ((red > 40) & (green < 10)).astype(np.uint8)
    centres = cv2.connectedComponentsWithStats(mask)[3][1:] + .5
    if len(centres) != len(points):
        raise ValueError(f"missing projection target: {centres}")
    for x, y in points:
        uv = mat_detector.ground_to_image(x, y, live_brain.CAMERA_HEIGHT, body_camera.PITCH)
        offsets = np.linalg.norm(centres - uv, axis=1)
        u, v = centres[np.argmin(offsets)]
        yield dict(x=x, y=y, expected_u=uv[0], expected_v=uv[1], u=u, v=v, error=offsets.min())


def stamps(folder, body, log):
    times = {}
    for f in (folder / "body").glob("eye-*.jpg"):
        times.setdefault(f.read_bytes(), []).append(float(f.stem[4:]) - body["began"])
    for i, row in enumerate(log, 1):
        hits = times.get((folder / "frames" / row["frame"]).read_bytes(), [])
        estimate = row["robot_clock"] - body["began"] - row["frame_age"]
        yield dict(walk=folder.name, decision=i, matched=int(len(hits) == 1),
                   receipt=hits[0] if len(hits) == 1 else estimate, estimate=estimate)


def motors(log):
    """Isolate gait motion from drift into obstacles. Use actual pulse times and sample at IMU times."""
    ticks = np.array([r[0] for r in log])
    seconds = math.ceil(ticks[-1])
    room = return_body.Room(dict(dx=4., dy=0., heading=0.), return_body.FIRST, "clear", "ordinary")
    body = return_body.Body(room, seconds)
    times = np.arange(math.ceil(ticks[-1] / body.dt) + 1) * body.dt
    states = np.empty((len(times), body.m.nq))
    rate = np.empty(len(times))
    for i, target in enumerate(settle_trial.demands(log, times - ticks[-1], True)):
        states[i] = body.d.qpos
        body.advance(target)
        rate[i] = -math.degrees(body.d.sensordata[body.gyro + 1])
    if body.touch.any() or body.belly.any() or not np.isfinite(states).all():
        raise ValueError("invalid free motor replay")
    measured = np.std([r[3][3] for r in log])
    simulated = np.std(rate[np.searchsorted(times, ticks, side="right") - 1])
    return times, states, dict(real=measured, simulated=simulated, ratio=simulated / measured)


def at_fix(state, pose, origin):
    """Set x, y and yaw only. Retain the replayed roll, pitch, height and joints."""
    q = state.copy()
    q[:2] = pose[:2] - origin
    half = .5 * math.radians(pose[2] - settle_trial.heading(q))
    turn = np.array([math.cos(half), 0., 0., math.sin(half)])
    mujoco.mju_mulQuat(q[3:7], turn, state[3:7])
    q[25:27] = 0.
    return q


def compare(folder, start, clock, seg, out):
    body, log = paired_report.decisions(folder)
    track, disc, scale = paired_report.track(folder)
    tr = track[track[:, 1] == 1][:, [0, 2, 3, 4]]
    tr[:, 0] -= body["began"] + np.median([r["wall"] - r["robot_clock"] for r in log])
    room = apartment.Apartment(start, disc, scale, 314000, "patch", "ordinary")
    origin = disc - room.initial_disc
    times, states, pitch = motors(body["log"])
    reports = paired_report.events(folder / "ranges.jsonl")
    stamps = [r for r in clock if r["walk"] == folder.name]
    if [int(r["decision"]) for r in stamps] != list(range(1, len(log) + 1)):
        raise ValueError(f"bad frame order on {folder.name}")
    rows = []
    with closing(body_camera.Camera(room)) as eye:
        for lag in start_views.LAGS:
            for height in echo_poses.HEIGHTS:
                reader = body_camera.Reader(seg)
                for k, (r, recorded, stamp) in enumerate(zip(log, reports, stamps, strict=True), 1):
                    if (r["frame"] != recorded["frame"] or not r["frame_fresh"] or
                            not np.array_equal(np.round(recorded["walls"], 3), r["walls"])):
                        raise ValueError(f"unpaired report on {folder.name} at {k}")
                    capture = float(stamp["receipt"]) - lag
                    dt, fix = echo_poses.nearest(tr, capture, 0.)
                    row = dict(walk=folder.name, decision=k, lag=lag, height=height, capture=capture,
                               delay=r["robot_clock"] - body["began"] - capture, dt=dt, timed=int(fix is not None),
                               seen=int(r["seen"]), predicted=None, bearing=None, distance=None, score=None)
                    walls = np.full(forage2d.WALL_RAYS, np.nan)
                    if fix is not None:
                        pose = settle_trial.projected(fix, scale, height, .16)
                        q = at_fix(states[body_camera.exposure(times, capture)], pose, origin)
                        jpeg = eye.jpeg(q)
                        walls, found = reader.read(jpeg)
                        row["predicted"] = int(found is not None)
                        if found is not None:
                            row["bearing"], row["distance"], row["score"] = found
                        if lag == start_views.LAGS[0] and height == echo_poses.HEIGHTS[0]:
                            (out / f"{folder.name}-{k}.jpg").write_bytes(jpeg.tobytes())
                    for j, (actual, rendered) in enumerate(zip(recorded["walls"], walls, strict=True)):
                        row[f"real{j}"], row[f"rgb{j}"] = actual, rendered
                    rows.append(row)
    return dict(walk=folder.name, **pitch), rows


def last_matches(real, predicted):
    a, b = np.flatnonzero(real), np.flatnonzero(predicted)
    if len(a) and len(b):
        return int(abs(a[-1] - b[-1]) <= 1)
    return int(not len(a) and not len(b))


def near_pairs(ranges, valid):
    near = (ranges <= NEAR) & valid[:, None]
    return near[1:] & near[:-1]


def metrics(rows):
    valid = np.array([bool(r["timed"]) for r in rows])
    if not len(rows) or not valid[0]:
        raise ValueError("missing start for the stationary control")
    real, rgb = (np.array([[r[f"{k}{j}"] for j in range(forage2d.WALL_RAYS)] for r in rows])
                 for k in ("real", "rgb"))
    seen = np.array([bool(r["seen"]) for r in rows])
    predicted = np.array([bool(r["predicted"]) for r in rows])
    pairs = near_pairs(real, valid)
    hits = near_pairs(rgb, valid)
    part = valid.copy()
    part[0] = False
    return dict(frames=len(rows), timed=valid.sum(), seen=seen.sum(), predicted=predicted.sum(),
                matched=(seen & predicted).sum(), late=predicted[3:].sum(), last=last_matches(seen, predicted),
                sectors=part.sum() * real.shape[1], error=np.abs(real[part] - rgb[part]).sum(),
                frozen=np.abs(real[part] - rgb[0]).sum(), first=np.abs(real[part] - real[0]).sum(),
                near=pairs.sum(), warnings=hits.sum(), correct=(pairs & hits).sum())


def summary(rows, walks):
    for lag in start_views.LAGS:
        for height in echo_poses.HEIGHTS:
            part = [r for r in rows if r["lag"] == lag and r["height"] == height]
            for group, subset in (("development", walks[:6]), ("reserved", walks[6:])):
                counts = [metrics([r for r in part if r["walk"] == walk]) for walk in subset]
                total = {k: sum(r[k] for r in counts) for k in counts[0]}
                for k in ("error", "frozen", "first"):
                    total[k] = total[k] / total["sectors"] if total["sectors"] else None
                yield dict(group=group, lag=lag, height=height, **total)


def main(directory, out, measured):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    starts = leg_trial.starts(directory)
    walks = [s["walk"] for s in starts]
    if walks != [p.name for p in paired_report.approaches(directory)]:
        raise ValueError("unexpected development split")
    write(out / "projection.tsv", list(projection()))
    if not measured:
        write(out / "clock.tsv", [r for f in paired_report.approaches(directory)
                                  for r in stamps(f, *paired_report.decisions(f))])
    clock = guard_report.read(out / "clock.tsv")
    seg = floor_seg.FloorSeg()
    pitches, rows = [], []
    for start in starts:
        pitch, views = compare(directory / start["walk"], start, clock, seg, out)
        pitches.append(pitch)
        rows.extend(views)
        print(pitch["walk"], len(views), "views, pitch ratio", round(pitch["ratio"], 3), flush=True)
    table = list(summary(rows, walks))
    for name, records in (("pitch", pitches), ("views", rows), ("summary", table)):
        write(out / f"{name}.tsv", records)
    print(*table[0], sep="\t")
    for row in table:
        print(*row.values(), sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--measured", action="store_true", help="use the public clock table instead of local JPEGs")
    args = parser.parse_args()
    main(args.directory, args.out, args.measured)
