"""Exp342. Select two real reports before checking the independent fixes or measuring agreement."""
from itertools import product

import numpy as np

from robot import blind_goal, echo_poses, guard_report, mat_echo, paired_report, repeat_views, settle_trial, start_views
from spider import world2d


def select(views):
    return [i for i, v in enumerate(views) if start_views.vector(v) is not None][:2]


def sample(kind, name, unit, setting, times, views, poses, disc, *, shifts=(), move=None):
    indices = select(views)
    row = dict(kind=kind, setting=setting, name=name, unit=unit, pattern="".join(
        str(int(start_views.vector(v) is not None)) for v in views), pair=int(len(indices) == 2),
        first=None, second=None, elapsed=None, after_move=None, rim_cm=None, travel_cm=None, reason="")
    if len(indices) != 2:
        row["reason"] = "no_pair"
        return row, None
    i, j = indices
    row.update(first=i, second=j, elapsed=times[j] - times[i])
    if move is not None:
        row["after_move"] = int(times[j] > move)
    if shifts:
        if shifts[i] is None or shifts[j] is None:
            row["reason"] = "no_rim"
        else:
            row["rim_cm"] = max(shifts[i], shifts[j])
            if row["rim_cm"] > 2.:
                row["reason"] = "moving_disc"
    if poses[i] is None or poses[j] is None:
        row["reason"] = "no_pose"
        return row, None
    row["travel_cm"] = 100 * np.linalg.norm(poses[i][:2] - poses[j][:2])
    return row, (np.array([poses[k] for k in indices]), disc, np.array([views[k][:2] for k in indices]))


def walks(root):
    steps = guard_report.read(root / "exp316/views.tsv")
    clock = guard_report.read(root / "exp317/clock.tsv")
    rims = {(r["walk"], int(r["index"])): blind_goal.reference(r)
            for r in guard_report.read(root / "exp333/reference.tsv") if not float(r["shift"]) and
            np.isinf(float(r["height"]))}
    for folder in paired_report.approaches(root / "exp297"):
        name = folder.name
        body, log = paired_report.decisions(folder)
        track, disc, scale = paired_report.track(folder)
        tr = track[track[:, 1] == 1][:, [0, 2, 3, 4]]
        tr[:, 0] -= body["began"] + np.median([r["wall"] - r["robot_clock"] for r in log])
        move = next(t[0] for t in body["log"] if any(t[5]))
        records = [r for r in steps if r["walk"] == name]
        step = [start_views.read_view(r) for r in records]
        receipts = [float(r["time"]) for r in records]
        check = list(start_views.compare(folder, records))
        stamps = [r for r in clock if r["walk"] == name][:3]
        if ([(int(r["decision"]), int(r["matched"])) for r in stamps] != [(1, 1), (2, 1), (3, 1)]
                or float(stamps[0]["receipt"]) != receipts[0]):
            raise ValueError(f"unmatched exposure clock on {name}")
        decisions = [r["found"] for r in blind_goal.records(folder)][:3]
        shifts = []
        for k in range(3):
            fix = rims[name, k]
            shifts.append(None if fix is None else 100 * np.linalg.norm(fix[1] - disc))
        for (lag, height), expected in zip(product(start_views.LAGS, echo_poses.HEIGHTS), check, strict=True):
            setting = f"{lag:g}-{height:g}"

            def poses(times):
                for t in times:
                    _, fix = echo_poses.nearest(tr, t, 0.)
                    yield None if fix is None else settle_trial.projected(fix, scale, height, .16)

            times = np.array(receipts) - lag
            step_poses = list(poses(times))
            if paired_report.signed_cm(step_poses[0], disc) >= 0:
                raise ValueError("disc within reach of standing")
            row, pair = sample("step", name, name, setting, times, step, step_poses, disc, move=move)
            if row["pair"] != expected["pair"] or row["after_move"]:
                raise ValueError(f"changed Step pair on {name}")
            yield row, pair
            times = np.array([float(r["receipt"]) for r in stamps]) - lag
            yield sample("walk", name, name, setting, times, decisions, list(poses(times)), disc,
                         shifts=shifts, move=move)


def holds(root):
    groups = {}
    for r in guard_report.read(root / "exp327/readings.tsv"):
        groups.setdefault((float(r["pitch"]), float(r["phase"]), r["film"]), []).append(r)
    for pitch, phase in product(repeat_views.PITCHES, repeat_views.PHASES):
        films = [rows for key, rows in groups.items() if key[:2] == (pitch, phase)]
        controls, visible = set(), set()
        for frames in films:
            series = repeat_views.sequence(frames)
            name = series["film"]
            if series["exposure"] == "control":
                controls.add(name)
                if series["usable"] >= 2:
                    raise ValueError(f"negative pair in {name}")
            if not series["visible"]:
                continue
            visible.add(name)
            x, y = mat_echo.placement(name)
            disc = np.array([x + world2d.SONAR_X, y])
            if paired_report.signed_cm(np.zeros(3), disc) >= 0:
                raise ValueError("disc within reach of standing")
            times = np.array([float(r["time"]) for r in frames]) - .1
            poses = np.array([[0., 0., float(r["yaw"])] for r in frames])
            yield sample("hold", name, series["place"], f"{pitch:g}-{phase:g}", times,
                         [start_views.read_view(r) for r in frames], poses, disc)
        if len(films) != 27 or controls != set(start_views.CONTROLS) or len(visible) != 16:
            raise ValueError("changed exp327 film set")
