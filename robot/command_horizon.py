"""Exp302: hold one recorded command for longer, without looking at the next decision."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot import approach_risk as risk, edge_evidence as edge, guard_report, mat_replay, post_evidence
from spider import forage2d

QUARTERS = (4, 6, 8, 10, 12)
SENSORS = ("grey", "filled", "echo", "grey_echo", "filled_echo")
METHODS = (*SENSORS, "leg", "hand")


def inputs(runs):
    logs = json.loads((runs / "exp298/inputs.json").read_text())
    frames = {(name, r["frame"]): r for name, log in logs.items() for r in log if r["frame_fresh"]}
    if len(frames) != 947 or sum(r["frame_fresh"] for log in logs.values() for r in log) != len(frames):
        raise ValueError("missing or repeated camera frame")
    for r in frames.values():
        for view in ("grey", "hand"):
            r[view] = np.full(forage2d.WALL_RAYS, np.inf)
    marks = set()
    for s in guard_report.read(runs / "exp301/sectors.tsv"):
        name, view = s["walk"], s["view"]
        if name not in logs or view not in ("grey", "hand"):
            continue
        r = frames[name, s["frame"]]
        ray = int(s["ray"])
        r[view][ray] = float(s["distance"])
        if view == "grey" and s["mark"] in post_evidence.LEGS:
            marks.add((name, r["time"], ray))
    return logs, marks


def replay(name, log, marks, action, quarters):
    def camera(view):
        return edge.replay(name, log, view, 0, action, direct=view != "filled", trace=view == "grey",
                           quarters=quarters)

    for grey, filled, hand in zip(camera("grey"), camera("filled"), camera("hand"), strict=True):
        keys = ("walk", "action", "time", "frame", "forward", "left")
        row = dict(horizon=quarters / 4, **{k: grey[k] for k in keys})
        for method, step in (("grey", grey), ("filled", filled), ("hand", hand), ("echo", grey)):
            key = "echo" if method == "echo" else "camera"
            for suffix in ("_count", "_source", "_when"):
                row[method + suffix] = step[key + suffix]
        row["leg_count"] = max((n for (when, ray), n in grey["sources"].items()
                                if (name, when, int(ray[-1])) in marks), default=0)
        best = grey["camera_when"], grey["camera_source"]
        row["grey_without_best"] = max((n for k, n in grey["sources"].items() if k != best), default=0)
        row["grey_echo_count"] = grey["both_count"]
        row["filled_echo_count"] = filled["both_count"]
        for method in METHODS:
            row[method] = int(5 * row[method + "_count"] >= len(risk.SAMPLES))
        yield row


def check_baseline(runs, steps):
    old = guard_report.read(runs / "exp298/steps.tsv")
    filled = [s for s in guard_report.read(runs / "exp299/steps.tsv") if s["view"] == "256c" and s["veto"] == "0"]
    post = guard_report.read(runs / "exp301/steps.tsv")
    grey, hand = ([r for r in post if r["view"] == view] for view in ("grey", "hand"))
    for r, original, f, g, h in zip(steps, old, filled, grey, hand, strict=True):
        for ref in (original, f, g, h):
            if any(str(r[key]) != ref[key] for key in ("walk", "action", "time", "frame", "forward", "left")):
                raise ValueError(f"unpaired step: {r}")
        expected = dict(grey=g["camera_count"], leg=g["leg_count"], hand=h["camera_count"], echo=g["echo_count"],
                        grey_echo=g["both_count"], filled=f["camera_count"], filled_echo=original["sweep_green_count"])
        if any(str(r[k + "_count"]) != v for k, v in expected.items()):
            raise ValueError(f"one-second replay changed: {r}")


def checkpoints(steps, events):
    labels = guard_report.read(mat_replay.CAPTURES / "checkpoints.tsv")
    grid = {}
    for r in steps:
        name, t = r["walk"], r["time"]
        if name in events and (r["forward"] or r["left"]) and round(t) % 5 == 0:
            event = events[name]
            if float(event["gap_video"]) - float(event["lag"]) - t >= 5:
                grid[name, t] = r
    for label in labels:
        r = grid.pop((label["walk"], float(label["time"])))
        yield dict(horizon=r["horizon"], **label, **{k: r[k + "_count"] for k in SENSORS})
    if grid:
        raise ValueError(f"unlabelled checkpoints: {list(grid)}")


def before_rest(steps, logs):
    """Post hoc only. The time of an eventual lie is never passed to the sweep."""
    for name, log in logs.items():
        for r in log:
            if not r["frame_fresh"] or not r["lie"]:
                continue
            moving = [s for s in steps if s["walk"] == name and s["action"] == "sent" and (s["forward"] or s["left"])
                      and 0 < round(r["time"] - s["time"], 2) <= 12]
            for method in SENSORS:
                flagged = [s for s in moving if s[method]]
                yield dict(horizon=steps[0]["horizon"], walk=name, rest=r["time"], method=method, moving=len(moving),
                           peak=max((s[method + "_count"] for s in moving), default=None), warnings=len(flagged),
                           first=flagged[0]["time"] if flagged else None, last=flagged[-1]["time"] if flagged else None)


def thresholds(windows, controls, method):
    sent = [r for r in windows if r["method"] == method and r["action"] == "sent"]
    pushes = {shift: {r["walk"]: r["peak"] or 0 for r in sent if r["shift"] == shift and r["evidence"] == "push"}
              for shift in risk.SHIFTS}
    clear = {r["walk"]: r["peak"] or 0 for r in sent if r["evidence"] == "no contact seen"}
    landings = max(clear.pop("a1"), clear.pop("a2"))
    passes = [r[method] for r in controls if r["evidence"] == "clear"]
    if len(clear) != 9 or len(passes) != 16 or any(len(group) != 4 for group in pushes.values()):
        raise ValueError("incomplete push or interference comparison")
    for cut in range(1, len(risk.SAMPLES) + 1):
        early, nominal, late = [sum(n >= cut for n in group.values()) for group in pushes.values()]
        seven = pushes[0.]["w7"] >= cut
        other = sum(n >= cut for n in clear.values())
        flagged = sum(n >= cut for n in passes)
        timely = nominal >= 3 and seven and min(early, late) >= 2
        quiet = landings < cut and other <= 2 and flagged <= 2
        yield dict(horizon=controls[0]["horizon"], method=method, cut=cut, early=early, nominal=nominal, late=late,
                   seven=int(seven), landing=int(landings >= cut), other=other, passes=flagged,
                   timely=int(timely), quiet=int(quiet))


def main(runs):
    events = {"w" + e["walk"]: e for e in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    logs, marks = inputs(runs)
    steps, results, passes, cuts, rests = [], [], [], [], []
    for quarters in QUARTERS:
        current, windows = [], []
        for name, log in logs.items():
            for action in ("sent", "proposal") if name.startswith("b") else ("sent",):
                rows = list(replay(name, log, marks, action, quarters))
                current.extend(rows)
                for w in risk.windows(name, rows, events.get(name), METHODS):
                    windows.append(dict(horizon=quarters / 4, **w))
        if not steps:
            check_baseline(runs, current)
            print("One second matches exp298, exp299 and exp301:", len(current), "decisions", flush=True)
        else:
            for r, prev in zip(current, steps[-len(current):], strict=True):
                if any(r[k + "_count"] < prev[k + "_count"] for k in METHODS):
                    raise ValueError(f"lost a conflict on a longer projection: {r}")
        controls = list(checkpoints(current, events))
        steps.extend(current)
        results.extend(windows)
        passes.extend(controls)
        rests.extend(before_rest(current, logs))
        for method in SENSORS:
            table = list(thresholds(windows, controls, method))
            cuts.extend(table)
            row = table[51]
            print(quarters / 4, method, "pushes", row["early"], row["nominal"], row["late"],
                  "other", row["other"], "passes", row["passes"],
                  "cuts meeting both", sum(s["timely"] and s["quiet"] for s in table))
    out = runs / "exp302"
    out.mkdir(parents=True, exist_ok=True)
    for key, table in (("steps", steps), ("windows", results), ("passes", passes), ("cuts", cuts), ("rests", rests)):
        mat_replay.write(out / f"{key}.tsv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    main(parser.parse_args().runs)
