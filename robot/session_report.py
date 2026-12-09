"""
Sums up a session of robot/session.py (a folder copied back from the robot) as Markdown tables for the wiki: the sonar's
readings, the real speeds of omni3 against the model's, and the wandering.

    python robot/session_report.py robot/captures/session-20261210

The speeds forward and back come from the sonar walking to and from a wall (a straight line fitted to its readings),
the turn rates from the gyro (its yaw rate less the bias measured standing), each over the walk less its first second.
"""
import json
import os
import sys

import numpy as np

# omni3 in the model, for commands of 1 (wiki, Walking on command; the flat world's disc moves the same).
MODEL = {"forward-to-wall": 0.195, "back-from-wall": -0.168, "turn-left": 29.0, "turn-right": -29.0}
CONTROL_HZ = 25


def sonar_table(path):
    lines = ["| Step | Target | Distance (m) | Angle (°) | Failed | Median (m) | Error (cm) | SD (cm) | Over 4 m | "
             "Changes a second |", "|---|---|---|---|---|---|---|---|---|---|"]
    rate = []
    for i, entry in enumerate(json.load(open(path))):
        readings = entry["readings"]
        values = [v for _, _, v in readings]
        good = np.array([v for v in values if v is not None]) / 1000
        seconds = readings[-1][0] or 1
        changes = sum(a != b for a, b in zip(values, values[1:])) / seconds
        if entry["mode"] == "rate":
            reads = np.array([r for _, r, _ in readings]) * 1000
            rate.append(f"Rate: {len(values)} reads in {seconds:.1f} s, a read takes {np.median(reads):.2f} ms "
                        f"(max {reads.max():.2f}), the value changes {changes:.1f} times a second, "
                        f"{values.count(None)} failed.")
            continue
        d = entry["distance"]
        median = f"{np.median(good):.3f}" if len(good) else "-"
        error = f"{100 * (np.median(good) - d):+.1f}" if len(good) and entry["target"] != "open" else ""
        sd = f"{100 * good.std():.1f}" if len(good) else "-"
        lines.append(f"| {i} | {entry['target']} | {d:g} | {entry['angle']:g} | {values.count(None)}/{len(values)} | "
                     f"{median} | {error} | {sd} | {(good > 4).sum()} | {changes:.1f} |")
    return rate + [""] + lines


def walk_row(name, path):
    if name == "sideways-left":
        return "| sideways-left | measured with a tape: see the notes | about 0.7 m in 8 s (0.088 m/s) | | |"
    saved = json.load(open(path))
    log = saved["log"][CONTROL_HZ:]
    if not log:
        return f"| {name} | (no log) | | | |"
    t = np.array([e[0] for e in log])
    readings = [(e[0], e[4]) for e in log if len(e) > 4 and e[4] is not None]
    if name in ("turn-left", "turn-right"):
        gz = np.array([e[3][5] for e in log if e[3] is not None]) - saved["gyro_bias"][2]
        value, spread = gz.mean(), gz.std()
        unit = "°/s"
    elif readings:
        rt, r = np.array(readings).T
        keep = (r > 0.03) & (r < 4)
        if keep.sum() < 3:
            return f"| {name} | too few readings | | | |"
        slope, offset = np.polyfit(rt[keep], r[keep], 1)
        value = -slope
        spread = 100 * (r[keep] - (slope * rt[keep] + offset)).std()
        unit = "m/s"
    else:
        return f"| {name} | no sonar readings | | | |"
    model = MODEL.get(name)
    ratio = f"{value / model:.2f}" if model else ""
    spread_unit = "°/s" if unit == "°/s" else "cm"
    return (f"| {name} | {value:+.3f} {unit} | {'' if model is None else f'{model:+.3f} {unit}'} | {ratio} | "
            f"{spread:.1f} {spread_unit} over {t[-1] - t[0]:.1f} s |")


def wander_row(name, path):
    log = json.load(open(path))["log"]
    readings = np.array([e[4] if e[4] is not None else np.nan for e in log if len(e) > 4])
    taken = readings[~np.isnan(readings)]
    commands = np.array([e[5] for e in log])
    near = np.mean(taken < 0.3) if len(taken) else float("nan")
    return (f"| {name} | {log[-1][0]:.1f} | {np.median(taken):.2f} | {100 * near:.0f} % | "
            f"{commands[:, 0].mean():+.2f} | {commands[:, 1].mean():+.2f} | {commands[:, 2].mean():+.2f} |")


def main(folder):
    out = []
    probe = os.path.join(folder, "sonar_probe.json")
    if os.path.exists(probe):
        out += ["## Sonar", ""] + sonar_table(probe) + [""]
    names = ("tread-wall-1", "forward-to-wall", "back-from-wall", "turn-left", "turn-right", "sideways-left")
    walks = [n for n in names
             if os.path.exists(os.path.join(folder, f"{n}.json"))]
    if walks:
        out += ["## omni3", "", "| Step | Real | Model | Real / model | Spread |", "|---|---|---|---|---|"]
        out += [walk_row(n, os.path.join(folder, f"{n}.json")) for n in walks] + [""]
    wanders = sorted(f[:-5] for f in os.listdir(folder) if f.startswith("wander-") and f.endswith(".json"))
    if wanders:
        out += ["## Wandering", "",
                "| Run | Seconds | Median range (m) | Range under 0.3 m | Turn | Forward | Sideways |",
                "|---|---|---|---|---|---|---|"]
        out += [wander_row(n, os.path.join(folder, f"{n}.json")) for n in wanders] + [""]
    notes = os.path.join(folder, "notes.txt")
    if os.path.exists(notes) and open(notes).read().strip():
        out += ["## Notes", "", *[f"- {line}" for line in open(notes).read().strip().splitlines()]]
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
