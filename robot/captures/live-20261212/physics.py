"""
Measures the gait against the flat world's model (world2d) from the command plan: track.json (the phone's video) and
plan.jsonl (the commands, the gyro's heading). Finds the video's clock (the lag between the video and the Mac's clock,
the video starts with ffmpeg, as the robot's starts show), then per segment the displacement in the robot's
frame (the gyro heading plus one fitted offset between the gyro's frame and the floor's), the turn, and the lag of the
speed's response. Writes physics.json and prints a table.

    python robot/captures/live-20261212/physics.py
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))

from spider import world2d  # noqa: E402

RECORDING = 1797091738.698  # the Mac's time ffmpeg was started (command_plan printed it)


def model(command, seconds, rest, lag=world2d.LAG):
    """world2d's nominal displacement [turn rad, forward m, side m] over the segment and the rest after it."""
    turn, forward, side = command
    target = np.array([turn * world2d.TURN, (world2d.FORWARD if forward > 0 else world2d.BACK) * forward,
                       side * world2d.SIDE])
    v, total, dt = np.zeros(3), np.zeros(3), 0.01
    for k in range(round((seconds + rest) / dt)):
        v += ((target if k * dt < seconds else 0) - v) * dt / lag
        total += v * dt
    return total


def main():
    track = np.array([[np.nan if c is None else c for c in r] for r in json.load(open(os.path.join(HERE, "track.json")))["track"]])
    plan = [json.loads(line) for line in open(os.path.join(HERE, "plan.jsonl"))]
    wall = np.array([r["wall"] for r in plan])
    heading = np.unwrap(np.array([r["heading"] for r in plan]))
    good = ~np.isnan(track[:, 1])
    vt, xy = track[good, 0], track[good, 1:3] * [1, -1]  # the calibration's floor frame is left-handed, the gyro's not

    def smooth(values, width=9):
        kernel = np.ones(width) / width
        return np.stack([np.convolve(values[:, i], kernel, mode="same") for i in range(values.shape[1])], 1)

    sxy = smooth(xy)
    speed = np.r_[0, np.hypot(*np.diff(sxy, axis=0).T) / np.diff(vt)]
    commanded = np.array([abs(r["command"][1]) * 0.235 + abs(r["command"][2]) * 0.088 for r in plan])

    def at(times):  # the floor position at the Mac's times, by the video's clock offset
        return np.stack([np.interp(times, vt + offset, sxy[:, i]) for i in range(2)], 1)

    # The robot starts moving within ±0.1 s of each command when the video's time is the Mac's less the time ffmpeg was
    # started (forward 19.27 vs 19.30 s, back 27.6 vs 27.51, forward half 35.6 vs 35.71): the video starts with ffmpeg,
    # and the gait answers at once.
    offset = RECORDING
    area = track[:, 3]

    segments, current = [], None
    for i, r in enumerate(plan):
        if current is None or r["segment"] != current[0]:
            current = [r["segment"], r["command"], i, i]
            segments.append(current)
        current[3] = i
    moves = []
    for k, (name, command, i, j) in enumerate(segments):
        if name in ("rest", "begin", "standing", "lying"):
            continue
        rest_end = segments[k + 1][3] if k + 1 < len(segments) and segments[k + 1][0] == "rest" else j
        moves.append(dict(name=name, command=command, start=wall[i], seconds=wall[j] - wall[i] + 0.1,
                          rest=wall[rest_end] - wall[j],
                          framed=bool(np.nanmin(np.interp([wall[i] - offset, wall[rest_end] - offset][0] + np.arange(0, wall[rest_end] - wall[i], 0.1), track[:, 0], np.where(good, area, 0))) > 2500), turned=heading[rest_end] - heading[i],
                          heading=float(np.interp(0.5 * (wall[i] + wall[j]), wall, heading)),
                          shift=np.diff(at(np.array([wall[i], wall[rest_end]])), axis=0)[0]))

    straight = [m for m in moves if m["command"][0] == 0 and m["framed"]]

    def residual(p):
        out = []
        for m in straight:
            a = m["heading"] + p[0]
            c, s = math.cos(a), math.sin(a)
            dx, dy = m["shift"]
            out += [c * dx + s * dy - model(m["command"], m["seconds"], m["rest"])[1],
                    -s * dx + c * dy - model(m["command"], m["seconds"], m["rest"])[2]]
        return out

    phi = least_squares(residual, [math.atan2(*moves[0]["shift"][::-1]) - moves[0]["heading"]]).x[0]
    print(f"floor frame = gyro heading {math.degrees(phi):+.1f}°\n")
    print(f"{'segment':16} {'command':16} {'s':>4} | {'turn°':>6} {'model':>6} | {'fwd m':>6} {'model':>6} | {'side m':>6} {'model':>6}")
    for m in moves:
        a = m["heading"] + phi
        c, s = math.cos(a), math.sin(a)
        dx, dy = m["shift"]
        m["forward"], m["side"] = c * dx + s * dy, -s * dx + c * dy
        m["model"] = model(m["command"], m["seconds"], m["rest"]).tolist()
        print(f"{m['name']:16} {str(m['command']):16} {m['seconds']:4.1f} | {math.degrees(m['turned']):6.1f} "
              f"{math.degrees(m['model'][0]):6.1f} | {m['forward']:6.3f} {m['model'][1]:6.3f} | {m['side']:6.3f} {m['model'][2]:6.3f}{'' if m['framed'] else '  (left the frame)'}")

    # The lag: fit a first-order response of the speed to each straight segment's start and stop.
    lags = []
    for m in straight:
        window = (wall >= m["start"] - 1) & (wall <= m["start"] + m["seconds"] + m["rest"])
        times = wall[window]
        v = np.interp(times, vt + offset, speed)
        top = np.median(v[(times > m["start"] + 2) & (times < m["start"] + m["seconds"])])

        def response(p):
            lag, delay = p
            on = np.clip(times - m["start"] - delay, 0, None)
            off = np.clip(times - m["start"] - m["seconds"] - delay, 0, None)
            return top * ((1 - np.exp(-on / lag)) - (1 - np.exp(-off / lag))) - v

        fit = least_squares(response, [0.5, 0.2], bounds=([0.02, 0.0], [3, 1])).x
        lags.append(fit.tolist())
        m["lag"], m["delay"], m["steady_speed"] = *fit.tolist(), float(top)
    print("\nlag (s), delay (s), steady speed (m/s) per straight segment:")
    for m in straight:
        print(f"  {m['name']:16} {m['lag']:.2f} {m['delay']:+.2f} {m['steady_speed']:.3f}")
    json.dump(dict(video_offset=0.0, gyro_to_floor=phi,
                   moves=[{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items()} for m in moves]),
              open(os.path.join(HERE, "physics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
