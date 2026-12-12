"""
How the gait's drift grows with the command, in MuJoCo: the flat world (spider/world2d.py) adds to every arena a drift
as strong as the gait steps (the command's largest part), so it assumes the drift grows linearly from none standing.
Here a walking brain is held at commands scaled by s (pure forward, sideways, turn, and forward with turn) on flat
ground, and the body's mean speeds along its heading are measured after the first SETTLE seconds: what it does on the
axis asked, and the error off it (speed across a forward or sideways command, turning while it goes straight, speed
while it turns). Each episode's physics is randomised by its seed as in evolution (a robot of its own), seed None the
nominal one. Also the servos' work, a proxy for the battery's drain: the mechanical power (the sum of |torque x joint
speed|, W) and the sum of torque squared (N m)^2, which the motors' copper losses follow, holding a load or moving it.

    python -m spider.drift_check gaits/omni5.npz --seconds 40 --seeds 1 2 3
"""
import argparse
import math

import numpy as np

from spider.walker import CONTROL_HZ, Walker, heading

SETTLE = 3.0
SCALES = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
DIRECTIONS = {"forward": (0.0, 1.0, 0.0), "sideways": (0.0, 0.0, 1.0), "turn": (1.0, 0.0, 0.0),
              "forward+turn": (0.5, 1.0, 0.0)}


def measure(walker, gait, command, seconds, seed):
    """The body's mean speeds after SETTLE s: forward and sideways (m/s, along its heading) and turning (deg/s), and the
    servos' mean mechanical power (W) and squared torque ((N m)^2)."""
    track = []
    walker.episode(gait["params"], int(gait["hidden"]), 0 if seed is None else seed, seconds,
                   randomise=seed is not None, kind=str(gait["brain"]), task="omni", steer=lambda d, k: command,
                   on_step=lambda d: track.append((*d.qpos[:2], heading(d.xmat[walker.body].reshape(3, 3)),
                                                    np.abs(d.actuator_force * d.actuator_velocity).sum(),
                                                    np.square(d.actuator_force).sum())))
    track = np.array(track)[int(SETTLE * CONTROL_HZ):]
    step, facing = np.diff(track[:, :2], axis=0), track[:-1, 2]
    forward = step[:, 0] * np.cos(facing) + step[:, 1] * np.sin(facing)
    sideways = step[:, 1] * np.cos(facing) - step[:, 0] * np.sin(facing)
    turned = (np.diff(track[:, 2]) + math.pi) % (2 * math.pi) - math.pi
    t = len(step) / CONTROL_HZ
    return forward.sum() / t, sideways.sum() / t, math.degrees(turned.sum() / t), track[:, 3].mean(), track[:, 4].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gait")
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--seeds", type=int, nargs="*", default=[], help="randomised physics; nominal always run")
    parser.add_argument("--directions", nargs="*", default=list(DIRECTIONS))
    args = parser.parse_args()
    gait, walker = np.load(args.gait), Walker()
    print("direction     seed      s   forward m/s  sideways m/s  turn deg/s  power W  torque^2")
    for name in args.directions:
        for seed in [None, *args.seeds]:
            for s in SCALES:
                f, side, turn, power, torque = measure(walker, gait, s * np.array(DIRECTIONS[name]), args.seconds, seed)
                print(f"{name:12s} {str(seed):>5s} {s:6.2f} {f:12.4f} {side:13.4f} {turn:11.2f} {power:8.3f} {torque:9.4f}",
                      flush=True)


if __name__ == "__main__":
    main()
