"""How far the pose a brain is told is from the true one over a planner2d film (experiments 216-217): the heading
(told less true, degrees) and the position (m) each decision, both worlds' robots, with the walls' fix (SPIDER_POSE_FIX)
as the brain mends it. Prints the errors at a few times and saves the table (time, heading errors, position errors).

    python -m spider.pose_error OUT.npy film ARGS... (planner2d's)
    python -m spider.pose_error OUT.npy deaths DIR ARGS... (spider.deaths', light on memory)

SPIDER_POSE_EVERY=S keeps a row every S simulated seconds only (a week-long life's every decision fills memory; with
deaths instead of film, whose track of a week holds 70 GB, exp251; score keeps much of the track too). With deaths or
score both worlds run, nominal first: the time starts again at the robust one's. Killed (SIGTERM, as by the memory
guard), the table is still saved.
"""

import os
import signal
import sys

import numpy as np

from spider import deaths, fast_reflex, planner2d, pose_fix

TIMES = (60, 300, 900, 1800, 3600, 7200, 21600)


def main():
    out, args = sys.argv[1], sys.argv[2:]
    rows = []
    every = float(os.environ.get("SPIDER_POSE_EVERY", 0))
    wrapped = pose_fix.PoseFix.__call__ if fast_reflex.POSE_FIX else fast_reflex.FastReflex.__call__

    def call(self, o, *rest):
        result = wrapped(self, o, *rest)
        told = result if fast_reflex.POSE_FIX else o
        truth = o["truth"]
        heading = np.degrees(np.angle(np.exp(1j * (np.asarray(told["heading"], float) - truth["heading"]))))
        if every and rows and rows[-1][0] <= float(o["time"]) < rows[-1][0] + every:
            return result
        rows.append(np.concatenate([[float(o["time"])], heading, np.linalg.norm(told["pos"] - truth["pos"], axis=1)]))
        return result

    if fast_reflex.POSE_FIX:
        pose_fix.PoseFix.__call__ = call
    else:
        fast_reflex.FastReflex.__call__ = call
    if args[0] == "deaths":
        planner2d.score = lambda a, d=args[1]: deaths.deaths(a, d)
        args = ["score"] + args[2:]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.argv = ["planner2d"] + args
    try:
        planner2d.main()
    finally:
        table = np.array(rows)
        np.save(out, table)
        n = (table.shape[1] - 1) // 2
        for t in TIMES:
            at = table[np.searchsorted(table[:, 0], t, side="right") - 1] if len(table) and table[0, 0] <= t else None
            if at is not None and t <= table[-1, 0]:
                print(f"{t:6d} s: heading off " + " ".join(f"{h:+7.1f}" for h in at[1:1 + n]) + " deg, position off "
                      + " ".join(f"{p:5.2f}" for p in at[1 + n:]) + " m")


if __name__ == "__main__":
    main()
