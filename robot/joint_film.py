"""Exp370 and exp439. Show the old and corrected vectors at decisions on the same recorded walk."""
import argparse
from pathlib import Path

import numpy as np

from robot import blind_film, blind_goal, guard_report, joint_report, paired_report
from spider import landing


def vectors(out, walk, ticks, rows, method, poses):
    scores = {int(r["index"]): r for r in guard_report.read(out / "blind.tsv")
              if r["walk"] == walk and r["height"] == "inf" and r["method"] == method}
    for row, tick in zip(rows, ticks, strict=True):
        row[method + "_x"] = row[method + "_y"] = row[method + "_cm"] = ""
        if row["anchor"]:
            first = ticks[int(row["anchor"])]
            vector = blind_goal.carry(joint_report.xy(row, "still"), joint_report.pose(poses, first),
                                      joint_report.pose(poses, tick))
            row[method + "_x"], row[method + "_y"] = 100 * vector
            row[method + "_overlap"] = 100 * landing.overlap(vector)
            if row["actual_x"]:
                row[method + "_cm"] = 100 * np.linalg.norm(vector - joint_report.xy(row, "actual"))
            if int(row["selected"]):
                scored = scores.pop(int(row["index"]))
                np.testing.assert_allclose([*vector, row[method + "_cm"], row[method + "_overlap"]],
                                           [float(scored[k]) for k in ("x", "y", "cm", "overlap_cm")],
                                           atol=1e-10, rtol=0.)
    if scores:
        raise ValueError("missing scored decision")


def film(root, out, walk, *, acceleration=False):
    body, log = paired_report.decisions(root / "exp297" / walk)
    ticks = joint_report.at_decisions(body, log)
    rows = [r for r in guard_report.read(root / "exp333/histories.tsv") if r["walk"] == walk
            and r["clock"] == "middle" and not float(r["shift"]) and r["height"] == "inf"]
    experiment, base, method = (439, "pace", "along") if acceleration else (370, "last", "read")
    with np.load(out / f"{walk}.npz") as saved:
        if acceleration:
            vectors(out, walk, ticks, rows, base, saved[base])
        vectors(out, walk, ticks, rows, method, saved[method])
    blind_film.render(out, walk, rows, experiment=experiment, base=base, method=method, label=method.title())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("walks", nargs="+")
    parser.add_argument("--acceleration", action="store_true", help="show Pace and Along on exp439 paths")
    args = parser.parse_args()
    for walk in args.walks:
        film(args.root, args.out, walk, acceleration=args.acceleration)
