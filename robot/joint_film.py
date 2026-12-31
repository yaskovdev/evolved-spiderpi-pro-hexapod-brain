"""Exp370. Show the old and corrected vectors at decisions on the same recorded walk."""
import argparse
from pathlib import Path

import numpy as np

from robot import blind_film, blind_goal, guard_report, joint_report, paired_report
from spider import landing


def film(root, out, walk):
    body, log = paired_report.decisions(root / "exp297" / walk)
    ticks = joint_report.at_decisions(body, log)
    rows = [r for r in guard_report.read(root / "exp333/histories.tsv") if r["walk"] == walk
            and r["clock"] == "middle" and not float(r["shift"]) and r["height"] == "inf"]
    with np.load(out / f"{walk}.npz") as saved:
        poses = saved["read"]
    scores = {int(r["index"]): r for r in guard_report.read(out / "blind.tsv")
              if r["walk"] == walk and r["height"] == "inf" and r["method"] == "read"}
    for row, tick in zip(rows, ticks, strict=True):
        row.update(read_x="", read_y="", read_cm="")
        if row["anchor"]:
            first = ticks[int(row["anchor"])]
            vector = blind_goal.carry(joint_report.xy(row, "still"), joint_report.pose(poses, first),
                                      joint_report.pose(poses, tick))
            row.update(read_x=100 * vector[0], read_y=100 * vector[1], read_overlap=100 * landing.overlap(vector))
            if row["actual_x"]:
                row["read_cm"] = 100 * np.linalg.norm(vector - joint_report.xy(row, "actual"))
            if int(row["selected"]):
                scored = scores.pop(int(row["index"]))
                np.testing.assert_allclose([*vector, row["read_cm"], row["read_overlap"]],
                                           [float(scored[k]) for k in ("x", "y", "cm", "overlap_cm")], atol=1e-10)
    if scores:
        raise ValueError("missing scored decision")
    blind_film.render(out, walk, rows, experiment=370, method="read", label="Read")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("walks", nargs="+")
    args = parser.parse_args()
    for walk in args.walks:
        film(args.root, args.out, walk)
