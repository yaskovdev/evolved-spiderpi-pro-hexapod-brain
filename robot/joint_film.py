"""Exp370, exp439 and exp455. Compare estimates at decisions on the same recorded walk."""
import argparse
from pathlib import Path

import numpy as np

from robot import blind_film, blind_goal, guard_report, joint_report, paired_report
from spider import landing


def travel(root, out):
    from PIL import Image, ImageDraw

    from robot import motion_film, motion_replay
    from robot.local_film import BLUE, FONT, GREEN, INK, RED
    from robot.return_body import HZ
    from spider.show import save_gif

    keys = (("prior", "Prior", GREEN), ("intent", "Intent", RED),
            ("copy", "Copy", BLUE), ("phone", "Phone fixes", INK))
    rows = [r for r in guard_report.read(out / "intervals.tsv") if r["duration"] == "3" and
            not float(r["shift"]) and r["height"] == "inf" and int(r["changed"])]
    histories = {}
    for walk in sorted({r["walk"] for r in rows}):
        with np.load(root / "exp309" / f"{walk}.npz") as original:
            data = dict(time=original["time"], phone=original["phone"])
        with np.load(out / f"{walk}.npz") as paths:
            for name, _, _ in keys[:-1]:
                r, = [r for r in rows if r["walk"] == walk and r["method"] == name]
                a, b = int(r["a"]), int(r["b"])
                data[name] = motion_replay.local(paths[name][a:b + 1])
                error = 100 * np.linalg.norm(data[name][-1, :2] - data["phone"][-1, :2])
                np.testing.assert_allclose(error, float(r["cm"]), atol=1e-9, rtol=0.)
        histories[walk] = data
    frames = []
    end = max(max(v["time"][-1], (len(v["copy"]) - 1) / HZ) for v in histories.values())
    width, height = motion_film.WIDTH, motion_film.HEIGHT
    for k in range(int(np.ceil(20 * end)) + 1):
        image = Image.new("RGB", (width * len(histories), height + 32), "white")
        for j, (walk, data) in enumerate(histories.items()):
            image.paste(motion_film.panel(walk, data, k / 20, keys), (j * width, 0))
        ImageDraw.Draw(image).text((8, height + 4), "Exp455   |   1-4 s   |   Forward right   |   Grid: 10 cm",
                                   font=FONT, fill=INK)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 20, out / "exp455-travel.gif", 10)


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


def film(root, out, walk, *, acceleration=False, orders=False):
    body, log = paired_report.decisions(root / "exp297" / walk)
    ticks = joint_report.at_decisions(body, log)
    rows = [r for r in guard_report.read(root / "exp333/histories.tsv") if r["walk"] == walk
            and r["clock"] == "middle" and not float(r["shift"]) and r["height"] == "inf"]
    experiment, base, method = (439, "pace", "along") if acceleration else (370, "last", "read")
    if orders:
        experiment, base, method = 455, "intent", "copy"
    with np.load(out / f"{walk}.npz") as saved:
        if acceleration or orders:
            vectors(out, walk, ticks, rows, base, saved[base])
        vectors(out, walk, ticks, rows, method, saved[method])
    blind_film.render(out, walk, rows, experiment=experiment, base=base, method=method, label=method.title())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("walks", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--acceleration", action="store_true", help="show Pace and Along on exp439 paths")
    mode.add_argument("--orders", action="store_true", help="show Intent and Copy on exp455 paths")
    args = parser.parse_args()
    if args.orders:
        travel(args.root, args.out)
    for walk in args.walks:
        film(args.root, args.out, walk, acceleration=args.acceleration, orders=args.orders)
