"""Visualise the conditional trajectories and evidence from the saved exp275 results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spider import mat_slam
from spider.show import save_gif

INK, BLUE, RED, GREEN, FAINT = "#203046", "#1a71bd", "#c44b18", "#008562", "#edf2f6"
FONT = ImageFont.load_default(15)


def number(x):
    return f"{float(x):.2f}" if x else "-"


def film(path, row, trace):
    points = []
    for s in trace:
        s["true"] = np.array(json.loads(s["truth"])) if s["truth"] else None
        if s["true"] is not None:
            points.append(s["true"])
        for name in ("old", "new"):
            state = np.array(json.loads(s[name + "_state"]))
            s[name] = state[:2]
            marks = state[mat_slam.BASE:].reshape(-1, 2)
            s[name + "_marks"] = marks[json.loads(s[name + "_known"])]
            points.extend([s[name], *s[name + "_marks"]])
    disc = np.array(json.loads(trace[0]["disc"]))
    points.append(disc)
    centre = (np.max(points, axis=0) + np.min(points, axis=0)) / 2
    scale = 235 / max(np.ptp(points, axis=0).max(), 1.)
    frames = []
    for i, s in enumerate(trace):
        image = Image.new("RGB", (802, 467), "white")
        d = ImageDraw.Draw(image)
        d.text((14, 8), f"Walk {row['walk']}    |    Branch at {row['time']} s    |    Now {s['time']} s",
               fill=INK, font=FONT)
        d.text((469, 8), "Overhead", fill=BLUE, font=FONT)
        d.text((566, 8), "Disc", fill=GREEN, font=FONT)
        d.text((624, 8), "Estimate and marks", fill=RED, font=FONT)
        for j, name in enumerate(("old", "new")):
            left = 400 * j

            def xy(p):
                x, y = (p - centre) * scale
                return left + 200 + x, 194 - y

            d.rectangle((left + 5, 35, left + 395, 419), fill=FAINT)
            title = "Return: update the old mark" if j == 0 else "New place: start another mark"
            d.text((left + 16, 45), title, fill=INK, font=FONT)
            for k in range(1, i + 1):
                for field, color in (("true", BLUE), (name, RED)):
                    a, b = trace[k - 1][field], trace[k][field]
                    if a is not None and b is not None:
                        d.line((xy(a), xy(b)), color, 2)
            d.circle(xy(disc), 7, fill=GREEN)
            for k, m in enumerate(s[name + "_marks"]):
                d.circle(xy(m), 10, outline=RED, width=2)
                if int(s[name + "_match"]) == k:
                    d.line((xy(s[name]), xy(m)), fill=RED, width=2)
            d.circle(xy(s[name]), 7, outline=RED, width=3)
            if s["true"] is not None:
                d.circle(xy(s["true"]), 4, fill=BLUE)
            pose, vector = (number(s[name + k]) for k in ("_pose", "_vector"))
            error = f"Position error {pose} m   |   Vector {vector} m" if s["true"] is not None else "Outside overhead view"
            d.text((left + 16, 341), error, fill=INK, font=FONT)
            if i == len(trace) - 1:
                d.text((left + 16, 380), f"Later frames: {row[name + '_pairs']} pairs, score {row[name + '_score']}",
                       fill=INK, font=FONT)
        verdict = "Awaiting evidence" if i < len(trace) - 1 else "Decision: " + row["choice"]
        d.text((16, 433), verdict, fill=INK, font=FONT)
        frames.extend([image] * (10 if i == len(trace) - 1 else 3 if i == 0 else 1))
    save_gif(frames, path, 4)


def load(directory, table):
    with (directory / f"{table}.tsv").open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    paths = load(args.directory, "paths")
    for row in load(args.directory, "walks"):
        if row["walk"] == "5" and row["time"] in ("92.01", "169.01"):
            trace = [r for r in paths if r["walk"] == row["walk"] and r["fork"] == row["index"]]
            film(args.directory / f"exp275-walk5-{int(float(row['time']))}.gif", row, trace)


if __name__ == "__main__":
    main()
