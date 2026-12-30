"""Exp303: five controllers on the same clock, from the actual scored tracks."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot.guard_report import read
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider import belief_return as trial, belief_step, landing, world2d
from spider.show import save_gif

LABELS = ("A: original", "Half speed", "Step choice", "Step + wait", "Step + turn")
STATIC = ("disc", "centres", "radii", "half", "end", "end_yaw")


def tracks(directory, errors, layout, seed):
    batch, i = divmod(seed - trial.FIRST, trial.BATCH)
    first = trial.FIRST + batch * trial.BATCH
    for arm in trial.ARMS:
        with np.load(directory / f"{errors}-{layout}-{first}-{arm}.npz") as data:
            yield {k: data[k][i] if k in STATIC else data[k][:, i] for k in data.files}


def panel(track, t, title, centre, scale):
    image = Image.new("RGB", (308, 268), FAINT)
    d = ImageDraw.Draw(image)

    def xy(point):
        x, y = point - centre
        return 154 + x * scale, 134 - y * scale

    p, h = (track["pos"][t], track["yaw"][t]) if t < trial.LIMIT else (track["end"], track["end_yaw"])
    c, s = math.cos(h), math.sin(h)
    rotation = np.array([[c, -s], [s, c]])
    mat = track["disc"]
    d.rectangle((xy(np.array([-1., 1.]) * track["half"]), xy(np.array([1., -1.]) * track["half"])),
                fill="white", outline=INK, width=2)
    for q, radius in zip(track["centres"], track["radii"]):
        if radius > 0:
            d.circle(xy(q), max(2., radius * scale), fill=INK)
    d.circle(xy(mat), landing.DISC * scale, fill="#a8e5d4", outline=GREEN, width=2)
    if t:
        d.line([xy(q) for q in track["pos"][:t]] + [xy(p)], "#91b7d9", 2)
    d.circle(xy(p), world2d.RADIUS * scale, outline=RED if t and track["touch"][t - 1] else BLUE, width=2)
    points = [xy(p + rotation @ (landing.BELLY * a)) for a in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    d.line(points + [points[0]], BLUE, 2)
    d.line((xy(p), xy(p + rotation[:, 0] * .18)), BLUE, 3)
    down = track["asleep"][min(t, trial.LIMIT - 1)]
    status, colour = "Time limit", RED
    if down:
        ok = landing.overlap(rotation.T @ (mat - p)) >= 0.
        status, colour = ("Rest: belly on mat", GREEN) if ok else ("Rest: miss", RED)
    elif t < trial.LIMIT:
        status, colour = "Walking", INK
        reason = track["reason"][t]
        if reason in (belief_step.CHECK_MAT, belief_step.CHECK_PATH):
            mode = "Turn" if track["command"][t, 0] else "Wait"
            status = mode + (" for mat" if reason == belief_step.CHECK_MAT else " for obstacle")
            colour = BLUE
        elif reason == belief_step.AVOID:
            status = "Changed step"
        if track["seen"][t]:
            status += " / mat seen"
        for key in ("target", "pending"):
            v = track[key][t]
            if np.isfinite(v).all():
                x, y = xy(p + rotation @ v)
                if key == "pending":
                    d.circle((x, y), 5, outline=RED, width=2)
                else:
                    d.line((x - 5, y, x + 5, y), RED, 2)
                    d.line((x, y - 5, x, y + 5), RED, 2)
    pushed = track["touch"][:t].sum() * world2d.DT
    d.rectangle((0, 0, 308, 24), FAINT)
    d.rectangle((0, 244, 308, 268), FAINT)
    d.text((8, 5), title, fill=INK, font=FONT)
    d.text((298, 5), f"{pushed:.1f} s contact", fill=RED if pushed else GREEN, font=FONT, anchor="ra")
    d.text((8, 248), status, fill=colour, font=FONT)
    return image


def film(directory, errors, layout, seed):
    runs = list(tracks(directory, errors, layout, seed))
    base = runs[0]
    positions = np.vstack([base["disc"], *(r["pos"] for r in runs), *(r["end"] for r in runs)])
    centre = .5 * (positions.min(axis=0) + positions.max(axis=0))
    scale = min(np.array([296, 210]) / (np.ptp(positions, axis=0) + .64))
    end = max((~r["asleep"]).sum() for r in runs)
    frames = []
    for t in range(end + 1):
        image = Image.new("RGB", (948, 584), "white")
        d = ImageDraw.Draw(image)
        d.text((8, 9), f"Exp303    |    {layout}    |    {errors}    |    seed {seed}    |    {t} s",
               fill=INK, font=FONT)
        for j, (run, title) in enumerate(zip(runs, LABELS, strict=True)):
            image.paste(panel(run, t, title, centre, scale), (6 + 314 * (j % 3), 35 + 275 * (j // 3)))
        notes = ["Same start and clock noise", "Green: mat     Black: obstacles", "Blue box: belly and heading",
                 "Circle: legs, red after contact", "Red ring: tentative mat", "Red cross: confirmed estimate"]
        if errors == "persistent":
            if base["hidden"][0]:
                notes.append("Obstacle missed by floor detector")
            if base["ghost"][0]:
                notes.append("Mat also read as an obstacle")
        for j, note in enumerate(notes):
            d.text((648, 328 + j * 27), note, fill=INK if j < 6 else RED, font=FONT)
        d.line((648, 558, 648 + .25 * scale, 558), INK, 2)
        d.text((658 + .25 * scale, 549), "25 cm", fill=INK, font=FONT)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 10, directory / f"exp303-{errors}-{layout}-{seed}.gif", 4)


def recorded(directory):
    """Illustrate the first divergence only, with the already published A panels, not new paths."""
    rows = read(directory / "replay.tsv")
    frames = []
    for i in range(1, 7):
        sample = [r for r in rows if r["walk"] == f"a{i}"]
        first = {}
        for arm in trial.ARMS[1:]:
            choices = [r for r in sample if r["arm"] == arm]
            if len(choices) != 11 or len({(r["time"], r["reason"]) for r in choices}) != 1:
                raise ValueError(f"missing or clock-dependent choice on A{i} {arm}")
            first[arm] = choices[5]
        with Image.open(f"films/exp297-pair{i}.gif") as pair:
            for t in sorted({float(r["time"]) for r in first.values() if r["time"]}):
                pair.seek(round(4 * t))
                image = Image.new("RGB", (844, 311), "white")
                image.paste(pair.crop((0, 0, 448, 270)), (0, 0))
                d = ImageDraw.Draw(image)
                d.text((461, 7), f"Decision {t:.2f} s   |   First change only", font=FONT, fill=INK)
                d.rectangle((453, 29, 838, 268), fill=FAINT)
                d.text((462, 42), "Command", fill=INK, font=FONT)
                for x, field in zip((642, 709, 789), ("Turn", "Forward", "Left")):
                    d.text((x, 42), field, fill=INK, font=FONT)
                changes = [(name, first[a]) for a, name in zip(trial.ARMS[1:], LABELS[1:])
                           if first[a]["time"] and float(first[a]["time"]) == t]
                for j, (name, r) in enumerate([("A: reconstructed", changes[0][1]), *changes]):
                    y, colour = 72 + j * 32, BLUE if j else INK
                    d.text((462, y), name, fill=colour, font=FONT)
                    keys = ("new_turn", "new_f", "new_s") if j else ("turn", "forward", "side")
                    for x, k in zip((642, 709, 789), keys):
                        d.text((x, y), f"{float(r[k]):+.2f}", fill=colour, font=FONT)
                if not first["passive"]["time"]:
                    d.text((462, 238), "Step choice alone: no change on this walk", fill=INK, font=FONT)
                d.text((8, 283), "Recorded robot, exp297   |   Normalised proposals in blue were NOT sent. "
                       "No outcome after a change is known.", fill=INK, font=FONT)
                frames.append(image)
    save_gif(frames + [frames[-1]], directory / "exp303-recorded.gif", .5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("layout", choices=trial.LAYOUTS, nargs="?")
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--errors", choices=trial.ERRORS, default="persistent")
    args = parser.parse_args()
    if args.layout is None:
        recorded(args.directory)
    elif not args.seeds:
        parser.error("a layout needs at least one seed")
    for seed in args.seeds:
        film(args.directory, args.errors, args.layout, seed)
