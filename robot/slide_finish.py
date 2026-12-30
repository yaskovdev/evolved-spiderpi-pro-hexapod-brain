"""Exp321. Anchor a disc at the last-stride rim and predict its remaining motion, not the whole walk."""
import argparse
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from robot import guard_report, paired_report, return_body, settle_trial, slide_trial
from robot.mat_replay import write
from spider import model


def measurements(folder, previous, row):
    _, disc, scale = paired_report.track(folder)
    px = np.array([scale, -scale])
    first, last = paired_report.rims(folder, disc / px, True)
    mask = cv2.imread(str(previous / f"{folder.name}-last-stride.png"), cv2.IMREAD_GRAYSCALE)
    centre = disc + paired_report.rim_shift(first, mask)[0] * px
    final = disc + paired_report.rim_shift(first, last)[0] * px
    np.testing.assert_allclose(100 * np.linalg.norm(final - centre), float(row["rim_move_cm"]))
    return centre, final, scale


def branch(log, fix_s, origin):
    m, d, ticks, targets = settle_trial.start(log, True)
    i = np.argmin(abs(ticks * m.opt.timestep - fix_s))
    for _ in settle_trial.steps(m, d, ticks[:i], targets[:i]):
        pass
    np.testing.assert_array_equal(d.qpos, origin)
    return d, ticks[i:], targets[i:]


def finish(state, ticks, targets, centre, floor):
    spec = mujoco.MjSpec.from_string(model.build_xml())
    return_body.add_mat(spec, centre, fixed=floor == "fixed", friction=slide_trial.FLOORS.get(floor))
    m = spec.compile()
    d = mujoco.MjData(m)
    d.time = state.time
    for field in ("qpos", "qvel", "qacc_warmstart", "ctrl"):
        values = getattr(state, field)
        getattr(d, field)[:len(values)] = values
    mujoco.mj_forward(m, d)
    pairs = d.contact.geom
    touches = (pairs == m.geom("mat").id).any(axis=1) & (m.geom_contype[pairs] == 2).any(axis=1)
    penetration = -d.contact.dist[touches].min(initial=0.)
    frames = []
    for tick in settle_trial.steps(m, d, ticks, targets):
        if (tick - ticks[0]) % 20 == 0 or tick == ticks[-1]:
            frames.append(d.qpos.copy())
    q = np.array(frames)
    if not np.isfinite(q).all():
        raise ValueError("invalid disc replay")
    return q, penetration


def replay(folder, previous, out, row):
    body, _ = paired_report.decisions(folder)
    centre, final, scale = measurements(folder, previous, row)
    observed = 100 * (final - centre)
    with np.load(previous / f"{folder.name}.npz") as z:
        fix, origin = z["fix"], z["origin"]
        np.testing.assert_allclose(final, z["disc"])
    state, ticks, targets = branch(body["log"], float(row["fix_s"]), origin)
    angle = fix[2] - settle_trial.heading(origin)
    for height in settle_trial.HEIGHTS:
        pose = settle_trial.projected(fix, scale, height, .16)
        start = origin[:2] + settle_trial.rotate(centre - pose[:2], -angle)
        traces = dict(centre=start, angle=angle)
        for floor in ("drag", *slide_trial.FLOORS):
            q, penetration = finish(state, ticks, targets, start, floor)
            traces[floor] = q
            prediction = np.zeros(2) if floor == "fixed" else 100 * settle_trial.rotate(q[-1, 25:27], angle)
            yield dict(walk=folder.name, requested=int(row["requested"]), height=height, floor=floor,
                       fix_s=row["fix_s"], penetration_mm=penetration * 1000,
                       dx_cm=observed[0], dy_cm=observed[1], x_cm=prediction[0], y_cm=prediction[1],
                       shift_cm=np.linalg.norm(prediction), error_cm=np.linalg.norm(observed - prediction))
        np.savez_compressed(out / f"finish-{folder.name}-{height}.npz", **traces)


def main(directory, previous, out):
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in guard_report.read(previous / "evidence.tsv") if r["rim_move_cm"]]
    if len(rows) != 7 or sum(int(r["requested"]) for r in rows) != 2:
        raise ValueError("expected seven timed finishes, including two requests")
    results = [v for row in rows for v in replay(directory / row["walk"], previous, out, row)]
    write(out / "finishes.tsv", results)


def film(directory, out, walk):
    from PIL import Image, ImageDraw
    from robot.local_film import BLUE, FONT, GREEN, INK, RED
    from spider.show import save_gif

    rows = [r for r in guard_report.read(out / "finishes.tsv") if r["walk"] == walk and r["height"] == "inf"]
    observed = np.array([float(rows[0][k]) for k in ("dx_cm", "dy_cm")])
    body, log = paired_report.decisions(directory / walk)
    clock = np.median([r["wall"] - r["robot_clock"] for r in log])
    stop = body["began"] + body["log"][-1][0] + clock - (log[0]["wall"] - log[0]["time"])
    first = math.ceil((stop - .5) * 4) / 4 - stop
    colours = dict(drag=RED, mu34=BLUE, mu68=GREEN)
    paths = {}
    with np.load(out / f"finish-{walk}-inf.npz") as z:
        for k in colours:
            paths[k] = np.array([100 * settle_trial.rotate(v, float(z["angle"])) for v in z[k][:, 25:27]])
    frames = []
    with Image.open(f"films/exp306-{walk}.gif") as source:
        for i in range(source.n_frames + 1):
            source.seek(min(i, source.n_frames - 1))
            t = first + i / 4
            image = Image.new("RGB", (900, 320), "white")
            image.paste(source.crop((4, 35, 444, 275)), (4, 34))
            draw = ImageDraw.Draw(image)
            title = f"Exp321   |   {walk.upper()}   |   Real robot   |   {t:+.2f} s from last gait sample"
            if i == source.n_frames:
                title = f"Exp321   |   {walk.upper()}   |   Last film frame   |   Model at 4 s"
            draw.text((6, 7), title, font=FONT, fill=INK)
            draw.text((464, 7), "Disc motion as filmed   |   1 cm grid", font=FONT, fill=INK)
            for a in range(9):
                draw.line((465 + a * 30, 34, 465 + a * 30, 274), fill="#dde2e8")
                draw.line((465, 34 + a * 30, 705, 34 + a * 30), fill="#dde2e8")
            origin = np.array([585, 154])
            scale = np.array([30, -30])
            x, y = origin + observed * scale
            draw.line((x - 6, y, x + 6, y), fill=INK, width=3)
            draw.line((x, y - 6, x, y + 6), fill=INK, width=3)
            draw.text((722, 48), "+ Measured end", font=FONT, fill=INK)
            j = max(0, round((t - float(rows[0]["fix_s"])) * 25))
            for n, (k, colour) in enumerate(colours.items()):
                points = [tuple(v) for v in origin + paths[k][:j + 1] * scale]
                x, y = points[-1]
                draw.line(points, fill=colour, width=2)
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colour)
                label = {"drag": "Original drag", "mu34": "Friction 0.34", "mu68": "Friction 0.68"}[k]
                draw.text((722, 95 + n * 38), label, font=FONT, fill=colour)
            draw.text((6, 288), "Last stride to rest. Lines: simulated motion. Cross: final rim shift, not a live input.",
                      font=FONT, fill=INK)
            frames.append(image)
    save_gif(frames + [frames[-1]] * 6, out / f"exp321-finish-{walk}.gif", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("previous", type=Path, help="exp306 last-stride fixes and masks")
    parser.add_argument("out", type=Path)
    parser.add_argument("--films", action="store_true", help="render A1 and A2 from the scored traces only")
    args = parser.parse_args()
    if args.films:
        for name in ("a1", "a2"):
            film(args.directory, args.out, name)
    else:
        main(args.directory, args.previous, args.out)
