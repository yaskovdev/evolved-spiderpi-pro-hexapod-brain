"""Exp306. Place the existing cropped physical films beside the six-legged replay."""
import argparse
import math
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from robot import guard_report, paired_report, settle_trial
from robot.local_film import BLUE, FONT, GREEN, INK, RED
from spider import walker
from spider.show import save_gif


def frames(folder, out, robot, renderer, rows, requested):
    walk = folder.name
    body, log = paired_report.decisions(folder)
    clock = np.median([r["wall"] - r["robot_clock"] for r in log])
    start = log[0]["wall"] - log[0]["time"]
    stop = body["began"] + body["log"][-1][0] + clock - start
    with np.load(out / f"{walk}.npz") as z:
        q, times, origin = z["ramp"], z["time"], z["origin"]
    view = mujoco.MjvCamera()
    view.lookat[:] = *origin[:2], .08
    view.distance, view.elevation = .84, -27.
    view.azimuth = settle_trial.heading(origin) + 135.
    options = mujoco.MjvOption()
    options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    left = 0 if walk[0] == "a" else 448
    result = []
    with Image.open(f"films/exp297-pair{walk[1]}.gif") as pair:
        for i in range(math.ceil((stop + times[0]) * 4), math.floor((stop + times[-1]) * 4) + 1):
            pair.seek(i)
            t = i / 4 - stop
            robot.data.qpos[:] = q[np.argmin(abs(times - t))]
            mujoco.mj_forward(robot.model, robot.data)
            renderer.update_scene(robot.data, view, scene_option=options)
            image = Image.new("RGB", (896, 345), "white")
            image.paste(pair.crop((left + 4, 29, left + 444, 269)), (4, 35))
            image.paste(Image.fromarray(renderer.render()), (452, 35))
            draw = ImageDraw.Draw(image)
            why = "Requested rest" if requested else "Forced stop"
            draw.text((8, 8), f"Exp306   |   {walk.upper()}   |   Real robot   |   {why}", font=FONT, fill=INK)
            draw.text((451, 8), f"MuJoCo   |   Same gait targets, bare floor   |   {t:+.2f} s", font=FONT, fill=BLUE)
            draw.text((8, 281), "Time from last gait sample. Final position error (cm), not distance to the mat:",
                      font=FONT, fill=INK)
            for j, h in enumerate(("inf", "1.3", "1.8", "2.3")):
                a, b = [float(rows[walk, h, rule]["error_cm"]) for rule in ("freeze", "ramp")]
                tag = "As filmed" if not j else f"If H = {h} m"
                draw.text((8 + 222 * j, 301), tag, font=FONT, fill=INK)
                draw.text((8 + 222 * j, 320), f"Still {a:.1f}  /  3D {b:.1f}",
                          font=FONT, fill=GREEN if b < a else RED)
            result.append(image)
    return result + [result[-1]] * 5


def main(directory, out):
    rows = {(r["walk"], r["height"], r["model"]): r for r in guard_report.read(out / "motion.tsv")}
    robot = walker.Walker()
    with mujoco.Renderer(robot.model, 240, 440) as renderer:
        for r in guard_report.read(out / "evidence.tsv"):
            walk = r["walk"]
            if (walk, "inf", "ramp") in rows:
                images = frames(directory / walk, out, robot, renderer, rows, int(r["requested"]))
                save_gif(images, out / f"exp306-{walk}.gif", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.directory, args.out)
