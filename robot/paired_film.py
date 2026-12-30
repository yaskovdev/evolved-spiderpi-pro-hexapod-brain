"""Exp297. Pair the overhead films by elapsed time and show the commands actually sent."""
import argparse
import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from robot.local_film import BLUE, FONT, GREEN, INK, RED
from robot.paired_report import ORDER, decisions
from spider.show import save_gif

REASONS = {"rest": "Requested rest", "stall": "Forced: stall signal", "lost": "Forced: tracking lost",
           "timeout": "Time limit", "edge": "Forced: safety boundary"}


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def film(folder, result, steps):
    body, log = decisions(folder)
    start = log[0]["wall"] - log[0]["time"]
    clock = np.median([r["robot_clock"] - r["wall"] for r in log])
    stop = body["began"] + body["log"][-1][0] - clock - start
    room = float((folder / "room.start").read_text().split("start ")[1].split()[0])
    cap = cv2.VideoCapture(str(folder / "room.mov"))
    frames = []
    label = "A   Existing" if not steps else "B   Local target + step check"
    try:
        while cap.grab():
            elapsed = room - start + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if elapsed < len(frames) / 4:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"missing frame in {folder}")
            # Show only the experimental floor. Obscure the labels above the box's bottom edge.
            view = frame[336:1104, :1408]
            view[:68, 638:918] = cv2.GaussianBlur(view[:68, 638:918], (41, 41), 10)
            view = cv2.resize(view, (440, 240), interpolation=cv2.INTER_AREA)
            image = Image.new("RGB", (448, 299), "white")
            image.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (4, 29))
            draw = ImageDraw.Draw(image)
            draw.text((8, 6), f"Pair {folder.name[1:]}    {label}", font=FONT, fill=INK)
            draw.text((432, 6), f"{elapsed:.1f} s", font=FONT, fill=INK, anchor="ra")
            i = sum(r["sent_time"] <= elapsed for r in log) - 1
            if elapsed >= stop:
                text = REASONS[result["stop"]]
                colour = GREEN if result["stop"] == "rest" else RED
            elif i < 0:
                text, colour = "Standing", INK
            else:
                turn, forward, left = log[i]["command"]
                changed = steps and int(steps[i]["changed"])
                text = f"Turn {turn:+.2f}   forward {forward:+.2f}   left {left:+.2f}"
                if changed:
                    text += "   |   step changed"
                colour = BLUE if changed else INK
            draw.text((8, 276), text, font=FONT, fill=colour)
            frames.append(image)
            if elapsed >= stop + 4.2:
                break
    finally:
        cap.release()
    if not frames or elapsed < stop + 4:
        raise ValueError(f"missing end of {folder}")
    return frames


def camera(directory, steps, out):
    frames = []
    for name in ("b3", "b6"):
        folder = directory / name
        rows = [r for r in steps if r["walk"] == name]
        for i, (r, step) in enumerate(zip(decisions(folder)[1], rows, strict=True), 1):
            panel = Image.new("RGB", (762, 320), "white")
            draw = ImageDraw.Draw(panel)
            draw.text((9, 7), f"{name.upper()}   Frame {i}   |   {r['time']:.2f} s   |   Recorded walk, not a new path",
                      font=FONT, fill=INK)
            with Image.open(folder / "frames" / r["frame"]) as image:
                panel.paste(image.resize((380, 285)), (6, 29))
            draw.text((402, 49), "Translation                           Forward          Left", font=FONT, fill=INK)
            for k, (text, f, s, color) in enumerate((("Before check", "forward", "side", INK),
                                                    ("Actually sent", "sent_f", "sent_s", BLUE),
                                                    ("Green as floor", "filled_f", "filled_s", GREEN))):
                y = 81 + 32 * k
                draw.text((402, y), text, font=FONT, fill=color)
                for x, key in ((578, f), (669, s)):
                    draw.text((x, y), f"{float(step[key]):+.2f}", font=FONT, fill=color)
            source = step["source_frames"]
            if source:
                draw.text((402, 205), f"Changing frame {source} alone changes this step.", font=FONT, fill=RED)
            draw.text((402, 250), "Negative left means right.", font=FONT, fill=INK)
            draw.text((402, 274), "Same teacher proposal and past motion.", font=FONT, fill=INK)
            frames.append(panel)
    save_gif(frames, out / "exp297-camera.gif", 1)


def main(directory, out):
    results = {r["walk"]: r for r in table(directory / "approaches.tsv")}
    steps = table(directory / "steps.tsv")
    camera(directory, steps, out)
    for pair in range(1, len(ORDER) + 1):
        a, b = f"a{pair}", f"b{pair}"
        left = film(directory / a, results[a], [])
        right = film(directory / b, results[b], [r for r in steps if r["walk"] == b])
        frames = []
        for i in range(max(len(left), len(right))):
            image = Image.new("RGB", (896, 299))
            image.paste(left[min(i, len(left) - 1)])
            image.paste(right[min(i, len(right) - 1)], (448, 0))
            frames.append(image)
        # The ordinary GIF palette loses the small patches of green in the robot's shadow.
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "896x299",
                        "-r", "10", "-i", "-", "-filter_complex",
                        "split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=none",
                        "-final_delay", "130", str(out / f"exp297-pair{pair}.gif")],
                       input=b"".join(image.tobytes() for image in frames), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.directory, args.out)
