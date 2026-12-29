"""Explain exp276's single look, including a false echo, from the archived predictions and observations."""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from robot.fork_film import BLUE, FAINT, FONT, GREEN, INK, RED, load
from spider.show import save_gif


def film(directory, row):
    seed, case = row["seed"], row["case"]
    old, new = (json.loads(row[k]) for k in ("old", "new"))
    turn = int(row["angle"])
    frames = []
    for t in range(15):
        image = Image.new("RGB", (830, 384), "white")
        d = ImageDraw.Draw(image)
        d.text((14, 9), f"One sonar reading  |  Seed {seed}  |  {case}  |  "
               + ("noisy probe" if int(row["stress"]) else "ordinary probe"), fill=INK, font=FONT)
        d.text((14, 44), "Predicted ranges (m)", fill=INK, font=FONT)
        d.text((252, 44), "Return", fill=BLUE, font=FONT)
        d.text((369, 44), "New place", fill=RED, font=FONT)
        d.text((510, 44), "Difference", fill=INK, font=FONT)
        for j, (i, angle, label) in enumerate(((1, 45, "Left"), (0, 0, "Ahead"), (2, -45, "Right"))):
            y = 75 + 65 * j
            selected = t >= 2 and angle == turn
            d.rectangle((10, y, 612, y + 57), fill="#d3eddf" if selected else FAINT)
            d.text((22, y + 18), label, fill=INK, font=FONT)
            for k, (value, color) in enumerate(((old[i], BLUE), (new[i], RED))):
                if value is not None:
                    d.line((100, y + 17 + k * 22, 100 + 92 * value, y + 17 + k * 22), color, 4)
                    d.text((110 + 92 * value, y + 7 + k * 22), f"{value:.2f}", fill=color, font=FONT)
            if old[i] is not None and new[i] is not None:
                d.text((527, y + 18), f"{abs(old[i] - new[i]):.2f}", fill=INK, font=FONT)
        a = math.radians(turn) * min(1., max(0., (t - 2) / 9))
        d.circle((680, 173), 24, outline=INK, width=3)
        for side in (-1, 1):
            d.line((680, 173, 680 + 125 * math.cos(a + side * 0.14), 173 - 125 * math.sin(a + side * 0.14)),
                   fill="#a3bac7", width=2)
        d.line((680, 173, 680 + 105 * math.cos(a), 173 - 105 * math.sin(a)), fill=GREEN, width=4)
        text = "Compare predictions" if t < 2 else "Face the largest difference"
        if t >= 12:
            text = f"Measured {float(row['measured']):.2f} m"
            if t == 14:
                text += f"     Decision: {row['decision']}"
                text += "     Misleading replacement echo" if int(row["replaced"]) else ""
        d.text((16, 289), text, font=FONT, fill=INK)
        d.text((16, 344), "Schematic turn in place. The three directions are predicted before one is observed.",
               font=FONT, fill=INK)
        frames.extend([image] * (12 if t == 14 else 5 if t in (0, 2, 12) else 1))
    save_gif(frames, directory / f"exp276-{case}-{seed}.gif", 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for r in load(args.directory, "probes"):
        if r["policy"] == "turn" and r["case"] == "return" and (r["seed"], r["stress"]) in (
                ("270003", "0"), ("270112", "1")):
            film(args.directory, r)
