"""Exp313. Green, foil and distant controls, displayed at the sounder's own scheduled slots."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

PLACES = (("disc-c0.5", "Green 50 cm"), ("disc-c1.0", "Green 1 m"), ("disc-c1.5", "Green 1.5 m"),
          ("mat-c0.5", "Foil 50 cm"))


def film(directory):
    rows = guard_report.read(directory / "samples.tsv")
    samples = {r["walk"]: [] for r in rows}
    for r in rows:
        samples[r["walk"]].append(float(r["echo"]))
    frames = []
    for i in range(20):
        image = Image.new("RGB", (890, 439), "white")
        draw = ImageDraw.Draw(image)
        draw.text((12, 10), f"Exp313   |   Real sonar, treading at the taped marks   |   Slot {i+1}/20", INK, font=FONT)
        draw.text((12, 37), "Nominal position", INK, font=FONT)
        draw.text((168, 37), "Recording", INK, font=FONT)
        draw.text((285, 37), "Scheduled reads, 5 Hz", INK, font=FONT)
        draw.text((731, 37), "Now", INK, font=FONT)
        draw.text((821, 37), "Short", INK, font=FONT)
        for p, (name, label) in enumerate(PLACES):
            top = 61 + p * 73
            draw.rectangle((10, top, 876, top + 68), FAINT)
            draw.text((18, top + 34), label, fill=GREEN if p < 3 else INK, font=FONT, anchor="lm")
            for j, suffix in enumerate(("e100", "eauto")):
                y = top + 17 + j * 33
                data = samples[f"{name}-{suffix}"][:i + 1]
                draw.text((168, y), "10 ms" if j == 0 else "Auto", INK, anchor="lm", font=FONT)
                for k, r in enumerate(data):
                    x = 291 + k * 21
                    if 0. < r < 4.:
                        draw.circle((x, y), 7, RED if r < .6 else BLUE)
                    else:
                        draw.text((x, y), "x", INK, anchor="mm", font=FONT)
                text = f"{data[-1] * 100:.1f} cm" if 0. < data[-1] < 4. else "-"
                draw.text((731, y), text, INK, font=FONT, anchor="lm")
                draw.text((833, y), str(sum(0. < v < .6 for v in data)), RED, anchor="mm", font=FONT)
        draw.text((12, 370), "Red: below 60 cm. Blue: longer in range. x: no usable range. "
                  "Exposure identifies the recording, not the cause.", INK, font=FONT)
        draw.text((12, 399), "At 11 cm height and 16 degrees down: near green rim 39.0 cm. "
                  "Floor 39.9 cm even with the disc far away.", INK, font=FONT)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 8, directory / "exp313-mat.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    film(parser.parse_args().directory)
