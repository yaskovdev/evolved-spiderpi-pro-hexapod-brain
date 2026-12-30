"""Exp327. Four real frames per placement and exposure, not a synthetic trajectory."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report, mat_detector, repeat_views
from robot.local_film import BLUE, FONT, GREEN, INK, RED
from spider.show import save_gif

PANELS = {
    "hold": (("c1.0", "1 m ahead"), ("f1.4-r0.5", "1.4 m ahead, 0.5 m right"), ("c1.5-dim", "1.5 m, dim light")),
    "side": (("f0.94-r0.34", "1 m, 20 deg right"), ("f0.87-r0.5", "1 m, 30 deg right"),
             ("f1.3-r0.75", "1.5 m, 30 deg right")),
    "limits": (("c0.5", "0.5 m ahead"), ("c2.0", "2 m ahead"), ("c2.5", "2.5 m ahead")),
}


def film(out):
    groups = {}
    for r in guard_report.read(out / "readings.tsv"):
        if float(r["pitch"]) == 19. and float(r["phase"]) == .5:
            groups.setdefault(r["film"], []).append(r)
    paths = {p.stem: p for p in repeat_views.paths()}
    for name, panels in PANELS.items():
        frames = [Image.new("RGB", (990, 646), "white") for _ in range(4)]
        for k, frame in enumerate(frames):
            ImageDraw.Draw(frame).text((8, 8), f"Exp327   |   Real camera, treading   |   {k + .5:.1f} s"
                                       "   |   Top: 10 ms    Bottom: auto    |    1 = usable reading", font=FONT, fill=BLUE)
        for i, (place, label) in enumerate(panels):
            for j, exposure in enumerate(("e100", "eauto")):
                key = f"disc-{place}-{exposure}"
                by_frame = {int(r["frame"]): r for r in groups[key]}
                x, y = 330 * i + 5, 310 * j + 30
                history = ""
                for n, raw in enumerate(mat_detector.frames_of(paths[key])):
                    if n not in by_frame:
                        continue
                    row = by_frame[n]
                    history += row["usable"]
                    image = frames[int(row["step"])]
                    image.paste(Image.fromarray(raw[:, :, ::-1]).resize((320, 240)), (x, y + 25))
                    draw = ImageDraw.Draw(image)
                    draw.text((x, y + 3), label, font=FONT, fill=INK)
                    seen = int(row["usable"])
                    text = "Not detected"
                    if row["distance"]:
                        text = f"{float(row['distance']):.2f} m" + ("" if seen else " outside gate")
                    draw.text((x, y + 271), text, fill=GREEN if seen else RED, font=FONT)
                    draw.text((x + 315, y + 271), history, fill=INK, font=FONT, anchor="ra")
                if len(history) != 4:
                    raise ValueError("missing film frames")
        save_gif(frames + [frames[-1]], out / f"exp327-{name}.gif", 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
