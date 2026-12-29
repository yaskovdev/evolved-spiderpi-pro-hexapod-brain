"""Show the actual masked views behind the two cosine scores in exp274."""
import argparse
import csv
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from robot import mat_replay as replay
from robot.view_check import without_mat
from spider.show import save_gif


def film(directory, name, rows):
    walk = int(rows[0]["walk"])
    with (replay.CAPTURES / f"walk{walk}.jsonl").open() as f:
        log = [json.loads(line) for line in f]
    font = ImageFont.load_default(15)
    ink = "#203046"
    frames = []
    control = "direction" in rows[0]
    for r in rows:
        for stage in range(3):
            im = Image.new("RGB", (800, 422), "white")
            draw = ImageDraw.Draw(im)
            delay = float(r.get("available", "0"))
            draw.text((14, 8), f"Walk {walk}   |   Visits at {r['reference_time']} and {r['time']} s"
                      f"   |   +{delay:g} s of later views", font=font, fill=ink)
            for k, caption in enumerate(("True shift", "1 m off") if control else ("Return", "New mark"), 1):
                left = 10 + 398 * (k - 1)
                draw.rectangle((left, 40, left + 380, 359), fill="#f1f5f9")
                count = int(r[f"comparable{k}"])
                draw.text((left + 10, 49), f"{caption}    |    {count} comparable pairs", font=font, fill=ink)
                if count:
                    for j, label in enumerate(("ref", "visit")):
                        if stage < j:
                            continue
                        x = log[int(r[f"{label}{k}"])]
                        path = replay.CAPTURES / f"frames{walk}" / x["frame"]
                        frame, _ = without_mat(cv2.imread(str(path)))
                        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        im.paste(image.resize((164, 123)), (left + 10, 76 + 133 * j))
                        draw.text((left + 188, 116 + 133 * j), f"{label}   {x['time']:.2f} s", font=font, fill=ink)
                    if stage == 2:
                        draw.text((left + 188, 303), f"cosine {float(r[f'cos{k}']):.3f}", font=font, fill=ink)
                else:
                    draw.text((left + 10, 162), "No comparable view", font=font, fill=ink)
            if stage == 2:
                draw.text((16, 378), f"Image: {r['choice']}     |     Constant: {r['constant']}"
                          f"     |     Seven rays: {r['rays']}", font=font, fill=ink)
            frames.extend([im] * (2 if stage < 2 else 6))
    save_gif(frames, directory / f"exp274-{name}.gif", fps=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with (args.directory / "looks.tsv").open() as f:
        looks = list(csv.DictReader(f, delimiter="\t"))
    with (args.directory / "pairs.tsv").open() as f:
        pairs = list(csv.DictReader(f, delimiter="\t"))
    for t in ("92.01", "169.01"):
        film(args.directory, f"walk5-{int(float(t))}", [r for r in looks if r["walk"] == "5" and r["time"] == t])
    for choice in ("right", "wrong"):
        both = [r for r in pairs if r["choice"] == choice and min(int(r[f"comparable{k}"]) for k in (1, 2))]
        if both:
            film(args.directory, choice, [max(both, key=lambda r: abs(float(r["cos1"]) - float(r["cos2"])))])
