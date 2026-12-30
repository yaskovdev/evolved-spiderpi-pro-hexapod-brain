"""Exp278: the onboard evidence up to the recorded decision, then the separately measured resting outcome."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

from robot.local_film import FAINT, FONT, GREEN, INK, RED
from robot.mat_replay import CAPTURES
from spider.show import save_gif


def film(directory, commands, rows, part):
    frames = []
    for offset in range(-9, 1):
        image = Image.new("RGB", (996, 390), "white")
        d = ImageDraw.Draw(image)
        title = f"{-offset} s before the command" if offset else "Lie command"
        d.text((8, 8), f"28 Dec    |    {title}    |    Yellow: tracked pixel    |    No warning does not mean contact",
               fill=INK, font=FONT)
        for j, command in enumerate(commands):
            x = j * 332 + 6
            walk = int(command["walk"])
            time = float(command["time"]) + offset
            r = rows.get((walk, round(time)))
            d.rectangle((x, 34, x + 319, 381), fill=FAINT)
            d.text((x + 5, 39), f"Walk {walk}    |    {time:.0f} s", fill=INK, font=FONT)
            if r is None:
                d.text((x + 8, 75), "No fresh frame", fill=INK, font=FONT)
                continue
            with Image.open(CAPTURES / f"frames{walk}" / r["frame"]) as raw:
                image.paste(raw.resize((320, 240)), (x, 64))
            if r["u"]:
                d.circle((x + int(r["u"]) / 2, 64 + int(r["v"]) / 2), 7, outline="#ffcf00", width=3)
            msg = "No patch" if r["raw"] == "0" else "Green, no recent match"
            if r["lower"]:
                msg = f"At least {100 * float(r['lower']):.0f} cm ahead    |    " + (
                    "Too far" if int(r["veto"]) else "Open")
            d.text((x + 5, 311), msg, fill=RED if int(r["veto"]) else INK, font=FONT)
            prob = f"{100 * float(r['joint']):.0f}%" if r["joint"] else "unknown"
            d.text((x + 5, 333), f"One-look replay: overlap {prob}", fill=INK, font=FONT)
            if not offset:
                hit = float(command["rest"]) >= 0
                d.text((x + 5, 356), "Later rest: " + ("likely overlap" if hit else "miss"),
                       fill=GREEN if hit else RED, font=FONT)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 8, directory / f"exp278-{part}.gif", 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    with (directory / "commands.tsv").open() as f:
        commands = list(csv.DictReader(f, delimiter="\t"))
    with (directory / "frames.tsv").open() as f:
        rows = {(int(r["walk"]), round(float(r["time"]))): r for r in csv.DictReader(f, delimiter="\t") if int(r["fresh"])}
    for part, ids in (("approach", [0, 2, 6]), ("misses", [1, 3, 5])):
        film(directory, [commands[i] for i in ids], rows, part)
