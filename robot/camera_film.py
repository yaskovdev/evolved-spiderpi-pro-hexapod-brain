"""Exp317. Show the synthetic image beside both instruments' reports. Never display real room frames."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import camera_replay, echo_poses, guard_report, start_views
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif


def panel(out, row, previous):
    walk, k = row["walk"], int(row["decision"])
    canvas = Image.new("RGB", (820, 405), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"Exp317    |    {walk.upper()}    |    Decision {k}    |    "
              f"Estimated exposure {float(row['capture']):.2f} s    |    Matched XY and yaw", font=FONT, fill=INK)
    timed = int(row["timed"])
    if timed:
        with Image.open(out / f"{walk}-{k}.jpg") as frame:
            canvas.paste(frame.resize((432, 324)), (10, 40))
    else:
        draw.text((50, 160), "No overhead fix within 0.20 s", font=FONT, fill=RED)
    draw.text((12, 373), "MuJoCo view, not footage of the room", font=FONT, fill=INK)
    for j, (key, name, seen) in enumerate((("real", "Robot", "seen"), ("rgb", "Rendered", "predicted"))):
        x = 535 + j * 140
        draw.text((x, 40), name, fill=INK, font=FONT)
        if j and not timed:
            continue
        visible = int(row[seen])
        draw.text((x, 65), "Mat" if visible else "No mat", fill=GREEN if visible else INK, font=FONT)
        for i in range(7):
            y = 102 + i * 36
            if not j:
                draw.text((456, y), {0: "Left", 3: "Centre", 6: "Right"}.get(i, ""), font=FONT, fill=INK)
            field = f"{key}{6 - i}"
            distance = float(row[field])
            near = distance <= camera_replay.NEAR
            colour = RED if near else BLUE
            if near and previous and float(previous[field]) <= camera_replay.NEAR:
                draw.rectangle((x - 7, y - 4, x + 111, y + 26), fill=FAINT, outline=RED)
            draw.text((x, y), f"{100 * distance:.0f} cm", font=FONT, fill=colour)
            draw.rectangle((x, y + 18, x + round(50 * distance), y + 21), fill=colour)
    draw.text((457, 373), "Red: up to 70 cm    Box: twice in succession", font=FONT, fill=RED)
    return canvas


def film(out):
    rows = guard_report.read(out / "views.tsv")
    pages = []
    previous = None
    for r in rows:
        if float(r["lag"]) != start_views.LAGS[0] or float(r["height"]) != echo_poses.HEIGHTS[0]:
            continue
        if r["walk"] != "a1" and int(r["walk"][1:]) < 4:
            continue
        first = int(r["decision"]) == 1
        image = panel(out, r, None if first else previous)
        pages.extend([image] * (5 if first else 3))
        previous = r
    save_gif(pages, out / "exp317-camera.gif", 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
