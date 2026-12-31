"""Exp363. Heading changes and signed errors relative to the real gyro at the 5 Hz cuts."""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report, turn_bearings
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

WIDTH, HEIGHT = 318, 425
KEYS = (("gyro", "Real gyro", INK), ("phone", "Tag", "#9252a7"), ("body", "Body", BLUE),
        ("sensor", "Sensor", GREEN), ("rate", "Rate", RED), ("lag", "Lag", "#b77d13"))
RESPONSE = (("gyro", "Real gyro", INK), ("both", "Fitted", GREEN), ("body", "Body", BLUE),
            ("delay", "Delay", "#9252a7"), ("rate", "Rate", RED), ("still", "Still", "#b77d13"))


def value(row, field):
    return float(row[field] or "nan")


def panel(rows, i, span, keys=KEYS):
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    d = ImageDraw.Draw(image)
    if i >= len(rows):
        d.text((12, 10), f"{rows[0]['turn']}   |   End of recording", font=FONT, fill=INK)
        return image
    r = rows[i]
    name = f"{r['turn']}    |    {float(r['command']):+g}    |    {int(r['tick']) / 25:.1f} s"
    d.text((10, 5), name, font=FONT, fill=INK)
    centre = x, y = WIDTH // 2, 139

    def point(deg, radius):
        a = math.radians(deg)
        return x + radius * math.cos(a), y - radius * math.sin(a)

    gyro = value(r, "gyro")
    d.circle(centre, 104, fill=FAINT)
    d.pieslice((x - 104, y - 104, x + 104, y + 104), -gyro - turn_bearings.HALF, -gyro + turn_bearings.HALF,
               fill="#c4d4e4")
    d.line((centre, point(0, 104)), fill="white", width=2)
    d.text((x + 107, y - 8), "0", font=FONT, fill=INK)
    y0, scale = 311, 57 / span
    height = scale * turn_bearings.HALF
    d.rectangle((12, y0 - height, WIDTH - 13, y0 + height), fill=FAINT)
    d.line((12, y0, WIDTH - 13, y0), fill="#b6c7d2")
    for j, (key, label, colour) in enumerate(keys):
        angle = value(r, key)
        text = f"{angle:+.1f}" if math.isfinite(angle) else "--"
        d.text((14 + j % 2 * 153, 370 + j // 2 * 17), f"{label}  {text}", font=FONT, fill=colour)
        radius = 104 - j * 10
        if math.isfinite(angle):
            d.line((point(angle, 0 if not j else radius - 9), point(angle, radius)), fill=colour, width=3)
            d.circle(point(angle, radius), 3, fill=colour)
        if not j or key == "still":
            continue
        last = None
        for row in rows[:i + 1]:
            error = value(row, key) - value(row, "gyro")
            if not math.isfinite(error):
                last = None
                continue
            p = 12 + (WIDTH - 25) * int(row["tick"]) / 125, y0 - scale * error
            if last is not None and key != "phone":
                d.line((last, p), fill=colour, width=2)
            d.circle(p, 2, fill=colour)
            last = p
    return image


def film(out, names, response=False):
    cuts = guard_report.read(out / "cuts.tsv")
    keys = RESPONSE if response else KEYS
    if response:
        cuts = [r for r in cuts if int(r["tick"]) <= 100]
    groups = [[r for r in cuts if r["turn"] == name] for name in names]
    if not all(groups):
        raise ValueError("unknown turn")
    span = max(12, math.ceil(max(abs(value(r, k) - value(r, "gyro")) for rows in groups
                                 for r in rows for k, _, _ in keys if k != "still")))
    title = "Exp365" if response else "Exp363"
    note = "Heading only: Still" if response else "Dots: tag fixes only"
    frames = []
    for i in range(max(map(len, groups))):
        frame = Image.new("RGB", (WIDTH * len(groups), HEIGHT + 38), "white")
        for j, rows in enumerate(groups):
            frame.paste(panel(rows, i, span, keys), (j * WIDTH, 0))
        ImageDraw.Draw(frame).text((12, HEIGHT + 7), f"{title}   |   Degrees from start   |   Below: estimate minus "
                                  f"real gyro (+/-{span} deg)   |   Shaded: +/-8 deg   |   {note}",
                                  font=FONT, fill=INK)
        frames.append(frame)
    save_gif(frames + [frames[-1]] * 6, out / ("exp365-response.gif" if response else "exp363-bearings.gif"), 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("turns", nargs=3)
    parser.add_argument("--response", action="store_true", help="exp365: compare gait transforms through four seconds")
    args = parser.parse_args()
    film(args.out, args.turns, args.response)
