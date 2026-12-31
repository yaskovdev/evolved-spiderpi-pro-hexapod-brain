"""Exp392. Show when a short reading could reach the client, not an obstacle map."""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

from robot import echo_history, guard_report
from robot.echo_clock import HZ
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

WIDTH, HEIGHT, SPAN = 936, 158, 4.


def panel(draw, y, label, start, elapsed, rows, latest):
    def x(t):
        return 89 + round(142 * (t - start))

    now = start + elapsed
    draw.text((10, y), f"{label.upper()}     Pi clock: {now:.2f} s", fill=INK, font=FONT)
    for step, name in enumerate(("Poll", "Last", "Twelve")):
        line = y + 39 + 34 * step
        draw.text((10, line - 8), name, fill=INK, font=FONT)
        draw.rectangle((x(start) - 7, line - 13, x(start + SPAN) + 7, line + 13), fill=FAINT)
    for tick in range(math.ceil(start), math.floor(start + SPAN) + 1):
        draw.text((x(tick) - 8, y + 126), f"{tick}s", fill=INK, font=FONT)
    for row in rows:
        tick = int(row["tick"])
        when, receipt = tick / HZ, float(row["request"])
        if not start <= when <= now:
            continue
        short = echo_history.short(float(row["raw"]))
        color = RED if short else "#9dabb9"
        draw.circle((x(when), y + 39), 5, fill=color)
        if receipt > now:
            continue
        if tick in latest:
            draw.line((x(receipt), y + 26, x(receipt), y + 121), fill=BLUE, width=2)
            draw.circle((x(when), y + 73), 5, fill=color)
        if short and tick not in latest:
            draw.circle((x(when), y + 107), 8, outline=GREEN, width=2)
        draw.circle((x(when), y + 107), 5, fill=color)
    draw.line((x(now), y + 23, x(now), y + 123), fill=INK)


def film(out):
    runs = [r for r in guard_report.read(out / "runs.tsv") if r["capacity"] == "12" and r["slack_ms"] == "2"
            and r["schedule"] == "0" and not int(r["possible"])]
    # Show both ends of the delay range and the longest missing burst.
    cases = [min(runs, key=lambda r: float(r["max_ms"])), max(runs, key=lambda r: float(r["max_ms"])),
             max(runs, key=lambda r: int(r["length"]))]
    rows = [r for r in guard_report.read(out / "arrivals.tsv") if r["slack_ms"] == "2" and r["schedule"] == "0"]
    frames = []
    for i in range(round(SPAN * HZ) + 1):
        image = Image.new("RGB", (WIDTH, 83 + HEIGHT * len(cases)), "white")
        draw = ImageDraw.Draw(image)
        draw.text((10, 7), "Exp392   |   Real board reads and Last vs replayed Twelve    |    No new actions",
                  fill=INK, font=FONT)
        for j, r in enumerate(cases):
            walk = r["walk"]
            y = 36 + HEIGHT * j
            start = int(r["first"]) / HZ - 1.4
            part = [p for p in rows if p["walk"] == walk]
            latest = {int(p["tick"]) for p in part if p["capacity"] == "1"}
            full = [p for p in part if p["capacity"] == "12"]
            panel(draw, y, walk, start, i / HZ, full, latest)
            stamp = next(p for p in full if p["tick"] == r["tick"])
            if float(stamp["request"]) <= start + i / HZ:
                draw.text((697, y + 25), f"Missed run at {int(r['first']) / HZ:.1f} s", fill=RED, font=FONT)
                draw.text((697, y + 53), "Most recent short read", fill=INK, font=FONT)
                low, high = math.floor(float(r["min_ms"])), math.ceil(float(r["max_ms"]))
                draw.text((697, y + 75), f"{low}-{high} ms old on receipt", fill=GREEN, font=FONT)
        draw.text((10, image.height - 45), "Red: below 60 cm      Blue: client request      Green: recovered short read",
                  fill=INK, font=FONT)
        draw.text((10, image.height - 24), "Dots stay at the nominal poll time. The lower rows fill only on receipt.",
                  fill=INK, font=FONT)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 26, out / "exp392-history.gif", 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
