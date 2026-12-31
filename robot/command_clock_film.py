"""Exp366. Sonar polls, client snapshots and first new gait commands, all on the Pi clock."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import guard_report
from robot.echo_clock import HZ
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

PANELS = (("a1", .8, "3.0-3.4 s: first of three short polls delivered"),
          ("b6", .8, "2.4-2.8 s: three short polls, none delivered"),
          ("b1", 18.8, "A long hold of the old command"))
SPAN, WIDTH, HEIGHT = 4.8, 938, 169


def panel(d, y, name, start, note, elapsed, reads, commands):
    def x(t):
        return 66 + round((t - start) * 176)

    def level(value):
        return y + 111 - round(39 * min(float(value), 2.))

    now = start + elapsed
    d.text((10, y + 3), f"{name.upper()}     {note}", font=FONT, fill=INK)
    d.text((818, y + 3), f"Pi: {now:5.2f} s", font=FONT, fill=INK)
    d.rectangle((x(start), level(2), x(start + SPAN), level(0)), fill=FAINT)
    d.line((x(start), level(.6), x(start + SPAN), level(.6)), fill="#dfb99f")
    for value, label in ((2, "2+ m"), (.6, "0.60"), (0, "0")):
        d.text((14, level(value) - 8), label, font=FONT, fill=INK)
    for t in range(int(start) + 1, int(start + SPAN) + 1):
        d.line((x(t), level(2), x(t), y + 138), fill="#c8d6dd")
        d.text((x(t) - 7, y + 138), f"{t}s", font=FONT, fill=INK)
    for r in reads:
        t = int(r["tick"]) / HZ
        if r["walk"] == name and start <= t <= now and r["raw"]:
            v = float(r["raw"])
            d.circle((x(t), level(v)), 4, fill=RED if 0. < v < .6 else INK)
    for r in commands:
        t = float(r["request"])
        if r["walk"] != name or not start <= t <= now:
            continue
        d.circle((x(t), level(r["reading"])), 8, outline=BLUE, width=2)
        end = float(r["end"])
        d.rectangle((x(t), y + 119, x(min(now, end)), y + 130), fill="#efba58")
        if now >= end:
            d.line((x(end), y + 115, x(end), y + 134), fill=GREEN, width=3)
            left = x(t) + 5 if x(end) - x(t) > 72 else x(end) + 4
            d.text((left, y + 117), f"{round(1000 * (end - t))} ms", font=FONT, fill=INK)
    d.line((x(now), y + 24, x(now), y + 135), fill="#889baa")


def film(out):
    reads = [r for r in guard_report.read(out / "polls.tsv") if r["slack_ms"] == "2"]
    commands = guard_report.read(out / "commands.tsv")
    frames = []
    for i in range(round(SPAN * HZ) + 1):
        image = Image.new("RGB", (WIDTH, HEIGHT * len(PANELS) + 66), "white")
        d = ImageDraw.Draw(image)
        d.text((10, 6), "Exp366     Real approaches     |     Sonar on the nominal gait clock, client on snapshot time",
               fill=INK, font=FONT)
        for j, args in enumerate(PANELS):
            panel(d, 34 + HEIGHT * j, *args, i / HZ, reads, commands)
        y = image.height - 27
        for x, label, color in ((10, "Dot: sonar", INK), (117, "Red: under 60 cm", RED), (267, "Ring: client", BLUE),
                                (390, "Gold: waiting for first changed tick", "#a26006"),
                                (665, "Green: target logged, not footfall", GREEN)):
            d.text((x, y), label, fill=color, font=FONT)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 32, out / "exp366-clocks.gif", 16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
