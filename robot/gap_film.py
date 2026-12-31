"""Exp311. Show the real sonar samples and first possible interventions on the unaltered walks."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from robot import gap_replay, guard_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED
from spider.show import save_gif

LEFT, RIGHT, HEIGHT = 64, 644, 165
LABELS = ("Under 25 cm", "Under 60 cm", "Current arc", "Last second")


def panel(draw, top, label, ticks, events, seconds, now, *, rules=gap_replay.RULES, labels=LABELS):
    def x(t):
        return LEFT + (RIGHT - LEFT) * t / seconds

    def y(r):
        return top + 135 - 132 * min(.8, r)

    draw.text((12, top), label, font=FONT, fill=INK)
    draw.rectangle((LEFT, y(.8), RIGHT, y(0)), fill=FAINT)
    gap = events[rules[0]]["gap"]
    if gap:
        last = float(gap)
        draw.rectangle((LEFT, y(.8), x(last - .5), y(0)), fill="#d0ebdc")
        draw.rectangle((x(last), y(.8), x(last + .25), y(0)), fill="#ffddc6")
        draw.text((RIGHT, top), f"Early by {last - .5:.2f} s    Last gap {last:.2f} s", anchor="ra", font=FONT, fill=INK)
    for d in (.25, .60):
        draw.line((LEFT, y(d), RIGHT, y(d)), "#a6b3c1")
        draw.text((LEFT - 7, y(d)), f"{d:.2f}", anchor="rm", font=FONT, fill=INK)
    for sec in range(int(seconds) + 1):
        draw.text((x(sec), y(0) + 3), str(sec), anchor="ma", fill=INK, font=FONT)
    for r in ticks:
        t, d = float(r["time"]), float(r["echo"])
        if t > now:
            break
        if r["usable"] == "0":
            draw.text((x(t), y(.8)), "x", anchor="mm", fill=INK, font=FONT)
        else:
            draw.circle((x(t), y(d)), 3, fill=BLUE if d <= .8 else None, outline=BLUE)
            if r.get("restart") == "1":
                draw.circle((x(t), y(d)), 6, outline=RED, width=2)
    draw.line((x(now), y(.8), x(now), y(0)), INK)
    for i, (rule, title) in enumerate(zip(rules, labels, strict=True)):
        event = events[rule]
        first = event["first"]
        when, colour = "-", INK
        if first and float(first) <= now:
            when = f"{float(first):.2f} s"
            colour = BLUE if not gap else GREEN if int(event["early"]) else RED
        h = top + 33 + 26 * i
        draw.text((668, h), title, font=FONT, fill=INK)
        draw.text((848, h), when, anchor="ra", font=FONT, fill=colour)


def film(out, title, walks, seconds, *, study="311", rules=gap_replay.RULES, labels=LABELS):
    ticks = guard_report.read(out / "ticks.tsv")
    firsts = guard_report.read(out / "first.tsv")
    data = [(label, [r for r in ticks if r["walk"] == walk],
             {r["rule"]: r for r in firsts if r["walk"] == walk and r.get("phase", "all") == "all"
              and r.get("threshold", "any") == "any"}) for walk, label in walks]
    frames = []
    for step in range(10 * seconds + 1):
        now = step / 10
        image = Image.new("RGB", (866, 95 + HEIGHT * len(data)), "white")
        draw = ImageDraw.Draw(image)
        draw.text((12, 8), f"Exp{study}   |   Recorded sonar (m)   |   Walking time {now:.1f} s", font=FONT, fill=BLUE)
        draw.text((668, 8), "First intervention", font=FONT, fill=INK)
        for i, (label, rows, events) in enumerate(data):
            panel(draw, 39 + i * HEIGHT, label, rows, events, seconds, now, rules=rules, labels=labels)
        key = "Red ring: track reset." if "restart" in ticks[0] else "Dots: fresh readings."
        draw.text((12, image.height - 49), f"{key} Open: above 0.8 m. x: out of range. "
                  "First warnings only, no command changed.", fill=INK, font=FONT)
        draw.text((12, image.height - 26), "Green: at least 0.5 s left. Orange: visible gap lost in projection, "
                  "not measured contact. No band: no timing.", fill=INK, font=FONT)
        frames.append(image)
    save_gif(frames + [frames[-1]] * 12, out / f"exp{study}-{title}.gif", 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    path = parser.parse_args().out
    film(path, "box", [("wall-fold-5", "5   Broad face"), ("wall-fold-8", "8   Corner"),
                       ("wall-fold-10", "10   Corner again")], 4)
    film(path, "controls", [("chair-3", "Chair 3   Caught, time unknown"), ("a1", "A1   Likely clean landing"),
                            ("a2", "A2   Likely clean landing")], 8)
