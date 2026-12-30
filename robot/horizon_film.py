"""Exp302: show the same recorded step at all five time limits."""
import argparse
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from robot import approach_film, command_horizon, guard_report, lie_check, mat_replay
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED

ROWS = (("grey", "Contrast"), ("leg", "Matched foot"), ("hand", "Supplied feet"), ("echo", "Sonar"),
        ("grey_echo", "Contrast + sonar"), ("filled", "Floor edge"), ("filled_echo", "Edge + sonar"))


def panel(name, room, t, eye, step, gap):
    image = Image.new("RGB", (1038, 350), "white")
    draw = ImageDraw.Draw(image)
    draw.text((9, 7), f"{name.upper()}    |    Film {t:.2f} s    |    Recorded path", font=FONT, fill=INK)
    image.paste(approach_film.picture(room, 360), (8, 31))
    if not step:
        draw.text((381, 7), "Requested rest. No new step.", font=FONT, fill=GREEN)
        return image
    now = float(step["time"])
    draw.text((381, 7), f"Robot at decision {now:.2f} s", font=FONT, fill=INK)
    image.paste(approach_film.picture(eye, 272), (378, 31))
    draw.text((381, 249), f"Forward {float(step['forward']):+.2f}    Left {float(step['left']):+.2f}", font=FONT,
              fill=INK)
    draw.text((381, 276), "The warning did not steer this walk.", font=FONT, fill=INK)
    draw.text((665, 7), "Same command held for", font=FONT, fill=BLUE)
    for j, q in enumerate(command_horizon.QUARTERS):
        x = 817 + 48 * j
        draw.text((x, 43), f"{q / 4:g} s", font=FONT, anchor="mm", fill=INK)
        for i, (key, label) in enumerate(ROWS):
            y = 75 + i * 34
            if j == 0:
                draw.text((666, y), label, font=FONT, anchor="lm", fill=INK)
            n = int(step[q][key + "_count"])
            unknown = key in ("leg", "hand") and name not in ("w5", "w7")
            draw.rectangle((x - 22, y - 14, x + 22, y + 14), fill=RED if n >= 52 else FAINT)
            draw.text((x, y), "-" if unknown else str(n), font=FONT, anchor="mm", fill="white" if n >= 52 else INK)
    line, colour = "Return with no furniture contact seen", INK
    if gap is not None:
        dt = gap - now
        inside = .5 <= dt <= 3.
        line = f"Decision {abs(dt):.2f} s {'before' if dt > 0 else 'after'} last gap"
        line += "    |    In window" if inside else "    |    Too late" if dt < .5 else "    |    Earlier"
        colour = GREEN if inside else INK
    draw.text((9, 318), line, font=FONT, fill=colour)
    draw.text((665, 318), "Conflicts out of 256. Red from 52.", font=FONT, fill=RED)
    return image


def landing(name, rest, lag, steps, sectors, overhead):
    """Show the image responsible for a warning, which may no longer be the view at the decision."""
    number = int(name[1:])
    first = lie_check.log_of(number)[0]
    movie = overhead / f"walk{number}.mov"
    start = float(movie.with_suffix(".start").read_text().split("start ")[1].split()[0])
    offset = start - first["wall"] + first["time"] - lag
    rows = {float(r["time"]): r for r in steps
            if r["walk"] == name and r["action"] == "sent" and float(r["horizon"]) == 3.}
    frames = mat_replay.CAPTURES / f"frames{number}"
    cap = cv2.VideoCapture(str(movie))
    images = []
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, (rest - 12.25 - offset) * 1000)
        for t in [t for t in rows if 0 < round(rest - t, 2) <= 12] + [rest, rest + 1., rest + 2.]:
            while cap.grab():
                pts = offset + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if pts >= t:
                    break
            else:
                raise ValueError(f"missing end of {movie}")
            ok, room = cap.retrieve()
            if not ok or pts > t + .1:
                raise ValueError(f"missing frame at {t} in {movie}")
            image = Image.new("RGB", (780, 369), "white")
            draw = ImageDraw.Draw(image)
            draw.text((9, 7), f"{name.upper()}    |    {t:.2f} s    |    Actual path", font=FONT, fill=INK)
            image.paste(approach_film.picture(room[266:1166, :1200], 378), (8, 32))
            if t >= rest:
                draw.text((398, 8), "Rest requested. Likely overlap.", font=FONT, fill=GREEN)
            else:
                step = rows[t]
                warn = int(step["grey"])
                when = float(step["grey_when"]) if warn else t
                frame = rows[when]["frame"]
                eye = cv2.imread(str(frames / frame))
                if warn:
                    s = sectors[name, frame, int(step["grey_source"][-1])]
                    cv2.circle(eye, (int(s["u"]), int(s["v"])), 13, (0, 255, 255), 3)
                text = f"Source at {when:.2f} s    |    Age {t - when:.2f} s" if warn else "Current view"
                draw.text((398, 7), text, font=FONT, fill=RED if warn else INK)
                image.paste(approach_film.picture(eye, 378), (394, 32))
                line = f"3 s projection: {step['grey_count']}/256 conflicts" + ("    WARN" if warn else "")
                draw.text((398, 324), line, font=FONT, fill=RED if warn else INK)
            draw.text((9, 324), f"Rest at {rest:.2f} s. No intervention in replay.", font=FONT, fill=INK)
            draw.text((9, 346), "Yellow circle: strongest remembered return. Red at 52 conflicts.", font=FONT, fill=INK)
            images.append(image)
    finally:
        cap.release()
    return images


def main(runs, overhead, out):
    events = {"w" + e["walk"]: e for e in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    steps = guard_report.read(runs / "exp302/steps.tsv")
    for name in ("w3", "w5", "w6", "w7", "a1", "a2"):
        decisions = {}
        for row in steps:
            if row["walk"] == name and row["action"] == "sent":
                decisions.setdefault(row["frame"], dict(row))[round(float(row["horizon"]) * 4)] = row
        images = approach_film.clip(name, list(decisions.values()), events.get(name), runs, overhead, render=panel)
        approach_film.save(images, out / f"exp302-{name}.gif", fps=4)
    sectors = {(s["walk"], s["frame"], int(s["ray"])): s
               for s in guard_report.read(runs / "exp301/sectors.tsv") if s["view"] == "grey"}
    images = []
    for name, rest in (("w4", 163.), ("w5", 177.01)):
        images.extend(landing(name, rest, float(events[name]["lag"]), steps, sectors, overhead))
    approach_film.save(images, out / "exp302-landings.gif", fps=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("overhead", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    main(args.runs, args.overhead, args.out)
