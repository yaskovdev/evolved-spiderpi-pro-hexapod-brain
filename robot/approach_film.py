"""Exp298. Pair a recorded decision with its overhead film, not an imagined response to a warning."""
import argparse
import subprocess
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from robot import guard_report, lie_check, mat_replay, paired_report
from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED

CROPS = {"w3": (374, 0), "w5": (456, 537), "w6": (137, 0), "w7": (76, 34)}
LABELS = {"w3": "Box", "w5": "Chairs", "w6": "Chair", "w7": "Chair",
          "a1": "Clean return", "a2": "Clean return", "b3": "Passing the mat"}


def picture(frame, width):
    small = cv2.resize(frame, (width, width * 3 // 4), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))


def panel(name, room, t, eye, step, gap):
    image = Image.new("RGB", (876, 332), "white")
    draw = ImageDraw.Draw(image)
    draw.text((9, 7), f"{name.upper()}    {LABELS[name]}    |    Film {t:.2f} s", font=FONT, fill=INK)
    image.paste(picture(room, 360), (8, 30))
    if not step:
        draw.text((382, 7), "Requested rest. No new step to check.", font=FONT, fill=GREEN)
        return image
    now = float(step["time"])
    image.paste(picture(eye, 272), (378, 30))
    draw.text((378, 7), f"Robot's view at decision {now:.2f} s", font=FONT, fill=INK)
    draw.text((378, 246), f"Sent: forward {float(step['forward']):+.2f}   left {float(step['left']):+.2f}",
              font=FONT, fill=INK)
    draw.text((378, 272), f"Sonar {float(step['echo']):.3f} m", font=FONT, fill=INK)
    draw.rectangle((660, 30, 868, 300), fill=FAINT)
    for i, (k, label) in enumerate((("sonar", "Sonar"), ("narrow", "Narrow"), ("sweep", "Sampled"),
                                    ("sweep_green", "Sampled + green"))):
        y = 46 + 32 * i
        draw.text((669, y), label, font=FONT, fill=INK)
        warn = int(step[k])
        draw.text((860, y), "WARN" if warn else "-", anchor="ra", font=FONT, fill=RED if warn else INK)
    draw.text((669, 183), "Sampled + green", font=FONT, fill=BLUE)
    n = int(step["sweep_green_count"])
    draw.text((669, 206), f"{n} / 256 in conflict", font=FONT, fill=INK)
    draw.rectangle((670, 231, 859, 238), fill="white")
    if n:
        draw.rectangle((670, 231, 670 + round(189 * n / 256), 238), fill=RED if n >= 52 else BLUE)
        source = step["sweep_green_source"].replace("bound", "Clipped sector ").replace("ray", "Sector ")
        draw.text((669, 252), f"{source} at {step['sweep_green_when']} s", font=FONT, fill=INK)
    draw.line((708, 227, 708, 242), fill=INK, width=2)
    text, color = "Recorded path. The warnings did not steer this replay.", INK
    if gap is not None:
        lead = gap - now
        text = f"Last clear gap {gap:.2f} s    |    Decision {abs(lead):.2f} s {'before' if lead > 0 else 'after'}"
        inside = .5 <= lead <= 3.
        text += "    |    In the warning window" if inside else "    |    Too late" if lead < .5 else "    |    Earlier"
        color = GREEN if inside else INK
    draw.text((9, 309), text, font=FONT, fill=color)
    return image


def clip(name, steps, event, runs, overhead, *, render=panel):
    if event:
        w = name[1:]
        movie, frames = overhead / f"walk{w}.mov", mat_replay.CAPTURES / f"frames{w}"
        first = lie_check.log_of(int(w))[0]
        lag = float(event["lag"])
        gap = float(event["gap_video"]) - lag
        begin, end, rest = gap - 3.75, gap + 3., float("inf")
    else:
        folder = runs / "exp297" / name
        movie, frames = folder / "room.mov", folder / "frames"
        _, log = paired_report.decisions(folder)
        first, gap, lag = log[0], None, 0.
        rest = log[-1]["sent_time"] if log[-1]["lie"] else float("inf")
        begin, end = first["time"], log[-1]["time"] + (3.5 if log[-1]["lie"] else .75)
    start = float(movie.with_suffix(".start").read_text().split("start ")[1].split()[0])
    offset = start - first["wall"] + first["time"] - lag
    cap = cv2.VideoCapture(str(movie))
    images = []
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, (begin - offset - .2) * 1000)
        while cap.grab():
            t = offset + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t < begin + len(images) / 4:
                continue
            ok, frame = cap.retrieve()
            if not ok or t - begin - len(images) / 4 > .2:
                raise ValueError(f"missing film frame for {name} at {t}")
            step = next(s for s in reversed(steps) if float(s["time"]) <= t)
            eye = cv2.imread(str(frames / step["frame"]))
            if event:
                x, y = CROPS[name]
                room = frame[y:y+900, x:x+1200]
                if name == "w3":
                    # Obscure shipping labels, not the chair legs or the mat.
                    eye = cv2.GaussianBlur(eye, (41, 41), 10)
                    room[:, :428] = cv2.GaussianBlur(room[:, :428], (19, 19), 5)
            else:
                room = frame[362:1160, :1064]
                room[:64, 638:918] = cv2.GaussianBlur(room[:64, 638:918], (41, 41), 10)
            images.append(render(name, room, t, eye, step if t < rest else None, gap))
            if t >= end:
                return images
    finally:
        cap.release()
    raise ValueError(f"missing end of {movie}")


def save(images, path, fps=5):
    # Keep the green disc visible in shadow, as in the exp297 overhead films.
    size = f"{images[0].width}x{images[0].height}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size,
                    "-r", str(fps), "-i", "-", "-filter_complex",
                    "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none",
                    "-final_delay", "120", str(path)],
                   input=b"".join(image.tobytes() for image in images), check=True)


def main(runs, overhead, out):
    steps = guard_report.read(runs / "exp298/steps.tsv")
    labels = {"w" + e["walk"]: e for e in guard_report.read(mat_replay.CAPTURES / "encounters.tsv")}
    for name in LABELS:
        sent = [s for s in steps if s["action"] == "sent" and s["walk"] == name]
        images = clip(name, sent, labels.get(name), runs, overhead)
        save(images, out / f"exp298-{name}.gif")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("overhead", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.runs, args.overhead, args.out)
