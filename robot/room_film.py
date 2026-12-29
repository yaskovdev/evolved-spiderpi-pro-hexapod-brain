"""Draw exp272's two proposed alignments as the second visit comes into view."""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from robot import room_check as room
from spider.show import save_gif


def examples(out, walk, log, views, looks, pairs):
    """Illustrations chosen after scoring, including opposite outcomes on the same two visits."""
    for row in pairs:
        if (walk, row["reference_time"], row["time"]) == (5, 15.01, 59.01) and row["direction"] in (0, 270):
            film(out / f"exp272-control-{row['direction']}.gif", log, views, row)
    for row in looks:
        if row["delay"] or (walk, row["time"]) not in ((3, 180.), (5, 92.01), (5, 169.01)):
            continue
        delayed = next(x for x in looks if x["index"] == row["index"] and x["delay"])
        film(out / f"exp272-walk{walk}-{int(row['time'])}.gif", log, views, row, delayed)


def film(path, log, views, row, delayed=None):
    j, i = row["reference"], row["index"]
    ref = room.patch(log, views, j, room.WINDOW)
    shifts = [np.array([row[f"dx{k}"], row[f"dy{k}"]]) for k in (1, 2)]
    control = "direction" in row
    labels = (("True displacement", f"Shifted by 1 m at {row['direction']} deg") if control
              else ("Old mark", "New place"))
    end = delayed["available"] if delayed else 0.
    last = room.patch(log, views, i, end)
    points = [np.zeros((1, 2)), ref.hits.data, ref.free.data]
    for shift in shifts:
        points.extend((shift[None], last.hits.data + shift, last.free.data + shift))
    points = np.concatenate(points)
    centre = (points.min(0) + points.max(0)) / 2
    width = 410
    scale = (width - 52) / max(1., np.ptp(points, axis=0).max())
    font, title = ImageFont.load_default(15), ImageFont.load_default(18)
    blue, orange, ink, green, red = "#2062a1", "#c8580e", "#1c2b40", "#007c57", "#b92352"
    frames = []
    window = [x for x in log if -room.WINDOW <= room.elapsed(x, log[i]) <= end]
    for x in window:
        dt = room.elapsed(x, log[i])
        visit = room.patch(log, views, i, dt)
        fits = [room.fit(ref, visit, shift) for shift in shifts]
        name = "Control" if control else "Mat association"
        text = f"{name}   /   Walk {row['walk']}   /   {log[j]['time']:.2f} s vs {log[i]['time']:.2f} s"
        image = Image.new("RGB", (2 * width, width + 162), "white")
        d = ImageDraw.Draw(image)
        d.text((14, 8), text, fill=ink, font=title)
        d.text((14, 38), "Reference", fill=blue, font=font)
        d.text((106, 38), "Second visit", fill=orange, font=font)
        d.text((218, 38), "Paired", fill=green, font=font)
        d.text((287, 38), "Conflict", fill=red, font=font)
        d.text((370, 38), "Faint dots: free space   /   rings with stems: robot pose", fill=ink, font=font)
        final = dt == 0. or x is window[-1]
        chosen = room.choose(*fits) if final else -1
        if final:
            expected = row if dt == 0. else delayed
            names = ("right", "wrong") if control else ("old", "new")
            assert expected["choice"] == ("open" if chosen < 0 else names[chosen])
        for panel, (shift, fit) in enumerate(zip(shifts, fits, strict=True)):
            left = panel * width
            d.rectangle((left + 4, 68, left + width - 4, width + 64), fill="#f4f7fa")
            d.text((left + 14, 76), labels[panel], fill=ink, font=title)
            d.text((left + width - 66, 76), "0.5 m", fill=ink, font=font)
            d.line((left + width - 20 - scale / 2, 96, left + width - 20, 96), fill=ink, width=2)

            def xy(p):
                u, v = (p - centre) * scale
                return left + width / 2 + u, 76 + width / 2 - v

            for cloud, color in ((ref.free.data, "#a6cce5"), (visit.free.data + shift, "#f1c09c"),
                                 (ref.hits.data, blue), (visit.hits.data + shift, orange)):
                for p in cloud:
                    d.circle(xy(p), 4 if color in (blue, orange) else 1.5, fill=color)
            a, b, clashes = room.evidence(ref, visit, shift)
            for p, q in zip(a, b, strict=True):
                d.line((xy(p), xy(q)), fill=green, width=2)
                d.circle(xy((p + q) / 2), 5, outline=green, width=2)
            for p in clashes:
                d.circle(xy(p), 7, outline=red, width=2)
            for origin, index, color in ((np.zeros(2), j, blue), (shift, i, orange)):
                angle = log[index]["heading"]
                tip = origin + 0.22 * np.array([math.cos(angle), math.sin(angle)])
                d.circle(xy(origin), 6, outline=color, width=3)
                d.line((xy(origin), xy(tip)), fill=color, width=4)
                d.circle(xy(tip), 3, fill=color)
            counts = f"Pairs: {fit.pairs}    /    Span: {fit.span:.2f} m    /    Conflicts: {fit.conflicts}"
            d.text((left + 14, width + 76), counts, fill=ink, font=font)
            d.text((left + 14, width + 101), f"Score   {fit.score:g}", fill=ink, font=title)
            if chosen == panel:
                d.text((left + 145, width + 101), "Selected", fill=ink, font=title)
        status = "At the look" if dt == 0. else "Delayed" if dt > 0. else "Building the second view"
        if final and chosen < 0:
            status += "   /   No decision"
        d.text((14, width + 133), f"Frames through {x['time']:.2f} s   /   {status}", fill=ink, font=title)
        frames.extend([image] * (14 if final else 1))
    save_gif(frames, path, fps=5)
