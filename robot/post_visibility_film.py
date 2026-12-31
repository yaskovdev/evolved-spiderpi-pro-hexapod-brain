"""Exp411. Compare the detector and geometry checks on the very frames scored."""
import argparse
from itertools import islice, product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robot import clutter_film, leg_trial, midpost_trial, mirror_trial, post_visibility, rank_trial, shared_trial

EXAMPLES = (("disc-c1.0-e100", 60), ("disc-f0.94-r0.34-eauto", 26), ("disc-c1.0-e100", 37))


def check(row, saved):
    if any(("" if v is None else str(v)) != saved[k] for k, v in row.items()):
        raise ValueError("changed exposure in film")


def strips(out):
    from robot import post_masks as masks
    from robot.local_film import BLUE, FONT, GREEN, INK, RED
    from spider.show import save_gif

    paths = {p.stem: p for p in masks.repeat_views.paths()}
    saved = {(r["film"], int(r["frame"]), r["colour"], float(r["offset"])): r
             for r in masks.guard_report.read(out / "masks.tsv") if r["phase"] == r["width"] == "0.5"}
    panels = []
    for name, frame in EXAMPLES:
        image = next(islice(masks.mat_detector.frames_of(paths[name]), frame, None))
        vector = masks.start_views.vector(masks.start_views.detect(image))
        box = masks.patch(image)
        left = min(max(0, round(box[0]) - 128), image.shape[1] - 256)
        for r in masks.masks(image, {}, vector, box):
            if r["width"] == .5:
                check(r, saved[name, frame, r["colour"], r["offset"]])
        panels.append((image, left, name, frame))

    frames = []
    for colour, offset in product(masks.COLOURS, sorted(masks.OFFSETS)):
        page = Image.new("RGB", (810, 385), "white")
        draw = ImageDraw.Draw(page)
        title = f"Exp411   |   Half-width {colour} strip   |   Offset {offset:+.1f} patch widths"
        draw.text((7, 6), title, fill=BLUE, font=FONT)
        for j, (image, start, name, frame) in enumerate(panels):
            x = 7 + 270 * j
            r = saved[name, frame, colour, offset]
            draw.text((x, 32), f"{name}   |   {frame}", fill=INK, font=FONT)
            masked = image.copy()
            masked[:, int(r["lo"]):int(r["hi"])] = masks.COLOURS[colour]
            for source, y in ((image, 54), (masked, 175)):
                page.paste(Image.fromarray(source[218:330, start:start + 256, ::-1]), (x, y))
            centre = x + float(r["centre"]) - start
            half = float(r["diameter"]) / 2
            draw.line((centre - half, 169, centre + half, 169), fill=GREEN, width=3)
            kept = bool(int(r["kept"]))
            ray, fraction = int(r["ray"]), float(r["fraction"])
            draw.text((x, 295), f"Patch left: {fraction:.1%}", fill=INK, font=FONT)
            draw.text((x, 317), f"Ray: {'yes' if ray else 'no'}    Half: {'yes' if fraction >= .5 else 'no'}",
                      fill=INK, font=FONT)
            draw.text((x, 339), "Reading kept" if kept else "Reading lost", fill=GREEN if kept else RED, font=FONT)
        draw.text((7, 363), "Green bar: measured patch width. Crops only. Detection ran on each full image.",
                  fill=BLUE, font=FONT)
        frames.append(page)
    save_gif(frames, out / "exp411-strips.gif", 1)


def timeline(draw, left, top, row, tick):
    from robot.echo_clock import HZ
    from robot.local_film import BLUE, FAINT, FONT, GREEN, INK, RED

    slots = row["slots"][:tick // HZ]
    draw.text((left + 6, top), "Search: one column per second", fill=INK, font=FONT)
    draw.text((left + 269, top), "Pair", fill=INK, font=FONT)
    for i, field in enumerate(("ray", "half", "raw", "usable")):
        y = top + 21 + i * 20
        draw.text((left + 6, y), field.title(), fill=INK, font=FONT)
        passed = [r[field] for r in slots]
        for j, value in enumerate(passed):
            x = left + 67 + j * 3
            draw.rectangle((x, y + 2, x + 1, y + 14), fill=GREEN if value else FAINT)
        pair = post_visibility.paired(passed)
        draw.text((left + 269, y), "Yes" if pair else "No", fill=GREEN if pair else RED, font=FONT)
    if slots:
        last = slots[-1]
        area = f"{last['area']:.1%}" if last["aperture"] else "out of view"
        detail = f"Last view at {last['exposure'] / HZ:.2f} s   |   {area}"
        draw.text((left + 6, top + 105), detail, fill=BLUE, font=FONT)


def walks(directory, out, seed, mode, layout):
    leg_trial.controller(directory)
    from robot import guard_report, leg_film, region_report, staged_film, transport_trial

    key = "view-mid-" + mode, layout, seed
    saved = [r for r in guard_report.read(out / "slots.tsv") if region_report.key(r) == key]
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=shared_trial.gate.SECONDS)
    parts, models, bounds = [], {}, []
    for room, source, walk in (("gate", "exp397", shared_trial.walk),
                               ("centre", "exp409/centre", midpost_trial.walk)):
        def record(name):
            row, = [r for r in guard_report.read(directory.parent / source / name)
                    if r["arm"] == "spinhold" and region_report.key(r) == key]
            return row

        row = record("returns.tsv")
        (out / room).mkdir(exist_ok=True)
        clutter_film.restore(directory, out / room, key, record("audit.tsv")["motion_sha256"], walk=walk)
        draw = post_visibility.ROOMS[room]
        models[room] = rank_trial.scene(key, sample=draw).physics()
        posts = draw(seed, layout)[1]
        bounds.extend(posts)
        with np.load(out / room / mirror_trial.filename(key)) as z:
            panel = staged_film.panel(models[room], z, dict(row, layout=room), prefix=room.title() + " / ")
            trace = {k: z["spinhold_" + k] for k in ("initial", "decision", "detection", "q")}
        slots = list(post_visibility.exposures(trace, delays, posts, int(row["mark_tick"] or 0)))
        for r, old in zip(slots, (s for s in saved if s["room"] == room), strict=True):
            check(r, old)
            r["half"] = (r["area"] or 0.) >= .5
        panel[0]["slots"] = slots
        parts.append(panel)
    target = out / f"exp411-{mode}-{layout}-{seed}.gif"
    leg_film.render(models["gate"], parts, target, "411", mode.title() + " / " + layout.title(), str(seed),
                    layouts=models, bounds=bounds, footer=timeline, extra_height=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="exp297 alongside exp347, exp397 and exp409")
    parser.add_argument("out", type=Path)
    parser.add_argument("--walk", nargs=3, metavar=("SEED", "MODE", "LAYOUT"))
    args = parser.parse_args()
    if args.walk:
        walks(args.directory, args.out, int(args.walk[0]), *args.walk[1:])
    else:
        strips(args.out)
