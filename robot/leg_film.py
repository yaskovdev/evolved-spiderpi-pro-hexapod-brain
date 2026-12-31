"""Exp308. Side-by-side MuJoCo replays from the scored poses, not new rolls of the sensor noise."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from robot import apartment_trial, guard_report, leg_trial, return_body
from robot.local_film import BLUE, FONT, GREEN, INK, RED

NAMES = dict(stock="A", slow="Half speed", centre="Turn, centre only", sweep="Turn, all echoes",
             decline="Turn, may decline", still="Standing", short="Short", region="Region",
             wait="Region + wait", look="Region + second look", turn="Turn only", repel="Repel",
             remember="Remember", direct="No bend", quarter="Quarter bend", half="Half bend",
             threequarters="3/4 bend", simple="Simple", proposal="Proposal", now="Now", history="History",
             fresh="Fresh", memory="Memory", spin="Spin", nomiss="NoMiss", search="Search")
WHY = dict(rest="Requested rest", decline="Path declined", fall="Fall", timeout="Time limit",
           near="Near echo stop", still="Standing", edge="Boundary stop")
W, H = 312, 244


def label(draw, left, row, actions, k, probe=None):
    on_foot = k < len(actions)
    looking = on_foot and actions[k, 3]
    y = H + 68
    status = ("Looking" if looking else "On foot") if on_foot else WHY[row["stop"]]
    if on_foot and probe is not None and probe[k]:
        looking = True
        status = "Second look" if row["arm"] == "look" else "Waiting"
        if "trigger_tick" in row and row["arm"] != "wait":
            status = "Seeking disc"
        if "search_frames" in row:
            frame = k - k % return_body.HZ
            view = "Disc" if row["search_frames"][frame] else "Blank"
            status = f"{view}   |   " + ("Turn" if actions[k, 0] else "Hold")
    if on_foot and "review" in row:
        begin, end = row["review"]
        if begin <= k < end:
            status = "Second sweep" if row["arm"] in ("look", "lookplan") else "Holding still"
        elif k >= end and row["new_goal"]:
            status = f"New route   |   Bend {100 * float(row['new_bend']):g} cm"
    if on_foot and "delay" in row:
        start, end, waiting = row["delay"]
        if start <= k < end:
            status = waiting
            looking = True
    if k >= len(actions) + return_body.HZ * return_body.SETTLE and row["stop"] == "rest":
        status = "Belly on mat" if int(row["hit"]) else "Missed mat"
    if ("clock" in row or "trigger_tick" in row or "rules" in row) and row["stop"] == "timeout" and (
            k >= len(actions) + return_body.HZ * return_body.SETTLE):
        status = "Forced: belly on mat" if float(row["loaded"]) >= .5 else "Forced: off mat"
    if "belly_s" in row and k / return_body.HZ >= row["belly_s"]:
        status = f"Belly touched at {row['belly_s']:.2f} s"
        if k >= len(actions) + return_body.HZ * return_body.SETTLE:
            if float(row["loaded"]) >= .5:
                status = "Belly on mat" if int(row["hit"]) else "Forced: belly on mat"
            else:
                status = "Belly touched, not held"
    hit = row["first_s"] and k / return_body.HZ >= float(row["first_s"])
    style = GREEN if status == "Belly on mat" else BLUE if looking else INK
    name = (row.get("label") or row.get("floor") or NAMES[row["arm"]]) + row.get("clock", "")
    if on_foot and "retained" in row:
        name += f"   |   {row['retained'][k]:.0%} of demand"
    if "mark_tick" in row:
        mark = int(row["mark_tick"]) if row["mark_tick"] else None
        name += f"   |   Mark at {mark / return_body.HZ:.0f} s" if mark is not None and k >= mark else "   |   No mark"
    if row.get("goal") and k >= np.flatnonzero(actions[:, 3])[-1] + 1:
        if "rules" not in row:
            name += "   |   " + ("Centre" if row["goal"] == "0" else f"Point {row['goal']}")
        if row.get("selected"):
            name += f"   |   {100 * abs(float(row['bend'])):.0f} cm"
        if row.get("rules"):
            name += "   |   " + row["rules"]
    draw.text((left + 6, 33), name, fill=INK, font=FONT)
    draw.text((left + 6, y), status, fill=style, font=FONT)
    if hit:
        draw.text((left + 6, y + 22), f"Contact: {row['part']} at {float(row['first_s']):.2f} s", fill=RED, font=FONT)
    else:
        draw.text((left + 6, y + 22), "No obstacle contact", fill=GREEN, font=FONT)
    if "sectors" in row:
        tick = min(k, len(actions))
        frame = row["sectors"].get(tick - tick % return_body.HZ)
        if frame is not None:
            draw.text((left + 6, y + 44), "cm", fill=INK, font=FONT)
            for i, distance in enumerate(reversed(frame)):
                value = f"{distance * 100:.0f}" if distance < 2. else "-"
                draw.text((left + 40 + 39 * i, y + 44), value, fill=RED if distance <= .70 else BLUE, font=FONT)


def scene(directory, start, seed, layout, condition):
    if layout in apartment_trial.LAYOUTS:
        from robot import apartment, paired_report

        _, disc, scale = paired_report.track(directory / start["walk"])
        return apartment.Apartment(start, disc, scale, seed, layout, condition).physics()
    return return_body.Room(start, seed, layout, condition).physics()


def film(directory, out, condition, layout, seed, arms, prior=None, veto=None, causes=None, correction=None):
    key = f"{condition}-{layout}-{seed}"
    rows = {r["arm"]: r for r in guard_report.read(out / "returns.tsv")
            if (r["condition"], r["layout"], int(r["seed"])) == (condition, layout, seed)}
    def choices(folder):
        choice, = [r for r in guard_report.read(folder / "choices.tsv")
                   if (r["condition"], r["layout"], int(r["seed"])) == (condition, layout, seed)]
        return choice

    if veto or causes or correction:
        choice = choices(veto or causes or correction)
        arms = [choice["history"], choice["history_both"]] if veto else ["simple", "memory"]
        if causes:
            for arm in arms:
                rows[arm]["rules"] = " + ".join(k.title() for k in ("centre", "spread") if choice[k] == arm)
        if correction:
            selected = {"Aim": choices(correction / "regressed")["centre"], "Disc": choice["centre"]}
            for arm in arms:
                rows[arm]["rules"] = " + ".join(k for k, v in selected.items() if v == arm)
    start = next(r for r in leg_trial.starts(directory) if r["walk"] == rows[arms[0]]["walk"])
    with np.load(out / f"{key}.npz") as z:
        parts = [(rows[arm], z[f"{arm}_q"], z[f"{arm}_action"], z.get(f"{arm}_probe")) for arm in arms]
    if prior:
        arm = arms[-1]
        old, = [r for r in guard_report.read(prior / "returns.tsv")
                if (r["condition"], r["layout"], int(r["seed"]), r["arm"]) == (condition, layout, seed, arm)]
        with np.load(prior / f"{key}.npz") as z:
            n = len(z[f"{arm}_action"])
            np.testing.assert_array_equal(z[f"{arm}_q"][:n + 1], parts[-1][1][:n + 1])
            parts.append((dict(old, clock="   |   24 s"), z[f"{arm}_q"], z[f"{arm}_action"], z[f"{arm}_probe"]))
        rows[arm]["clock"] = "   |   40 s"
    m = scene(directory, start, seed, layout, condition)
    if layout in apartment_trial.LAYOUTS:
        study = "315" if "goal" in parts[0][0] else "314"
    else:
        study = "310" if "goal" in parts[0][0] else "308"
    if "rotations" in parts[0][0]:
        study = "318"
    if "fraction" in parts[0][0]:
        study = "319"
    if "selected" in parts[0][0]:
        study = "320"
    if "eligible" in parts[0][0]:
        study = "323"
    if "trigger_tick" in parts[0][0]:
        study = "324"
        if "wait" in rows:
            rows["wait"]["label"] = "Wait"
    if veto:
        study = "322"
        out = veto
        parts = [(dict(row, label=name, selected=row["arm"]), q, actions, probe)
                 for (row, q, actions, probe), name in zip(parts, ("Hit veto", "Both"), strict=True)]
    if causes:
        study = "325"
        out = causes
    if correction:
        study = "330"
        out = correction
    render(m, parts, out / f"exp{study}-{key}.gif", study, key, start["walk"], prior)


def render(m, parts, output, study, key, walk, prior=None, *, layouts=None, bounds=(), footer=None, extra_height=0):
    view = mujoco.MjvCamera()
    view.azimuth, view.elevation = 90., -76.
    mat = m.body("mat").pos[:2]
    path = np.vstack([mat, *bounds, *[q[:, :2] for _, q, _, _ in parts]])
    view.lookat[:] = *((path.max(axis=0) + path.min(axis=0)) / 2), .08
    w, h = np.ptp(path, axis=0) + .82
    view.distance = max(w * H / W, h, 1.48) * 1.34
    options = mujoco.MjvOption()
    options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    bottom = H + 119 + (22 if "sectors" in parts[0][0] else 0)
    size = (len(parts) * W, bottom + extra_height)
    last = max(len(q) - 1 for _, q, _, _ in parts)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", "10", "-i", "-", "-filter_complex", "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none",
           "-final_delay", "160", str(output)]
    with ExitStack() as stack, subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        scenes = {}
        for row, *_ in parts:
            name = row["layout"] if layouts else None
            if name not in scenes:
                model = layouts[name] if layouts else m
                renderer = stack.enter_context(mujoco.Renderer(model, H, W - 4))
                scenes[name] = model, mujoco.MjData(model), renderer
        for tick in range(0, last + 5, 5):
            k = min(tick, last)
            image = Image.new("RGB", size, "white")
            draw = ImageDraw.Draw(image)
            stamp = k / return_body.HZ
            clock = f"{stamp:.1f} s from first decision   |   Pilot clock {stamp + 1:.1f} s" if prior else f"{stamp:.1f} s"
            title = f"Exp{study}   |   MuJoCo   |   {key}   |   Start {walk.upper()}   |   {clock}"
            draw.text((6, 7), title, fill=BLUE, font=FONT)
            for j, (row, q, acts, probe) in enumerate(parts):
                model, d, renderer = scenes[row["layout"] if layouts else None]
                d.qpos[:] = q[min(k, len(q) - 1)]
                mujoco.mj_forward(model, d)
                renderer.update_scene(d, view, scene_option=options)
                image.paste(Image.fromarray(renderer.render()), (j * W + 2, 57))
                label(draw, j * W, row, acts, k, probe)
                if footer is not None:
                    footer(draw, j * W, bottom, row, k)
                if "floor" in row:
                    shift = 100 * np.linalg.norm(d.qpos[25:27])
                    draw.text((j * W + 210, H + 68), f"{shift:.1f} cm", fill=BLUE, font=FONT)
            writer.stdin.write(image.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError(f"cannot encode {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("condition", choices=sorted({*leg_trial.CONDITIONS, *apartment_trial.CONDITIONS, "rotated"}))
    parser.add_argument("layout", choices=(*leg_trial.LAYOUTS, *apartment_trial.LAYOUTS, "slot", *return_body.TRANSFER))
    parser.add_argument("seed", type=int)
    parser.add_argument("arms", nargs="*", help="policies: " + ", ".join(NAMES))
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--prior", type=Path, help="also show the last arm with exp314's 24 s limit")
    compare.add_argument("--veto", type=Path, help="exp322 directory, compare History with and without the hit veto")
    compare.add_argument("--causes", type=Path, help="exp325 directory, show which exp323 walk each rule chooses")
    compare.add_argument("--correction", type=Path, help="exp330 directory, compare Centre using aim vs disc")
    args = parser.parse_args()
    if bool(args.arms) == bool(args.veto or args.causes or args.correction) or any(a not in NAMES for a in args.arms):
        parser.error("supply valid arms, --veto, --causes or --correction")
    film(args.directory, args.out, args.condition, args.layout, args.seed, args.arms, args.prior, args.veto,
         args.causes, args.correction)
