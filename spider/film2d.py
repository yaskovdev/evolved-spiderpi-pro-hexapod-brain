"""
A top-down film of one episode in the flat world, as a GIF:

    python -m spider.film2d gaits/memory2.npz 2000001 near-gap.gif --change "gap on the near side"
    python -m spider.film2d gaits/memory2.npz 1000001 barrier.gif --world '{"remove": [300, [1, 2]], "block": [450, [0, 3]]}'

The arena with its obstacles and the barrier's posts (grey), the tags (green; pale while their food grows back; none
once taken away), the
robot (blue; red while touching something, purple while overheated, black once the battery is flat) with what its
camera can see (a wedge, green while it sees a tag), its way over the last minute, and where it ate (orange). The
change is one of spider.heldout's CHANGES, or --world: forage2d.run's remove, block, restore, move and grow as JSON.
"""
import argparse
import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from spider import experiments, forage2d, heldout
from spider.show import save_gif
from spider.world2d import DT, FORWARD, RADIUS

SIZE = 420
HUD = 44
LEGEND = 22
COLOURS = (("walking", "#1565c0"), ("touching", "red"), ("overheated", "purple"), ("flat", "black"),
           ("tag", "#2e7d32"), ("meal", "orange"))
# With docks (planner2d film): the plates, and the blows as crosses sized by their weight.
DOCK_COLOURS = (("walking", "#1565c0"), ("touching", "red"), ("flat", "black"), ("plate", "#fff176"),
                ("docking", "orange"), ("blow", "#b71c1c"))
SLEEP_COLOUR = "#00897b"
TRAIL = 60.0
LARGE = 0.5


def contact(track, k, half):
    """Where the robot's rim met what stopped it at step k: the nearest post or wall."""
    pos = track["pos"][k]
    gaps = [(half - abs(pos[i]) - RADIUS, np.eye(2)[i] * np.sign(pos[i])) for i in (0, 1)]
    for c, r in zip(track["centres"][k], track["radii"][k]):
        if r > 0:
            u = np.asarray(c) - pos
            gaps.append((np.linalg.norm(u) - r - RADIUS, u / max(np.linalg.norm(u), 1e-9)))
    return pos + RADIUS * min(gaps, key=lambda g: g[0])[1]


def blows(track):
    """The blows as forage2d.run's stats count them: the steps of those at HIT_SPEED or faster and their weights, and
    by each step the weight of all so far (score's "hits", with the slower ones: drift weighs next to nothing)."""
    impact = np.asarray(track["impact"], float)
    stopped = impact >= 0
    awake = np.concatenate([[True], np.asarray(track["battery"])[:-1] > 0])
    if "asleep" in track:
        awake &= ~np.asarray(track["asleep"], bool)
    blow = stopped & ~np.concatenate([[False], stopped[:-1]]) & awake
    weights = np.where(blow, (impact / FORWARD) ** 2, 0.0)
    steps = np.flatnonzero(blow & (impact >= forage2d.HIT_SPEED))
    return steps, weights[steps], np.cumsum(weights)


def frames(track, half, title, every, size=SIZE, pad=None, dock_out=None):
    """With pad, the docks' plates (pad m in radius, dock_out m out from their tags) and the blows (blows: those score
    counts) are drawn, a blow as a cross sized by its weight ((speed / full speed)^2). A plate wider than LARGE (where a
    sleep charges, experiment 64) is drawn as its outline only, an infinite one not at all; a robot asleep (track's
    "asleep") is filled teal."""
    hud = HUD + (18 if pad is not None else 0)
    scale = (size / 2 - 10) / half
    centre = size / 2

    def xy(p):
        return centre + p[0] * scale, hud + centre - p[1] * scale

    eaten = np.flatnonzero(track["ate"])
    font = ImageFont.load_default(13)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    # A title too long for the frame in smaller type, else it is cut off.
    title_font = next((f for f in map(ImageFont.load_default, range(13, 8, -1))
                       if probe.textlength(title, font=f) <= size - 16), ImageFont.load_default(9))
    step = round(every / DT)
    t0 = float(track.get("from", 0.0))
    blows_at, weights, weighing = np.zeros(0, int), np.zeros(0), np.zeros(len(track["pos"]))
    if pad is not None and "impact" in track:
        blows_at, weights, weighing = blows(track)
    out = []
    for k in range(0, len(track["pos"]), step):
        image = Image.new("RGB", (size, size + hud + LEGEND), "white")
        d = ImageDraw.Draw(image)
        (x0, y0), (x1, y1) = xy((-half, half)), xy((half, -half))
        d.rectangle((x0, y0, x1, y1), fill="#f8f8f8", outline="black", width=2)
        for c, r in zip(track["centres"][k], track["radii"][k]):
            if r > 0:
                (cx, cy), rr = xy(c), r * scale
                d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill="#999999")
        for t, gone in zip(track["tags"][k], track["gone"][k]):
            if np.isinf(gone):
                continue
            (tx, ty) = xy(t)
            vertical = abs(abs(t[0]) - half) < 1e-6
            w = 0.1 * scale
            box = (tx - 3, ty - w, tx + 3, ty + w) if vertical else (tx - w, ty - 3, tx + w, ty + 3)
            d.rectangle(box, fill="#c8e6c9" if gone else "#2e7d32")
            if pad is not None:
                normal = -np.sign(t) * (np.abs(np.abs(t) - half) < 1e-6)
                (cx, cy), rr = xy(t + dock_out * normal), pad * scale
                if pad <= LARGE:
                    d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill="#fff176", outline="#f9a825")
                elif np.isfinite(pad):
                    d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline="#f9a825", width=2)
        first = max(0, k - round(TRAIL / DT))
        trail = [xy(p) for p in track["pos"][first:k + 1:5]]
        if len(trail) > 1:
            d.line(trail, fill="#90caf9", width=2)
        for e in eaten[eaten <= k]:
            ex, ey = xy(track["pos"][e])
            d.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill="orange")
        for b, w in zip(blows_at[blows_at <= k], weights[blows_at <= k]):
            bx, by = xy(contact(track, b, half))
            r = 3 + 9 * min(1.0, math.sqrt(w))
            d.line((bx - r, by - r, bx + r, by + r), fill="#b71c1c", width=2)
            d.line((bx - r, by + r, bx + r, by - r), fill="#b71c1c", width=2)
        (px, py), heading = xy(track["pos"][k]), track["heading"][k]
        # The camera looks off the body's heading by its pan, if it turns (forage2d.PAN_LIMIT).
        look = heading + track["pan"][k] if "pan" in track else heading
        alive = track["battery"][k] > 0
        seen = bool(track["seen"][k])
        reach = forage2d.REACH * scale
        wedge = [(px, py)]
        for a in np.linspace(-forage2d.FIELD, forage2d.FIELD, 9):
            u = np.array([math.cos(look + a), math.sin(look + a)])
            # The ray stops at the walls.
            room = (half - np.sign(u) * track["pos"][k]) / np.maximum(np.abs(u), 1e-9)
            length = min(reach, room.min() * scale)
            wedge.append((px + length * u[0], py - length * u[1]))
        if alive:
            d.line(wedge + [(px, py)], fill="#43a047" if seen else "#dddddd", width=1)
        sleeping = "asleep" in track and bool(track["asleep"][k])
        colour = ("black" if not alive else "red" if track["touched"][k] else
                  "purple" if track["overheated"][k] else "#1565c0")
        r = RADIUS * scale
        d.ellipse((px - r, py - r, px + r, py + r), outline=colour, width=3, fill=SLEEP_COLOUR if sleeping and alive else None)
        d.line((px, py, px + r * math.cos(heading), py - r * math.sin(heading)), fill=colour, width=3)
        touching = track["touched"][:k + 1].sum() * DT
        d.text((8, 4), title, fill="black", font=title_font)
        d.text((8, 22), f"{t0 + k * DT:4.0f} s   battery {max(0.0, track['battery'][k]) * 100:3.0f}%   "
                        f"{track['temperature'][k]:3.0f} °C   {'dockings' if pad is not None else 'meals'} {track['ate'][:k + 1].sum()}   "
                        f"touching {touching:.0f} s", fill="black", font=font)
        if pad is not None:
            asleep = f"   asleep {np.sum(track['asleep'][:k + 1]) * DT:.0f} s" if np.any(track.get("asleep", False)) else ""
            d.text((8, 40), f"blows {(blows_at <= k).sum()} weighing {weighing[k]:.2f}{asleep}",
                   fill="black", font=font)
        x = 8
        legend = DOCK_COLOURS + ((("asleep", SLEEP_COLOUR),) if np.any(track.get("asleep", False)) else ())
        for name, c in (legend if pad is not None else COLOURS):
            d.ellipse((x, hud + size + 6, x + 10, hud + size + 16), fill=c)
            d.text((x + 14, hud + size + 4), name, fill="black", font=font)
            x += 22 + d.textlength(name, font=font)
        out.append(image)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("brain", help="a saved brain, or hand: the untuned hand-written rules")
    parser.add_argument("seed", type=int)
    parser.add_argument("gif")
    parser.add_argument("--change", default="none", choices=list(heldout.CHANGES))
    parser.add_argument("--world", help="forage2d.run's changes as JSON, instead of --change")
    parser.add_argument("--seconds", type=float, default=heldout.SECONDS)
    parser.add_argument("--every", type=float, default=3.0, help="simulated seconds per frame")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--title", help="the caption (default: the brain and the change)")
    parser.add_argument("--wander", help="a flat world's wanderer deciding instead, in the brain's world "
                                         "(experiments.Wanderer; needs --world)")
    args = parser.parse_args()
    change = args.change
    if args.world:
        heldout.CHANGES["custom"] = {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(args.world).items()}
        change = "custom"
    if args.wander:
        experiments.BRAIN, experiments.WANDER, experiments.SECONDS = args.brain, args.wander, args.seconds
        track = experiments.episode(args.seed, **heldout.CHANGES[change])[0]
    else:
        track = {k: v[0] for k, v in heldout.record(args.brain, change, args.seed, args.seconds).items()}
    _, w = heldout.brain(args.brain)
    half = forage2d.world([args.seed], w.foods)[0][0][0] * heldout.CHANGES[change].get("grow", 1.0)
    title = args.title or f"{args.brain}, seed {args.seed}, {change if not args.world else args.world}"
    images = frames(track, half, title, args.every)
    save_gif(images, args.gif, args.fps)
    print(f"{args.gif}: {len(images)} frames, {track['ate'].sum()} meals, "
          f"lived {(track['battery'] > 0).sum() * DT:.0f} s, touching {track['touched'].sum() * DT:.0f} s")


if __name__ == "__main__":
    main()
