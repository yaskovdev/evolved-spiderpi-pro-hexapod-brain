"""Where a teacher's energy goes on six legs and in the flat world, arena by arena (exp465's breakdown). It runs
body3d teacher --each as it is (the same lives, the same code: runs are the same bit for bit on pc1 and pc2) and
keeps, of each of its two runs (six legs, then the same arena flat), what the score is made of, in batteries:

    score = taken - spent - touching - blows (+ a dead robot's battery below 0, which counts 0)
    spent = lying (asleep or overheated, LYING_DRAIN a life) + standing (awake, 1) + walking (drain above standing)

the touching and the blows at score's prices (planner2d.prices: with --fitness energy the judge's, --collision times
the drain of walking forward at full speed a second up and awake, --hit batteries a blow),
the seconds lying (on a lit plate or not), awake and awake standing still, the seconds touching up and awake by what is
nearest (walls: the outline, walls and closed doors; furniture: the flat's fixtures; chairs: SPIDER_CHAIRS's legs), and
a death's class as spider.deaths gives it (asleep, out of reach, stuck, astray). A row a run into OUT:

    SPIDER_FLAT=worlds/train/5.json ... python -m spider.legs_deaths OUT.tsv runs/exp93-memory/champion.npz 2000100 - \
        --teach ... --know-chargers 0 --nominal --arenas 64 --workers 8

(body3d teacher's args after its own flags; --arenas and --workers as its). --judged PATH also keeps body3d teacher's
own rows (the judge's, as --each writes them: spider.legs_report reads them) in PATH, so one run gives both.
"""
import os
import sys

import numpy as np

from spider import body3d, deaths, flat, forage2d, map_diag, planner2d, world2d

COLUMNS = ("body", "seed", "flat", "world", "score", "judged", "died", "class", "lived", "taken", "spent",
           "spent_lying", "spent_standing", "spent_walking", "touching_cost", "blows_cost", "below_zero", "contact",
           "contact_awake", "hits", "blows", "lying", "lying_lit", "awake", "still", "touch_walls", "touch_furniture",
           "touch_chairs", "touch_other", "battery_at_wake", "wake", "way", "reach")
# Awake with every command below this (of full speed): standing still.
STILL = 0.05


def kinds(centres, radii, path):
    """Each post's kind (walls, furniture, chairs, other) in an arena of the flat at path: flat.posts' order (outline,
    walls, fixtures, closed doors), then SPIDER_CHAIRS's legs, the flat shifted to the arena's start."""
    plan = flat.load(path)
    closed = flat.closed_doors()
    count = [len(flat.posts(dict(plan, walls=w, fixtures=f, doors=d), closed)[0]) for w, f, d in
             (([], [], []), (plan["walls"], [], []), (plan["walls"], plan["fixtures"], []),
              (plan["walls"], plan["fixtures"], plan["doors"]))]
    posts, _ = flat.posts(plan, closed)
    kind = np.full(len(centres), "other", dtype=object)
    shift = posts[0] - centres[0]
    if len(centres) >= len(posts) and np.allclose(centres[:len(posts)] + shift, posts, atol=1e-6):
        kind[:count[2]] = "walls"
        kind[count[1]:count[2]] = "furniture"
        kind[count[2]:count[3]] = "walls"
        chair = np.flatnonzero(np.isclose(radii, flat.CHAIR_LEG))
        kind[chair[chair >= len(posts)]] = "chairs"
    return kind


def breakdown(run, args, path):
    t, stats, truth = run["track"], run["stats"], run["truth"]
    life = args.life
    collision, hit = planner2d.prices(args)
    touch = collision * (forage2d.walking_drain(life) if args.fitness == "energy" else 1.0)
    one = lambda key: float(np.ravel(stats[key])[0]) if key in stats else np.nan
    battery = t["battery"]
    alive = np.concatenate([[True], battery[:-1] > 0])
    asleep = t["asleep"].astype(bool)
    released = asleep | t["overheated"].astype(bool)
    drain = forage2d.drain(t["command"])
    dt = forage2d.DT / life
    centres, radii = np.asarray(run["centres"])[0], np.asarray(run["radii"])[0]
    docks, pad = np.asarray(truth["dock"])[0], float(np.ravel(truth["pad"])[0])
    half = float(np.ravel(truth["half"])[0])
    lit = t["gone"] <= 0
    on_lit = (np.linalg.norm(t["pos"][:, None] - docks[None], axis=2) < pad) & lit
    row = {"score": run["fitness"], "lived": float((battery > 0).sum() * forage2d.DT),
           "died": int((battery <= 0).any()), "class": "lives", "taken": one("taken"), "spent": one("spent"),
           "spent_lying": float((alive & released).sum() * dt * forage2d.LYING_DRAIN),
           "spent_standing": float((alive & ~released).sum() * dt),
           "spent_walking": float(((alive & ~released) * (drain - 1)).sum() * dt),
           "touching_cost": touch * one("contact_awake" if getattr(args, "touch_awake", False) else "contact"),
           "blows_cost": hit * (one("paid") if "paid" in stats else one("blows")),
           "below_zero": min(float(battery[-1]), 0.0), "contact": one("contact"), "contact_awake": one("contact_awake"),
           "hits": one("hits"), "blows": one("blows"), "lying": float((alive & asleep).sum() * forage2d.DT),
           "lying_lit": float((alive & asleep & on_lit.any(axis=1)).sum() * forage2d.DT),
           "awake": float((alive & ~asleep).sum() * forage2d.DT),
           "still": float((alive & ~asleep & (np.abs(t["command"][:, :3]).max(axis=1) < STILL)).sum() * forage2d.DT)}
    real = radii > 0
    kind = kinds(centres, radii, path)[real]
    touched = t["touched"].astype(bool) & alive & ~asleep
    gap = np.linalg.norm(t["pos"][touched][:, None] - centres[real][None], axis=2) - radii[real][None]
    edge = half - np.abs(t["pos"][touched]).max(axis=1)
    near = np.where(edge < gap.min(axis=1, initial=np.inf), "walls", kind[gap.argmin(axis=1)] if gap.size else "other")
    for k in ("walls", "furniture", "chairs", "other"):
        row[f"touch_{k}"] = float((near == k).sum() * forage2d.DT)
    got = deaths.death(t, docks, pad, half, centres, radii, life)
    if got is not None:
        died = got[0]
        row.update({"class": died["class"], "battery_at_wake": died["battery"], "wake": died["wake"],
                    "way": died["way"], "reach": died["reach"]})
    return row


def one_arena(out, rest, keep=None):
    runs = []
    make_reflex, make_oracle, run = planner2d.make_reflex, planner2d.make_oracle, planner2d.run
    planner2d.make_reflex, planner2d.make_oracle = map_diag.spied(make_reflex), map_diag.spied(make_oracle)

    def kept(*a, **kw):
        map_diag.seen.clear()
        fitness, track = run(*a, **kw)
        runs.append({"six": kw.get("body") is not None, "fitness": float(np.ravel(fitness)[0]), "args": a[3],
                     "track": {k: np.asarray(v[0]) for k, v in track.items() if v is not None},
                     "stats": dict(kw.get("stats") or {}), "truth": map_diag.seen["truth"],
                     "centres": map_diag.seen["centres"], "radii": map_diag.seen["radii"]})
        return fitness, track

    planner2d.run = kept
    judged = out + ".judged"
    body3d.teacher(["--each", judged] + rest)
    with open(judged) as f:
        head, values = (line.rstrip("\n").split("\t") for line in f.readlines()[:2])
    if keep:
        os.replace(judged, keep)
    else:
        os.remove(judged)
    row = dict(zip(head, values))
    path = os.environ["SPIDER_FLAT"]
    with open(out, "w") as f:
        for r in runs:
            args = r["args"]
            body = "six" if r["six"] else "flat"
            mine = {"body": body, "seed": row["seed"], "flat": row["flat"], "world": row["world"],
                    "judged": row["score" if r["six"] else "flat_score"],
                    **breakdown(r, args, path)}
            f.write("\t".join(str(mine.get(c, "")) for c in COLUMNS) + "\n")


def main(argv):
    out = argv.pop(0)
    keep = None
    if "--judged" in argv:
        i = argv.index("--judged")
        keep = argv[i + 1]
        del argv[i:i + 2]
    if "--arenas" not in argv:
        one_arena(out, argv, keep)
        return
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    i = argv.index("--arenas")
    count = int(argv[i + 1])
    del argv[i:i + 2]
    workers = 4
    if "--workers" in argv:
        i = argv.index("--workers")
        workers = int(argv[i + 1])
        del argv[i:i + 2]
    first = int(argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        def arena(seed):
            mine = os.path.join(tmp, f"{seed}.tsv")
            done = subprocess.run([sys.executable, "-m", "spider.legs_deaths", mine, argv[0], str(seed), *argv[2:]] +
                                  (["--judged", mine + ".judged"] if keep else []), capture_output=True, text=True)
            print(f"{seed}: {'ok' if done.returncode == 0 else 'FAILED ' + done.stderr.strip()[-800:]}", flush=True)
            return mine if done.returncode == 0 else None

        with ThreadPoolExecutor(workers) as pool:
            made = list(pool.map(arena, range(first, first + count)))
        new = not os.path.exists(out)
        with open(out, "a") as f:
            if new:
                f.write("\t".join(COLUMNS) + "\n")
            for mine in made:
                if mine:
                    f.write(open(mine).read())
        if keep:
            new = not os.path.exists(keep)
            with open(keep, "a") as f:
                for mine in made:
                    if mine:
                        lines = open(mine + ".judged").read().splitlines(keepends=True)
                        f.writelines(lines if new else lines[1:])
                        new = False
    if not all(made):
        sys.exit("some arenas failed")


if __name__ == "__main__":
    main(sys.argv[1:])
