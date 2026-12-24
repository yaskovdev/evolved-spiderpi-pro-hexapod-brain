"""
The forager (spider/forage2d.py) and omni3 together in MuJoCo: the same arena, tags, battery and eating as the flat
world's seed, but the robot walks on six legs. The sonar is cast with mj_ray as in spider/wander.py; the camera sits at
the sonar (both are on the head) and sees a tag by the flat world's rules (field of view, reach, slant, misses), hidden
when a ray to it hits a wall or an obstacle first. Compares the episode with the disc's in the flat world:

    python -m spider.forage gaits/forage1.npz gaits/omni3.npz 1000001 forage.gif

A brain of spider/planner2d.py (the planner or the reflex with memory, its champion.npz) walks in its own world: the
battery's life, the tags, their regrowth and the servos' heat of its run (args.json); it gets its pose as perfect
odometry, as in the flat world:

    python -m spider.forage runs/planner2d-ablation-reflex-with-memory/champion.npz gaits/omni5.npz 1000001 forage.gif

This world is its own copy of forage2d.run's and lacks sleep, depleting chargers and --real; spider/body3d.py runs a
planner2d brain in forage2d.run's world itself, with only the body in MuJoCo.

In the dock world (its run's --pad) the food is a charging plate on the floor in front of each tag (yellow), as in
forage2d.run: the robot charges while its centre is on one and it moves less than --rest; dockings are orange:

    python -m spider.forage runs/exp52-pupil-of-seen-oracle-seed1/champion.npz gaits/omni5.npz 2000005 dock.mp4
"""
import argparse
import math

import mujoco
import numpy as np
from PIL import Image

from spider import forage2d, world2d
from spider.show import save_gif
from spider.walker import CONTROL_HZ, Walker
from spider.wander import HEIGHT, arena_xml

TAG = 0.08


def episode(params, hidden, walking, seed, seconds=forage2d.SECONDS, regrow=forage2d.REGROW, foods=forage2d.FOODS,
            gif=None, speed=6, size=(600, 400), colors=256, agent=None, life=forage2d.LIFE, heat=False,
            remove=None, block=None, gap=forage2d.BARRIER_GAP, view_distance=3.2, elevation=-60.0, fps=10, azimuth=0.0,
            restore=None, pad=None, still=1.0, charge=forage2d.EAT, dock_out=forage2d.DOCK, plate_clear=0.0):
    """The forager (its params and hidden units) with the walking brain (a saved gait's path) in MuJoCo, in the flat
    world's arena of the seed: how long it lived (s), its meals, how long it touched the arena (s) and its fitness.
    With gif, also a GIF of it. agent, if given, decides instead of the forager (params and hidden are then ignored),
    called with what the robot senses as forage2d.run's agents are; heat: the servos' heat (forage2d's guessed one);
    remove: (time, tags), those tags are taken away for good at that time (s), dark in the GIF; block: (time, tags),
    forage2d.barrier goes up at that time (a third item: the gap at the nearer end), its gap gap (m); restore: (time,
    tags), tags taken away come back then (remove and restore may also be lists of these, as forage2d.run's for the
    roaming food); pad, still, charge, dock_out and plate_clear: the dock world, as forage2d.run's. The camera looks
    at the arena's middle from view_distance (m), elevation (degrees) above, turned by azimuth (degrees: 180 looks
    from the other side); the film (a GIF, or an MP4 if gif ends
    with .mp4) has fps frames a second, speed times real time."""
    arena, tags, normals = forage2d.world([seed], foods)
    posts = []
    if block is not None:
        posts = forage2d.barrier(arena[0][0], tags[0][list(block[1])], normals[0][list(block[1])],
                                 forage2d.BARRIER_CLEAR if block[0] <= 0 else 0.0, len(block) > 2 and block[2], gap)
        if pad is not None and plate_clear > 0:
            plates = tags[0] + dock_out * normals[0]
            posts = posts[(np.linalg.norm(posts[:, None] - plates[None], axis=2) >= plate_clear).all(axis=1)]
        arena = (arena[0], np.concatenate([arena[1], posts[None]], 1),
                 np.concatenate([arena[2], np.full((1, len(posts)), forage2d.BARRIER_POST)], 1))
    turn = -world2d.Discs([seed], 1).heading[0]
    c, s = math.cos(turn), math.sin(turn)
    rotation = np.array([[c, -s], [s, c]])
    tags, normals = tags[0] @ rotation.T, normals[0] @ rotation.T
    marks = []
    for i, (t, n) in enumerate(zip(tags, normals)):
        # A green square on the wall, facing into the arena; seen by nothing but the GIF.
        p = t + 0.025 * n
        marks.append(f'<geom name="tag{i}" type="box" pos="{p[0]} {p[1]} {HEIGHT / 2}" size="0.005 {TAG} {TAG}" '
                     f'euler="0 0 {math.degrees(math.atan2(n[1], n[0]))}" rgba="0.15 0.55 0.2 1" contype="0" '
                     'conaffinity="0" group="2"/>')
    docks = tags + dock_out * normals
    if pad is not None:
        for i, p in enumerate(docks):
            marks.append(f'<geom name="plate{i}" type="cylinder" pos="{p[0]} {p[1]} 0.002" size="{pad} 0.002" '
                         'rgba="1 0.95 0.45 1" contype="0" conaffinity="0" group="2"/>')
    walker = Walker(world=arena_xml(seed, turn, arena) + "\n    " + "\n    ".join(marks))
    m = walker.model
    walls = {i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("arena")}
    tag_geoms = [m.geom(f"tag{i}").id for i in range(len(tags))]
    plate_geoms = [m.geom(f"plate{i}").id for i in range(len(tags))] if pad is not None else []
    # The barrier's posts wait under the floor.
    post_geoms = [m.geom(f"arena_obstacle{world2d.OBSTACLES + i}").id for i in range(len(posts))]
    if block is not None and block[0] > 0:
        m.geom_pos[post_geoms, 2] -= 2 * HEIGHT
    sonar = m.site("sonar").id
    groups = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    hit = np.zeros(1, np.int32)
    rng = np.random.default_rng([seed, 31])

    brain = forage2d.ForagerBrain(params, hidden) if agent is None else None
    every = round(world2d.DECIDE * CONTROL_HZ)
    start = float(np.random.default_rng([seed, 23]).uniform(0.6, 1.0))
    state = {"command": np.zeros(3), "range": world2d.SONAR_MAX, "battery": start,
             "eating": 0.0, "gone": np.zeros(len(tags)), "alive": True, "lived": 0.0, "meals": [], "seen": -1,
             "bumped": False, "overheated": False, "time": 0.0, "eaten": [], "docked": False}
    # The food's changes in time order: (time, tags, gone from then: inf taken away, 0 back).
    events = sorted([(t, list(k), np.inf) for t, k in ([] if remove is None else remove if isinstance(remove, list)
                                                          else [remove])] +
                    [(t, list(k), 0.0) for t, k in ([] if restore is None else restore if isinstance(restore, list)
                                                     else [restore])], key=lambda e: e[0])
    while events and events[0][0] <= 0:
        _, k, g = events.pop(0)
        state["gone"][k] = g
    room = float(np.random.default_rng([seed, 37]).uniform(*forage2d.ROOM))
    state["temperature"] = room + float(np.random.default_rng([seed, 31]).uniform(0, 20))

    def head(d):
        origin = d.site_xpos[sonar].copy()
        forward = d.site_xmat[sonar].reshape(3, 3)[:, 2]
        return origin, math.atan2(forward[1], forward[0])

    def reading(d):
        origin, a = head(d)
        best = world2d.SONAR_MAX
        for ray in world2d.SONAR_RAYS:
            t = mujoco.mj_ray(m, d, origin, np.array([math.cos(a + ray), math.sin(a + ray), 0.0]), groups, 1, -1, hit)
            if t >= 0:
                best = min(best, t)
        return best

    def camera(d):
        origin, a = head(d)
        eye = origin[:2] + (forage2d.CAMERA_X - world2d.SONAR_X) * np.array([math.cos(a), math.sin(a)])
        best = None
        for i, (t, n) in enumerate(zip(tags, normals)):
            v = t - eye
            distance = float(np.linalg.norm(v))
            bearing = (math.atan2(v[1], v[0]) - a + math.pi) % (2 * math.pi) - math.pi
            if (state["gone"][i] > 0 or abs(bearing) >= forage2d.FIELD or distance >= forage2d.REACH
                    or -(v @ n) / distance <= math.cos(forage2d.SLANT) or rng.random() < forage2d.MISS):
                continue
            # Stop the ray just short of the wall the tag is on.
            to = np.array([*(v / distance), 0.0])
            blocked = mujoco.mj_ray(m, d, np.array([*eye, origin[2]]), to, groups, 1, -1, hit)
            if 0 <= blocked < distance - 0.05:
                continue
            if best is None or distance < best[2]:
                best = (i, bearing, distance)
        return best

    def steer(d, k):
        if not state["alive"]:
            return np.zeros(3)
        if k % every == 0:
            state["range"] = reading(d)
            seen = camera(d)
            state["seen"] = -1 if seen is None else seen[0]
            if pad is not None:
                # The command here is still the last decision's, as in forage2d.run.
                near = np.where(state["gone"] > 0, np.inf, np.linalg.norm(docks - d.qpos[:2], axis=1))
                on = near.min() < pad and np.abs(state["command"]).max() < still
                if on and not state["docked"]:
                    state["meals"].append(d.qpos[:2].copy())
                    state["eaten"].append((state["time"], int(near.argmin())))
                state["docked"] = on
                if on:
                    state["battery"] = min(1.0, state["battery"] + world2d.DECIDE / charge)
            elif seen is not None and seen[2] < forage2d.EAT_RANGE:
                state["eating"] += world2d.DECIDE
            else:
                state["eating"] = 0.0
            if pad is None and state["eating"] >= forage2d.EAT:
                state["battery"], state["eating"] = 1.0, 0.0
                state["gone"][seen[0]] = regrow
                state["meals"].append(d.qpos[:2].copy())
                state["eaten"].append((state["time"], seen[0]))
            if agent is None:
                state["command"] = brain(state["range"], state["battery"], seen is not None,
                                         *(seen[1:] if seen is not None else (0.0, 0.0)))
            else:
                _, a = head(d)
                which = -1 if seen is None else seen[0]
                state["command"] = np.asarray(agent(dict(
                    time=state["time"], vanishes=pad is None, dock_out=dock_out, reading=np.array([state["range"]]),
                    battery=np.array([state["battery"]]),
                    seen=np.array([seen is not None]), bearing=np.array([0.0 if seen is None else seen[1]]),
                    distance=np.array([0.0 if seen is None else seen[2]]), which=np.array([which]),
                    normal=normals[[max(which, 0)]], temperature=np.array([state["temperature"]]),
                    overheated=np.array([state["overheated"]]), bumped=np.array([state["bumped"]]),
                    alive=np.array([True]), pos=d.qpos[None, :2].copy(), heading=np.array([a]))), float)[0]
                state["bumped"] = False
            if state["overheated"]:
                state["command"] = np.zeros(3)
        dt = 1 / CONTROL_HZ
        while events and events[0][0] <= state["time"] + dt:
            _, k, g = events.pop(0)
            state["gone"][k] = g
        if block is not None and state["time"] < block[0] <= state["time"] + dt:
            m.geom_pos[post_geoms, 2] += 2 * HEIGHT
        state["gone"] = np.maximum(state["gone"] - dt, 0)
        effort = np.abs(state["command"]).max()
        state["battery"] -= dt / life * forage2d.drain(state["command"])
        if heat:
            state["temperature"] += dt / forage2d.HEAT_TAU * (room + forage2d.STAND_RISE + forage2d.WALK_RISE * effort
                                                              - state["temperature"])
            state["overheated"] = (state["temperature"] > forage2d.COOLED if state["overheated"]
                                   else state["temperature"] >= forage2d.HOT)
        state["lived"] += dt
        state["time"] += dt
        if state["battery"] <= 0:
            state["alive"] = False
        return state["command"]

    renderer = mujoco.Renderer(m, size[1], size[0]) if gif else None
    view = mujoco.MjvCamera()
    view.distance, view.elevation, view.azimuth = view_distance, elevation, 90 + math.degrees(turn) + azimuth
    options = mujoco.MjvOption()
    options.geomgroup[2] = 1
    options.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False
    frames, path, touching = [], [], []
    frame_every = max(1, round(speed * CONTROL_HZ / fps))
    # The frame rate that makes the film exactly speed times real time.
    fps = speed * CONTROL_HZ / frame_every
    # An MP4 is written as it goes: a long film's frames would not fit in memory.
    mp4 = mp4_writer(gif, size, fps) if gif and str(gif).endswith(".mp4") else None

    def dot(scene, p, size, rgba):
        if scene.ngeom < scene.maxgeom:
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                                np.array([p[0], p[1], 0.005]), np.eye(3).ravel(), np.array(rgba, np.float32))
            scene.ngeom += 1

    def on_step(d):
        k = len(path)
        path.append((d.qpos[:2].copy(), state["battery"]))
        touching.append(state["alive"] and any(d.contact[i].geom1 in walls or d.contact[i].geom2 in walls
                                               for i in range(d.ncon)))
        state["bumped"] |= touching[-1]
        if renderer is not None and k % frame_every == 0:
            view.lookat[:] = (0.0, 0.0, 0.0)
            for i, g in enumerate(tag_geoms):
                m.geom_rgba[g] = ((0.15, 0.55, 0.2, 1) if state["gone"][i] <= 0 else (0.75, 0.75, 0.75, 1)
                                  if np.isfinite(state["gone"][i]) else (0.15, 0.15, 0.15, 1))
            for i, g in enumerate(plate_geoms):
                m.geom_rgba[g] = (1, 0.95, 0.45, 1) if state["gone"][i] <= 0 else (0.35, 0.35, 0.3, 1)
            renderer.update_scene(d, view, options)
            scene = renderer.scene
            # The trail: blue with a full battery, red with an empty one; meals (dockings) orange.
            for q, b in path[::10]:
                b = min(max(b, 0.0), 1.0)
                dot(scene, q, 0.012, (0.9 * (1 - b) + 0.1 * b, 0.25, 0.9 * b + 0.1 * (1 - b), 0.8))
            for q in state["meals"]:
                dot(scene, q, 0.05, (1.0, 0.6, 0.0, 0.9))
            if state["alive"] and state["seen"] >= 0 and scene.ngeom < scene.maxgeom:
                origin, _ = head(d)
                mujoco.mjv_connector(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004, origin,
                                     np.array([*tags[state["seen"]], HEIGHT / 2]))
                scene.geoms[scene.ngeom].rgba[:] = (0.15, 0.7, 0.25, 0.8)
                scene.ngeom += 1
            image = renderer.render().copy()
            # The battery as a bar along the bottom.
            b = min(max(state["battery"], 0.0), 1.0)
            image[-12:-4, 8:8 + int(b * (image.shape[1] - 16))] = (40, 170, 60) if b > 0.25 else (210, 50, 40)
            if mp4 is not None:
                mp4.stdin.write(image.tobytes())
            else:
                frames.append(Image.fromarray(image))

    gait = np.load(walking)
    walker.episode(gait["params"], int(gait["hidden"]), seed, seconds, randomise=False, on_step=on_step,
                   kind=str(gait["brain"]), task="omni", steer=steer)
    if renderer is not None:
        renderer.close()
        if mp4 is not None:
            mp4.stdin.close()
            mp4.wait()
        else:
            save_gif(frames, gif, fps, colors)
    contact = sum(touching) / CONTROL_HZ
    return {"lived": state["lived"], "meals": len(state["meals"]), "contact": contact,
            "fitness": state["lived"] / 60 - forage2d.COLLISION * contact, "hottest": state["temperature"],
            "eaten": state["eaten"], "docks": pad is not None}



def mp4_writer(path, size, fps):
    """ffmpeg taking RGB frames of size (width, height) on its stdin into an MP4."""
    import subprocess
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                             "yuv420p", "-crf", "18", str(path)], stdin=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("forager")
    parser.add_argument("walking")
    parser.add_argument("seed", type=int)
    parser.add_argument("gif", nargs="?")
    parser.add_argument("--seconds", type=float, default=forage2d.SECONDS)
    parser.add_argument("--regrow", type=float, default=forage2d.REGROW)
    parser.add_argument("--foods", type=int, default=forage2d.FOODS)
    parser.add_argument("--speed", type=float, default=6)
    parser.add_argument("--size", type=int, nargs=2, default=(600, 400), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--colors", type=int, default=256)
    parser.add_argument("--fps", type=int, default=10, help="the film's frames a second")
    parser.add_argument("--distance", type=float, default=3.2, help="the camera's distance from the arena's middle (m)")
    parser.add_argument("--elevation", type=float, default=-60.0, help="the camera's elevation (degrees)")
    parser.add_argument("--azimuth", type=float, default=0.0, help="the camera turned about the arena (degrees)")
    parser.add_argument("--remove", type=float, nargs="+", metavar=("TIME", "TAG"),
                        help="take these tags (indices) away for good at TIME (s)")
    parser.add_argument("--block", type=float, nargs=3, metavar=("TIME", "TAG", "TAG"),
                        help="raise a barrier (forage2d.barrier) between the two tags at TIME (s)")
    args = parser.parse_args()
    args.remove = (args.remove[0], [int(t) for t in args.remove[1:]]) if args.remove else None
    args.block = (args.block[0], [int(args.block[1]), int(args.block[2])]) if args.block else None
    forager = np.load(args.forager)
    if "hidden" not in forager:
        planner_brain(args, forager["params"])
        return
    hidden = int(forager["hidden"])
    disc_fitness, disc = forage2d.run(forager["params"], hidden, [args.seed], record=True, regrow=args.regrow,
                                      foods=args.foods)
    mj = episode(forager["params"], hidden, args.walking, args.seed, args.seconds, args.regrow, args.foods, args.gif,
                 args.speed, args.size, args.colors, view_distance=args.distance, elevation=args.elevation,
                 fps=args.fps, azimuth=args.azimuth)
    report(mj, disc_fitness, disc)


def report(mj, disc_fitness, disc):
    lived_disc = (disc["battery"][0] > 0).sum() * world2d.DT
    meals = "dockings" if mj.get("docks") else "meals"
    print(f"MuJoCo: lived {mj['lived']:.0f} s, {mj['meals']} {meals}, touched {mj['contact']:.1f} s, "
          f"fitness {mj['fitness']:.2f}")
    print(f"disc:   lived {lived_disc:.0f} s, {int(disc['ate'][0].sum())} {meals}, touched "
          f"{disc['touched'][0].sum() * world2d.DT:.1f} s, fitness {disc_fitness[0, 0]:.2f}")


def planner_brain(args, params):
    """A brain of spider/planner2d.py in its own world (its run's args.json), in MuJoCo and on the disc."""
    from spider import planner2d

    world = planner2d.settings(args.forager, argparse.Namespace(device="cpu"))
    world.seconds = args.seconds if args.seconds != forage2d.SECONDS else world.seconds
    model = planner2d.Model(world.model, "cpu")

    def make():
        if world.agent in ("reflex", "hand"):
            return planner2d.make_reflex(model, np.atleast_2d(params), 1, world.life, hidden=world.hidden,
                                           occlude=bool(getattr(world, "occlude", False)),
                                           cone=bool(getattr(world, "sonar_cone", False)),
                                           charged=int(getattr(world, "sense_charged", False) or 0))
        return planner2d.make_planner(model, params, [args.seed], world.life)

    gap = getattr(world, "gap", None) or forage2d.BARRIER_GAP
    dock = dict(pad=world.pad, still=world.rest, charge=world.charge, dock_out=world.dock_out or forage2d.DOCK,
                plate_clear=world.plate_clear or 0.0)
    restore = None
    if world.changing == "roam" or world.changing == "mixed" and forage2d.roaming(args.seed):
        # This seed's roaming food, as forage2d.run makes it.
        args.remove, restore = forage2d.roams(args.seed, world.foods)
    elif world.changing in ("roam", "mixed"):
        args.remove, args.block, _ = forage2d.changes(args.seed, world.foods, "alone")
    elif world.changing and args.remove is None and args.block is None:
        # The changing world it evolved in: this seed's changes, as forage2d.run makes them.
        args.remove, args.block, _ = forage2d.changes(args.seed, world.foods, world.changing if world.changing == "alone"
                                                      else world.changing == "harder")
    disc_fitness, disc = forage2d.run(None, 0, [args.seed], record=True, regrow=world.regrow, margin=world.margin,
                                      foods=world.foods, heat=True, life=world.life, seconds=world.seconds,
                                      agent=make(), gap=gap, block=args.block,
                                      # One seed's lists of changes are wrapped: run takes a list as one per seed.
                                      remove=[args.remove] if restore else args.remove, restore=[restore] if restore else None,
                                      **dock)
    mj = episode(None, 0, args.walking, args.seed, world.seconds, world.regrow, world.foods, args.gif, args.speed,
                 args.size, args.colors, agent=make(), life=world.life, heat=True, remove=args.remove,
                 block=args.block, gap=gap, view_distance=args.distance, elevation=args.elevation, fps=args.fps,
                 azimuth=args.azimuth, restore=restore, **dock)
    report(mj, disc_fitness, disc)

if __name__ == "__main__":
    main()
