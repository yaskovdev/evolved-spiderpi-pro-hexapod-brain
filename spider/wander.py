"""
The two brains together in MuJoCo: the higher brain evolved in the flat world (spider/world2d.py) reads the sonar and
gives commands to the walking brain (omni3) once a second, in the same arena as the flat world's seed, with walls and
obstacles. Records a GIF and compares the walk with the disc's in the flat world:

    python -m spider.wander runs/world2d-wander1/champion.npz gaits/omni3.npz 1000001 wander.gif

The robot always starts facing +x, so the arena is turned about the start by the disc's starting heading instead.
"""
import argparse
import math

import mujoco
import numpy as np
from PIL import Image

from spider import world2d
from spider.show import save_gif
from spider.walker import CONTROL_HZ, Walker

HEIGHT = 0.25


def arena_xml(seed, turn):
    """The flat world's arena of the seed as MJCF, turned by the angle about the start."""
    half, centres, radii = (a[0] for a in world2d.arenas([seed]))
    c, s = math.cos(turn), math.sin(turn)
    turned = centres @ np.array([[c, s], [-s, c]])
    style = 'contype="1" conaffinity="2" group="1" friction="0.5 0.02 0.001"'
    geoms = []
    for i, (x, y, length) in enumerate([(half, 0, half), (-half, 0, half), (0, half, half), (0, -half, half)]):
        wide = x != 0
        sx, sy = (0.02, length + 0.02) if wide else (length + 0.02, 0.02)
        px, py = c * x - s * y, s * x + c * y
        geoms.append(f'<geom name="arena_wall{i}" type="box" pos="{px} {py} {HEIGHT / 2}" '
                     f'size="{sx} {sy} {HEIGHT / 2}" euler="0 0 {math.degrees(turn)}" rgba="0.55 0.45 0.35 1" {style}/>')
    for i, ((x, y), r) in enumerate(zip(turned, radii)):
        if r > 0:
            geoms.append(f'<geom name="arena_obstacle{i}" type="cylinder" pos="{x} {y} {HEIGHT / 2}" '
                         f'size="{r} {HEIGHT / 2}" rgba="0.6 0.6 0.6 1" {style}/>')
    return "\n    " + "\n    ".join(geoms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("higher")
    parser.add_argument("walking")
    parser.add_argument("seed", type=int)
    parser.add_argument("gif", nargs="?")
    parser.add_argument("--seconds", type=float, default=world2d.SECONDS)
    parser.add_argument("--speed", type=float, default=3)
    parser.add_argument("--size", type=int, nargs=2, default=(600, 400), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--colors", type=int, default=256)
    args = parser.parse_args()

    _, disc = world2d.episodes(args.higher, [args.seed])
    turn = -disc["heading"][0, 0]
    walker = Walker(world=arena_xml(args.seed, turn))
    m = walker.model
    arena = {i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("arena")}
    sonar = m.site("sonar").id
    groups = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    hit = np.zeros(1, np.int32)

    higher = np.load(args.higher)
    hidden = int(higher["hidden"])
    w_in, w_out = (w[0] for w in world2d.unpack(np.asarray(higher["params"])[None], hidden))
    state = {"h": np.zeros(hidden), "command": np.zeros(3), "range": world2d.SONAR_MAX}
    every = round(world2d.DECIDE * CONTROL_HZ)

    def reading(d):
        origin = d.site_xpos[sonar]
        forward = d.site_xmat[sonar].reshape(3, 3)[:, 2]
        a = math.atan2(forward[1], forward[0])
        best = world2d.SONAR_MAX
        for ray in world2d.SONAR_RAYS:
            v = np.array([math.cos(a + ray), math.sin(a + ray), 0.0])
            t = mujoco.mj_ray(m, d, origin, v, groups, 1, -1, hit)
            if t >= 0:
                best = min(best, t)
        return best

    def steer(d, k):
        if k % every == 0:
            state["range"] = reading(d)
            x = np.concatenate([[1.0, state["range"] / world2d.SONAR_MAX], state["h"]])
            state["h"] = np.tanh(w_in @ x)
            state["command"] = np.tanh(w_out @ np.concatenate([[1.0], state["h"]]))
        return state["command"]

    renderer = mujoco.Renderer(m, args.size[1], args.size[0]) if args.gif else None
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.6, -55, 90 + math.degrees(turn)
    options = mujoco.MjvOption()
    frames, path, touching = [], [], []
    frame_every = max(1, round(args.speed * CONTROL_HZ / 10))

    def on_step(d):
        k = len(path)
        p = d.qpos[:2].copy()
        path.append(p)
        touching.append(any(d.contact[i].geom1 in arena or d.contact[i].geom2 in arena for i in range(d.ncon)))
        if renderer is not None and k % frame_every == 0:
            camera.lookat[:] = (p[0] * 0.6, p[1] * 0.6, 0.0)
            renderer.update_scene(d, camera, options)
            scene = renderer.scene
            # The path so far, as a trail of small dots, and the sonar's beam.
            for q in path[::5]:
                if scene.ngeom >= scene.maxgeom:
                    break
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.012, 0, 0]),
                                    np.array([q[0], q[1], 0.005]), np.eye(3).ravel(),
                                    np.array([0.1, 0.4, 0.9, 0.8], np.float32))
                scene.ngeom += 1
            origin = d.site_xpos[sonar]
            end = origin + d.site_xmat[sonar].reshape(3, 3)[:, 2] * state["range"]
            if scene.ngeom < scene.maxgeom:
                mujoco.mjv_connector(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004, origin, end)
                scene.geoms[scene.ngeom].rgba[:] = (0.2, 0.7, 0.3, 0.8)
                scene.ngeom += 1
            frames.append(Image.fromarray(renderer.render()))

    walker.episode(np.load(args.walking)["params"], int(np.load(args.walking)["hidden"]), args.seed, args.seconds,
                   randomise=False, on_step=on_step, kind=str(np.load(args.walking)["brain"]), task="omni", steer=steer)
    if renderer is not None:
        renderer.close()
        save_gif(frames, args.gif, 10, args.colors)

    # Back into the arena's own frame, to compare with the disc.
    c, s = math.cos(-turn), math.sin(-turn)
    path = np.array(path) @ np.array([[c, s], [-s, c]])
    cells = {tuple(((q + 2.0) / world2d.CELL).astype(int)) for q in path}
    contact = sum(touching) / CONTROL_HZ
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    disc_path = disc["pos"][0]
    disc_cells = {tuple(((q + 2.0) / world2d.CELL).astype(int)) for q in disc_path}
    print(f"MuJoCo: walked {length:.1f} m, visited {len(cells) * world2d.CELL ** 2:.2f} m², touched {contact:.1f} s")
    print(f"disc:   walked {np.linalg.norm(np.diff(disc_path, axis=0), axis=1).sum():.1f} m, visited "
          f"{len(disc_cells) * world2d.CELL ** 2:.2f} m², touched {disc['touched'][0].sum() * world2d.DT:.1f} s")


if __name__ == "__main__":
    main()
