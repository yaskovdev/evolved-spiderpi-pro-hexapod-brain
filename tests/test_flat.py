"""The flats' worlds (spider/flat.py)."""
import glob
import os
from types import SimpleNamespace

import numpy as np
import pytest

from spider import forage2d, world2d

# Every flat of the training set in the order of its number, and the batch tests' set: flats 1 to 9, whose seeds
# pick the flats the comments name (a seed's flat is its index among the set's files: flat.chosen).
TRAIN = ["worlds/flat.json", *sorted(glob.glob("worlds/train/*.json"), key=lambda f: int(os.path.basename(f)[:-5]))]
NINE = ",".join(f"worlds/train/{n}.json" for n in range(1, 10))


def test_every_tag_is_seen_from_its_plate():
    # A tag could hang inside a post (where one touches its face, or at the outline's outer corners) or behind a box
    # standing against its wall, and the camera never saw it: flat 4's arena 2000005 had one.
    for path in TRAIN:
        os.environ["SPIDER_FLAT"] = path
        try:
            (_, centres, radii), tags, normals = forage2d.world(list(range(2000000, 2000016)), 4, True)
        finally:
            del os.environ["SPIDER_FLAT"]
        n, foods = tags.shape[:2]
        eye = (tags + (forage2d.DOCK - forage2d.CAMERA_X) * normals).reshape(-1, 2)
        heading = np.arctan2(-normals[..., 1], -normals[..., 0]).ravel()
        discs = SimpleNamespace(pos=eye - forage2d.CAMERA_X * np.stack([np.cos(heading), np.sin(heading)], -1),
                                heading=heading, centres=np.repeat(centres, foods, 0), radii=np.repeat(radii, foods, 0))
        never_missed = SimpleNamespace(random=lambda shape: np.ones(shape))
        seen, _, _, which = forage2d.camera(discs, np.repeat(tags, foods, 0), np.repeat(normals, foods, 0),
                                            np.zeros((n * foods, foods), bool), never_missed)
        assert seen.all() and (which == np.tile(np.arange(foods), n)).all(), path


def test_a_flat_that_cannot_keep_its_tags_out_of_sight_says_so(capsys):
    # The world audit (experiment 129): with apart, a flat whose every draw has a tag in another's sight keeps the
    # last one; it used to say nothing.
    from spider import flat
    _, tags, _, _ = flat.arena(flat.load("worlds/flat.json"), 2000000, 4, apart=lambda tags, normals: True)
    assert len(tags) == 4
    assert "note: arena 2000000: no draw of 4 tags had them out of each other's sight" in capsys.readouterr().err


def test_with_area_each_flat_has_its_count_of_chargers():
    # A charger per 12 m² of rooms (experiment 129): the home's density in every flat, at least foods; a batch pads
    # the tags of a flat with fewer than the most with absent ones, and an arena's tags are those it has alone.
    from spider import flat
    assert [flat.chargers(flat.load(path), 4, 12.0) for path in TRAIN] == [4, 4, 4, 6, 7, 10, 4, 6, 4, 4,
                                                                          4, 5, 5, 5, 6, 6, 6, 7, 7, 7]
    assert flat.chargers(flat.load("worlds/train/5.json"), 4) == 4
    seeds = [2000000, 2000001, 2000006]  # flats 4, 6 and 3
    _, tags, _ = flat.worlds(NINE, seeds, 4, area=12.0)
    assert tags.shape == (3, 7, 2) and flat.present(tags).sum(axis=1).tolist() == [7, 4, 6]
    for i, seed in enumerate(seeds):
        _, alone, _ = flat.worlds(NINE, [seed], 4, area=12.0)
        assert np.array_equal(tags[i][flat.present(tags[i])], alone[0])


def test_a_films_map_has_its_chargers(tmp_path):
    # A film with --charger-area has more plates than its --foods in the larger flats: trace_plot drew flat 3's arena
    # with 4 plates, elsewhere than the film's 6 (exp183's films). It takes the count from the trace's stock columns.
    import csv
    import json
    import subprocess
    import sys
    from pathlib import Path

    from spider import trace_plot
    root = Path(__file__).resolve().parent.parent
    flats, seed = "worlds/train/3.json", 2000158
    _, plates, start, flip = trace_plot.arena(flats, seed, 6, True)
    trace = tmp_path / "trace.csv"
    with trace.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["t", "x", "y", "battery", "offspring", "asleep", "charging", "meals", "dark",
                      *(f"stock{k}" for k in range(6))])
        for t, (place, charging) in enumerate([(start, 0), (plates[4], 1), (plates[4], 0), (plates[5], 1)]):
            out.writerow([t + 1, *flip * (place - start), 0.5, 0.0, charging, charging, 0, "0" * 6, *[0.3] * 6])
    done = subprocess.run([sys.executable, "-m", "spider.trace_plot", "map", str(tmp_path / "map.png"), flats,
                           str(seed), str(trace)], cwd=root, env=dict(os.environ, PYTHONPATH=str(root)),
                          capture_output=True, text=True)
    assert done.returncode == 0 and "warning" not in done.stderr, done.stderr[-3000:]
    assert len(json.loads(done.stdout.split(" plates ")[-1])) == 6


def test_mats_lie_on_free_floor_and_are_seen_from_any_side_but_not_under_the_claws(monkeypatch):
    # Experiment 215: chargers as mats on the floor (SPIDER_MATS) instead of tags on the walls.
    import math

    from spider import flat
    monkeypatch.setenv("SPIDER_MATS", "1")
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", math.pi)
    (_, centres, radii), mats, _, _ = flat.arena(flat.load("worlds/flat.json"), 2000000, 4)
    assert (flat.clearance(mats, centres, radii) > flat.RADIUS + flat.START_CLEAR).all()
    mat = mats[:1]
    # Facing the mat 1.5 m off from four sides, then 0.3 m off (no posts: a wall may stand between): seen from every
    # side, not under the claws.
    sides = np.array([0.0, 0.5, 1.0, 1.5]) * math.pi
    for far, seen_ in ((1.5, True), (0.3, False)):
        eye = mat + far * np.stack([np.cos(sides), np.sin(sides)], -1)
        heading = sides + math.pi
        discs = SimpleNamespace(pos=eye - forage2d.CAMERA_X * np.stack([np.cos(heading), np.sin(heading)], -1),
                                heading=heading, centres=np.repeat(centres[None], 4, 0),
                                radii=np.zeros((4, len(radii))))
        never_missed = SimpleNamespace(random=lambda shape: np.ones(shape))
        tags, normals = np.repeat(mat[None], 4, 0), np.tile([[[1.0, 0.0]]], (4, 1, 1))
        seen, _, _, which = forage2d.camera(discs, tags, normals, np.zeros((4, 1), bool), never_missed)
        assert (seen == seen_).all(), far
        if seen_:
            told = forage2d.sight_normal(discs, tags, normals, which)
            assert np.allclose(told, np.stack([np.cos(sides), np.sin(sides)], -1))


def test_the_judges_mats_are_a_20_m2_each_where_the_robot_can_lie_and_cover_the_flat(monkeypatch):
    # task-and-progress.md: ceil(rooms / 20 m²), at least 2; anywhere the robot can lie (MAT_CLEAR, not START_CLEAR's
    # room around), 1.5 m apart, and no floor farther than 8 m of way from a mat.
    from spider import flat
    monkeypatch.setenv("SPIDER_MATS", "1")
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setenv("SPIDER_MAT_COVER", "8")
    assert [flat.chargers(flat.load(path), 2, 20.0) for path in TRAIN] == [3, 3, 2, 4, 5, 7, 3, 4, 3, 3,
                                                                          3, 3, 4, 4, 4, 4, 4, 5, 5, 5]
    # Out of each other's sight (a wall, a shut door or a wardrobe between; addendum 6), and the 8 m checked on the
    # final geometry, the chairs in, at omni5's width (addendum 14).
    monkeypatch.setenv("SPIDER_CHAIRS", "4")
    f = flat.load("worlds/flat.json")
    cells, _, graph = flat.floor_graph(f)
    screen, bare = flat.screens(f), len(flat.posts(f, flat.closed_doors())[0])
    near = []
    for seed in range(2000100, 2000120):
        (_, centres, radii), mats, _, start = flat.arena(f, seed, 3, apart=forage2d.in_sight)
        room = flat.clearance(mats, centres, radii)
        assert (room > flat.MAT_CLEAR).all()
        near.append(room.min())
        assert (np.linalg.norm(mats[:, None] - mats[None], axis=2) + 9 * np.eye(3)).min() >= 1.5
        assert all(flat.hidden(m, np.delete(mats + start, k, 0), screen).all() for k, m in enumerate(mats + start))
        final, _, way = flat.floor_graph(f, None, (centres[bare:] + start, radii[bare:]), start)
        at = [np.linalg.norm(final - (m + start), axis=1).argmin() for m in mats]
        assert np.allclose(final[at], mats + start) and flat.mat_ways(way, at).max() <= 8.0
        assert np.array_equal(start, flat.start(f, seed))
    assert min(near) < flat.RADIUS + flat.START_CLEAR
    # A diagonal step only between two free cells.
    rows, cols = graph.nonzero()
    i, j = (np.round((cells - cells.min(axis=0)) / flat.CHECK).astype(int).T)
    diagonal = (np.abs(i[rows] - i[cols]) == 1) & (np.abs(j[rows] - j[cols]) == 1)
    free = set(zip(i, j))
    assert diagonal.any() and all((i[a], j[b]) in free and (i[b], j[a]) in free
                                  for a, b in zip(rows[diagonal], cols[diagonal]))
    # The way is along the floor: around the walls, longer than the straight line.
    ways = flat.mat_ways(graph, [0])
    assert (ways >= np.linalg.norm(cells - cells[0], axis=1) - 1e-9).all() and ways.max() > np.linalg.norm(
        cells - cells[0], axis=1).max() + 0.5
    with pytest.raises(ValueError, match="0.5 m of way"):
        monkeypatch.setattr(flat, "COVER_TRIES", 20)
        monkeypatch.setenv("SPIDER_MAT_COVER", "0.5")
        flat.arena(f, 2000100, 2)


def test_an_owner_moves_a_mat_to_free_floor_near_to_far_from_where_it_was(monkeypatch):
    # Experiment 230 (forage2d.MATS_MOVE): one mat of each arena moves once, near to far m, onto floor a mat may lie on,
    # 1.5 m from the others; the cells are in the arena's frame (its mats are among them).
    from spider import flat
    monkeypatch.setenv("SPIDER_MATS", "1")
    paths, seeds = NINE, list(range(2000000, 2000012))
    _, tags, _ = flat.worlds(paths, seeds, 4)
    flats = [flat.load(f) for f in flat.files(paths)]
    moves = flat.mat_moves(paths, seeds, tags, 0.5, 1.5, 3600.0, 18000.0)
    assert sum(m is not None for m in moves) >= 10
    for i, (seed, m) in enumerate(zip(seeds, moves)):
        cells = flat.floor_cells(flats, seed)
        mats = tags[i][flat.present(tags[i])]
        assert (np.linalg.norm(mats[:, None] - cells[None], axis=2).min(axis=1) < 1e-9).all()
        if m is None:
            continue
        when, which, at = m
        assert 3600 <= when <= 18000
        assert np.linalg.norm(cells - at, axis=1).min() < 1e-9
        assert 0.5 <= np.linalg.norm(at - tags[i, which]) <= 1.5
        others = np.delete(mats, which, axis=0)
        assert np.linalg.norm(others - at, axis=1).min() >= 1.5


def test_body3d_teacher_walks_planner2d_film_flags_on_six_legs():
    # spider.body3d teacher hands everything after its own options to planner2d film (the teacher's flags, which
    # body3d's own parser does not know) and runs that brain on six legs in MuJoCo.
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    done = subprocess.run([sys.executable, "-m", "spider.body3d", "teacher", "--slow", "10", "3", "--follow",
                           "gaits/exp93-memory.npz", "2000143", "-", "--teach", "--look-near", "--seconds", "20",
                           "--nominal", "--threads", "1"], cwd=root,
                          env=dict(os.environ, PYTHONPATH=str(root), SPIDER_FLAT="worlds/flat.json"),
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.startswith("six legs: score ") and "lived 20 s" in done.stdout, done.stdout


def test_the_film_camera_backs_off_until_the_whole_flat_is_in_the_picture():
    import math

    from spider.body3d import fit_distance
    corners = np.array([[x, y, z] for x in (-3.0, 5.0) for y in (-2.0, 4.0) for z in (0.0, 0.25)])
    lookat, azimuth, elevation, fovy, aspect = np.array((1.0, 1.0, 0.0)), 120.0, -70.0, 45.0, 16 / 9
    distance = fit_distance(corners, lookat, azimuth, elevation, fovy, aspect)
    az, el = math.radians(azimuth), math.radians(elevation)
    forward = np.array((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    right = np.cross(forward, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = corners - (lookat - distance * forward)
    depth = rel @ forward
    x, y = rel @ right / depth, rel @ up / depth
    half_y = math.tan(math.radians(fovy) / 2) * 0.8
    assert np.all(np.abs(y) <= half_y + 1e-9) and np.all(np.abs(x) <= half_y * aspect + 1e-9)
    # and no farther than it needs: some corner touches the picture's room
    assert max(np.max(np.abs(y)) / half_y, np.max(np.abs(x)) / (half_y * aspect)) > 1 - 1e-9


def test_chairs_stand_clear_of_the_posts_and_leave_every_mat_reachable(monkeypatch):
    # exp263: chairs' legs, the thin things the real robot walked into (exp262).
    from spider import flat
    monkeypatch.setenv("SPIDER_MATS", "1")
    monkeypatch.setattr(forage2d, "MATS", True)
    plain = flat.arena(flat.load("worlds/flat.json"), 2000000, 4)
    monkeypatch.setenv("SPIDER_CHAIRS", "3")
    (half, centres, radii), mats, _, start = flat.arena(flat.load("worlds/flat.json"), 2000000, 4)
    assert np.array_equal(mats, plain[1]) and np.array_equal(start, plain[3])
    legs, posts = centres[len(plain[0][1]):], plain[0][1]
    assert len(legs) == 12 and (radii[len(posts):] == flat.CHAIR_LEG).all()
    assert (flat.clearance(legs, posts, plain[0][2]) >= flat.CHAIR_LEG + 0.02).all()
    assert (np.linalg.norm(legs, axis=1) > flat.CHAIR_CLEAR - flat.CHAIR_SIDE).all()
    low, _, seen = flat.reachable(flat.load("worlds/flat.json"), centres + start, radii, start)
    index = np.floor((mats + start - low) / flat.CHECK).astype(int)
    assert seen[index[:, 0], index[:, 1]].all()


def test_a_chairs_leg_is_solid_in_mujoco(monkeypatch):
    # The judge: every post of the flat world is solid in MuJoCo (chairs' legs too, not only the flat world's margin);
    # touching one gives MuJoCo's contact, its impact the body's speed into it along the contact's normal.
    import mujoco

    from spider import body3d, flat
    monkeypatch.setenv("SPIDER_FLAT", "worlds/flat.json")
    monkeypatch.setenv("SPIDER_CHAIRS", "1")
    seed = 2000100
    body = body3d.Body([seed], 1, arena=flat.worlds("worlds/flat.json", [seed], 4)[0], walking="gaits/omni5.npz",
                       seconds=10.0)
    legs = np.flatnonzero(np.isclose(body.radii[0], flat.CHAIR_LEG))
    assert len(legs) == 4 and set(legs) <= set(body.posts)
    # Every other post stands whole in one of the flat's boxes, already solid, but the furniture's legs (tables') and
    # the posts jutting out of the boxes onto the floor (the outline's at a corner that juts into a room), solid too.
    home = flat.load("worlds/flat.json")
    tables = sum(len(x.get("posts", [])) for x in home["fixtures"] if x.get("furniture"))
    boxes = np.array(flat.boxes(home)[0], float).reshape(-1, 5)
    centres, radii = flat.posts(home, flat.closed_doors())
    jut = np.flatnonzero(body3d.in_boxes(centres, boxes) & ~body3d.held(centres, radii, boxes, np.array(home["outline"])))
    assert tables > 0 and len(jut) > 0 and len(body.posts) == 4 + tables + len(jut)
    assert set(jut) <= set(body.posts)
    m, d = body.walker.model, body.walker.data
    body.until = np.inf
    leg = body.centres[0, legs[0]]
    out = (leg - body.centres[0, legs].mean(axis=0)) / np.linalg.norm(leg - body.centres[0, legs].mean(axis=0))
    geom = body.obstacles[list(body.posts).index(legs[0])]
    for speed in (0.2, -0.2):
        d.qpos[:2] = (leg + 0.06 * out) @ body.rotation.T  # its body against the leg, head on
        d.qvel[:] = 0.0
        d.qvel[:2] = -speed * out @ body.rotation.T
        mujoco.mj_forward(m, d)
        body.contact, body.speed = False, 0.0
        body._step(d)
        assert any(geom in (d.contact[i].geom1, d.contact[i].geom2) for i in range(d.ncon))
        assert body.contact
        assert body.speed == pytest.approx(max(speed, 0.0), abs=0.03)


def test_a_foot_striking_a_chairs_leg_while_turning_in_place_is_a_blow(monkeypatch):
    # task-and-progress.md 55b4fac: a touch's speed is the normal part of the relative velocity of the parts that
    # touch, not the body centre's, which turning in place leaves still.
    import mujoco

    from spider import body3d, flat
    monkeypatch.setenv("SPIDER_FLAT", "worlds/flat.json")
    monkeypatch.setenv("SPIDER_CHAIRS", "1")
    seed = 2000100
    body = body3d.Body([seed], 1, arena=flat.worlds("worlds/flat.json", [seed], 4)[0], walking="gaits/omni5.npz",
                       seconds=10.0)
    m, d, w = body.walker.model, body.walker.data, body.walker
    body.until = np.inf
    leg = np.flatnonzero(np.isclose(body.radii[0], flat.CHAIR_LEG))[0]
    geom = body.obstacles[list(body.posts).index(leg)]
    d.qpos[:] = 0.0
    d.qpos[2], d.qpos[3], d.qpos[7:] = 0.12, 1.0, w.stand
    mujoco.mj_forward(m, d)
    foot = m.geom("lf_foot").id
    r = d.geom_xpos[foot, :2] - d.qpos[:2]
    along = np.array([-r[1], r[0]]) / np.linalg.norm(r)  # where the foot goes turning left
    # The robot moved so that its foot just touches the leg ahead of it (the flat's geoms are static: they stay).
    d.qpos[:2] = m.geom_pos[geom, :2] - along * (m.geom_size[geom, 0] + m.geom_size[foot, 0] - 0.002) - r
    d.qvel[:] = 0.0
    d.qvel[5] = 1.0
    mujoco.mj_forward(m, d)
    assert any(geom in (d.contact[i].geom1, d.contact[i].geom2) for i in range(d.ncon))
    body.contact, body.speed = False, 0.0
    body._step(d)
    assert body.speed < forage2d.HIT_SPEED  # the body's centre does not move into the leg
    body.tally = np.zeros(3)
    body._substep(d, d.qvel.copy())
    assert body.contacts.blown == {("chair", 0): 0.0} and body.tally[1] == 1
    assert (foot, ("chair", 0)) in body.contacts.active
    # One chair is one obstacle (its four legs), as a table is and a box (a wall, a fixture) is.
    legs = [body.label[g] for g, p in zip(body.obstacles, body.posts) if np.isclose(body.radii[0, p], flat.CHAIR_LEG)]
    assert legs == [("chair", 0)] * 4
    tables = [body.label[g] for g in body.obstacles if body.label[g][0] == "furniture"]
    assert len(tables) > len(set(tables)) > 0


def test_furniture_the_robot_fits_under_is_its_legs_and_the_rest_boxes():
    # A table's legs are posts outside every box (cylinders in MuJoCo, legs_deaths's furniture, not chairs); a bed or
    # a wardrobe is a box, solid in both worlds.
    from spider import body3d, flat, legs_deaths
    path = "worlds/train/3.json"
    f = flat.load(path)
    furniture = [x for x in f["fixtures"] if x.get("furniture")]
    legs = np.array([p for x in furniture if "posts" in x for p in x["posts"]])
    assert len(legs) >= 8 and any("box" in x for x in furniture)
    assert flat.UNDER > flat.ROBOT_TOP
    boxes, fixture = flat.boxes(f)
    assert sum(fixture) == len(flat.fixture_boxes(f)) == sum("box" in x for x in f["fixtures"])
    assert not body3d.in_boxes(legs[:, :2], np.array(boxes, float)).any()
    centres, radii = flat.posts(f, flat.closed_doors())
    at = [np.flatnonzero(np.all(np.isclose(centres, leg[:2]), axis=1) & np.isclose(radii, leg[2]))[0] for leg in legs]
    assert set(legs_deaths.kinds(centres, radii, path)[at]) == {"furniture"}
    assert not np.isclose(legs[:, 2], flat.CHAIR_LEG).any()


def test_the_test_flats_load_and_place_their_arenas_as_the_judge_does():
    # Only loaded, drawn and checked: no brain runs on them (AGENTS.md).
    from spider import flat
    train, test = flat.files("train"), flat.files("test")
    assert len(train) == 20 and len(test) >= 10 and not set(train) & set(test)
    assert all(os.path.basename(os.path.dirname(p)) == "test" for p in test)
    f = flat.load(test[0])
    assert any(x.get("furniture") for x in f["fixtures"]) and "held out" in f["about"]
    flat.check(test[0], arenas=2)


def test_a_slanted_outline_edge_is_a_turned_wall_in_mujoco_not_its_bounding_box():
    # MuJoCo's walls stand where the sensors' posts do: a slanted edge's wall a turned strip outside the floor, which
    # leaves the floor free, where its bounding box would cover a room's corner.
    from matplotlib.path import Path as Polygon
    from spider import body3d, flat
    home = flat.load("worlds/test/8.json")
    o = np.array(home["outline"], float)
    solid, _ = flat.boxes(home)
    edges = np.array(solid[:len(o)], float)
    slanted = edges[~np.isclose(np.sin(2 * edges[:, 4]), 0.0)]
    assert len(slanted) >= 2
    x, y = np.meshgrid(np.arange(o[:, 0].min(), o[:, 0].max(), 0.02), np.arange(o[:, 1].min(), o[:, 1].max(), 0.02))
    floor = np.column_stack([x.ravel(), y.ravel()])

    def off(a, b):
        u = (b - a) / np.linalg.norm(b - a)
        return np.abs(u[0] * (floor[:, 1] - a[1]) - u[1] * (floor[:, 0] - a[0]))

    floor = floor[Polygon(o).contains_points(floor) & (np.min([off(a, b) for a, b in zip(o, np.roll(o, -1, 0))], 0) > 0.01)]
    assert not body3d.in_boxes(floor, edges).any()
    reach = np.abs(slanted[:, 2:3]) + 0.05
    assert body3d.in_boxes(floor, np.concatenate([slanted[:, :2] - reach, slanted[:, :2] + reach], 1)).any()
    centres, _ = flat.posts(home)
    owner = flat.owners(home)
    assert body3d.in_boxes(centres[(owner >= 0) & (owner < len(o))], edges, 0.03).all()


def test_the_body_on_six_legs_keeps_the_gaits_free_velocity_for_the_stall(monkeypatch):
    # forage2d.run's SPIDER_STALL compares the step walked with the gait's free walk (discs.velocity): MuJoCo's body
    # keeps the flat world's disc's at the command, else no contact is ever a stall on six legs (the addendum, item 5).
    from spider import body3d, flat
    monkeypatch.setenv("SPIDER_FLAT", "worlds/flat.json")
    seed = 2000100
    body = body3d.Body([seed], 1, arena=flat.worlds("worlds/flat.json", [seed], 4)[0], walking="gaits/omni5.npz",
                       seconds=10.0)
    disc = world2d.Discs([seed], 1, arena=flat.worlds("worlds/flat.json", [seed], 4)[0])
    command = np.array([[0.0, 1.0, 0.0]])
    for _ in range(20):
        body.move(command)
        disc.walk_free(command)
    assert body.velocity[0, 1] > 0.1
    assert np.allclose(body.velocity, disc.velocity)
