"""The deaths' sorting (spider/deaths.py)."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spider import deaths

ROOT = Path(__file__).resolve().parent.parent


def test_the_way_goes_round_a_wall_and_is_none_through_a_closed_one():
    start, target = np.array([-1.0, 0.0]), np.array([[1.0, 0.0]])
    open_ = deaths.way_lengths(2.0, np.zeros((0, 2)), np.zeros(0), start, target, 0.15)
    assert abs(open_[0] - 1.9) < 0.06
    # Posts across the middle leave a 0.7 m gap at the top, room for the 0.56 m body.
    ys = np.arange(-2.0, 1.21, 0.1)
    posts = np.stack([np.zeros_like(ys), ys], axis=1)
    round_ = deaths.way_lengths(2.0, posts, np.full(len(ys), 0.1), start, target, 0.15)
    assert 3.0 < round_[0] < 4.5
    ys = np.arange(-2.0, 2.01, 0.1)
    posts = np.stack([np.zeros_like(ys), ys], axis=1)
    assert np.isinf(deaths.way_lengths(2.0, posts, np.full(len(ys), 0.1), start, target, 0.15)[0])


def test_aim_takes_the_nearest_plate_held_lit_and_counts_the_mapped_walls_its_own_way_crosses():
    from spider import fast_reflex
    # Its map is sure of a wall at x = 0.5 from side to side, between where it died (-1, 0) and plate 0.
    grid = np.zeros(fast_reflex.GRID * fast_reflex.GRID)
    for y in np.arange(-fast_reflex.EXTENT + 0.05, fast_reflex.EXTENT, fast_reflex.CELL):
        grid[fast_reflex.cell(0.5, y)[0]] = fast_reflex.LIMIT
    docks = np.array([[1.0, 0.0], [-1.0, 0.8], [-2.0, -2.0], [2.0, 2.0]])
    food = np.zeros((len(docks), 3))
    food[:, :2] = docks
    # Plate 1, the nearest, is held dark till 50 s; plate 3 is unknown.
    snap = {"time": 10.0, "pos": np.array([-1.0, 0.0]), "grid": grid, "food": food,
            "known": np.array([True, True, True, False]), "until": np.array([0.0, 50.0, 0.0, 0.0]),
            "flags": np.array([0, 0, 0, 0, 0, 0, 200, 4, 1, 2, 3])}
    row = deaths.aim(snap, docks, 0.15, 2.5, np.zeros((0, 2)), np.zeros(0), np.array([True, True, False, False]),
                     np.array([-1.0, 0.0]), np.array([1.0, -3.0]))
    assert row["goal"] == "0" and row["goal_lit"] == "yes"
    assert abs(row["goal_straight"] - 2.0) < 1e-9
    assert abs(row["goal_from_wake"] - 3.0) < 1e-9
    assert row["crossed"] > 0
    assert row["best"] == "1" and row["best_way"] < 0.8


def test_frontier_left_is_none_behind_floor_looked_at_but_not_held_free_unless_the_way_may_cross_it():
    from spider import fast_reflex
    g = fast_reflex.GRID
    x = (np.arange(g * g) // g + 0.5) * fast_reflex.CELL - fast_reflex.EXTENT
    # Free floor west of x = 0, looked at as far as x = 0.3 (the strip between neither free nor a wall), east unlooked.
    grid = np.where(x < 0.0, -1.0, 0.0)
    looked = (x < 0.3).astype(float)
    blocks = (np.arange(g * g) // g) // fast_reflex.BLOCK * fast_reflex.BLOCKS + \
        (np.arange(g * g) % g) // fast_reflex.BLOCK
    counts = np.bincount(blocks, looked, fast_reflex.BLOCKS ** 2)
    flags = np.zeros(40, np.int64)
    flags[9], flags[10], flags[12], flags[16] = 0, 3, 1000, 2
    snap = {"pos": np.array([-1.0, 0.0]), "heading": 0.0, "grid": grid, "looked": looked, "counts": counts,
            "flags": flags}
    row = deaths.frontier_left(snap)
    assert np.isinf(row["frontier"])
    assert 1.4 < row["frontier_loose"] < 1.6
    flags[16] = 3
    assert deaths.frontier_left(snap) == {"frontier": row["frontier_loose"], "frontier_loose": row["frontier_loose"]}
    flags[16] = 1
    assert deaths.frontier_left(snap)["frontier"] == row["frontier_loose"]
    flags[16] = 0
    assert deaths.frontier_left(snap) == {}


def test_a_death_tells_the_plate_it_last_woke_by_and_whether_that_plate_was_lit():
    # It lies on plate 0, gone dark, until step 20, then walks for plate 1 and dies on the way.
    n = 50
    pos = np.zeros((n, 2))
    pos[20:, 0] = np.linspace(0.0, 1.5, n - 20)
    asleep = np.zeros(n, bool)
    asleep[:20] = True
    gone = np.zeros((n, 2))
    gone[:, 0] = 1.0
    t = {"battery": np.linspace(0.2, 0.0, n), "pos": pos, "touched": np.zeros(n, bool), "asleep": asleep,
         "gone": gone, "ate": np.zeros(n, bool), "impact": np.full(n, -1.0)}
    row, wake, _ = deaths.death(t, np.array([[0.05, 0.0], [3.0, 0.0]]), 0.15, 5.0, np.zeros((0, 2)), np.zeros(0),
                                7200.0)
    assert wake == 20
    assert abs(row["woke_plate"] - 0.05) < 1e-9 and row["woke_lit"] == "no"


def test_lifelong_totals_run_to_the_death_or_to_the_end():
    n = 50
    pos = np.zeros((n, 2))
    pos[20:, 0] = np.arange(n - 20) * 0.05
    ate = np.zeros(n, bool)
    ate[[5, 45]] = True
    t = {"battery": np.full(n, 0.5), "pos": pos, "ate": ate}
    assert deaths.lifelong(t) == {"meals": 2, "walked_life": pytest.approx(29 * 0.05)}
    # Dead at step 35: 14 of its 29 steps walked, its second meal yet to come.
    t["battery"] = np.where(np.arange(n) < 35, 0.5, 0.0)
    assert deaths.lifelong(t) == {"meals": 1, "walked_life": pytest.approx(14 * 0.05)}


def test_sight_counts_a_lit_tag_in_the_camera_s_field_reach_and_slant_not_behind_a_post():
    from spider import forage2d, world2d
    every = round(world2d.DECIDE / forage2d.DT)
    n = 4 * every
    # It faces +x from the origin throughout; the camera saw a tag at its first two decisions.
    t = {"pos": np.zeros((n, 2)), "heading": np.zeros(n), "seen": np.zeros(n), "gone": np.zeros((n, 5))}
    t["seen"][:2 * every] = 1.0
    # Tag 0 ahead, facing it; 1 behind it; 2 ahead but its face turned 70 degrees away; 3 ahead behind a post;
    # 4 ahead, facing it, but dark.
    tags = np.array([[1.5, 0.0], [-1.5, 0.0], [1.5, 0.5], [1.5, -0.6], [1.0, 0.3]])
    a = np.radians(70.0)
    normals = np.array([[-1.0, 0.0], [1.0, 0.0], [-np.cos(a), np.sin(a)], [-1.0, 0.0], [-1.0, 0.0]])
    t["gone"][:, 4] = 100.0
    posts, radii = np.array([[0.8, -0.32]]), np.array([0.1])
    looked, plates, saw = deaths.sight(t, tags, normals, posts, radii, 0, n)
    assert plates == "0"
    assert abs(looked - 4 * world2d.DECIDE) < 1e-9 and abs(saw - 2 * world2d.DECIDE) < 1e-9
    # From its third decision tag 0 goes dark too: nothing lit left in sight.
    t["gone"][2 * every:, 0] = 100.0
    looked, plates, _ = deaths.sight(t, tags, normals, posts, radii, 0, n)
    assert plates == "0" and abs(looked - 2 * world2d.DECIDE) < 1e-9


def test_placed_counts_where_a_turn_would_bring_a_lit_tag_into_the_camera_s_sight():
    from spider import forage2d, world2d
    every = round(world2d.DECIDE / forage2d.DT)
    n = 6 * every
    # It stands at the origin facing +x; asleep from its sixth decision.
    t = {"pos": np.zeros((n, 2)), "heading": np.zeros(n), "gone": np.zeros((n, 5)), "asleep": np.zeros(n, bool)}
    t["asleep"][5 * every:] = True
    # Tag 0 beside it, facing it: a turn away; 1 ahead, facing it; 2 beside it behind a post; 3 behind it, its face
    # turned 70 degrees away; 4 beside it out of reach.
    tags = np.array([[0.0, 1.5], [1.5, 0.0], [0.0, -1.5], [-1.5, 0.0], [0.0, 2.5]])
    a = np.radians(70.0)
    normals = np.array([[0.0, -1.0], [-1.0, 0.0], [0.0, 1.0], [np.cos(a), np.sin(a)], [0.0, -1.0]])
    posts, radii = np.array([[0.0, -0.8], [5.0, 5.0]]), np.array([0.1, 0.0])
    # Tag 0 dark at its first two decisions and its fifth; tag 1 known from 3 s.
    t["gone"][:2 * every, 0] = t["gone"][4 * every:5 * every, 0] = 100.0
    until = np.array([np.inf, 3.0, np.inf, np.inf, np.inf]) * world2d.DECIDE
    placed, placed_at, faced = deaths.placed(t, tags, normals, posts, radii, until)
    assert placed.tolist() == [2 * world2d.DECIDE, 3 * world2d.DECIDE, 0, 0, 0]
    assert placed_at.tolist() == [2 * world2d.DECIDE, 0, np.inf, np.inf, np.inf]
    assert faced.tolist() == [0, 3 * world2d.DECIDE, 0, 0, 0]


class _Brain:
    """A brain whose memory learns plate 3 for robot 1 at its decision at 2 s."""

    def __init__(self):
        self.grid, self.food = np.zeros((2, 4)), np.zeros((2, 12, 3))
        self.known, self.until, self.flags = np.zeros((2, 12), bool), np.zeros((2, 12)), np.zeros(3)

    def __call__(self, o):
        if o["time"] == 2.0:
            self.known[1, 3] = True
        return np.zeros((2, 4))


def test_the_mourner_keeps_when_the_memory_first_knew_each_plate():
    deaths.known_at.clear()
    deaths.at_death.clear()
    deaths.map_diag.seen.clear()
    spy = deaths.Mourner(_Brain())
    truth = {"centres": np.zeros((2, 0, 2)), "radii": np.zeros((2, 0))}
    for time in (1.0, 2.0, 3.0):
        spy({"time": time, "truth": truth, "alive": np.ones(2, bool), "pos": np.zeros((2, 2))})
    times = deaths.known_at["times"]
    assert times[1, 3] == 2.0
    times[1, 3] = np.inf
    assert np.isinf(times).all()


class _Looker(_Brain):
    """A brain whose map holds every block looked from its decision at 2 s, and whose memory knows plate 1 for robot 0
    from 4 s."""

    def __init__(self):
        super().__init__()
        self.counts = np.zeros((2, deaths.fast_reflex.BLOCKS ** 2))

    def __call__(self, o):
        if o["time"] == 2.0:
            self.counts[:] = deaths.fast_reflex.BLOCK ** 2
        if o["time"] == 4.0:
            self.known[0, 1] = True
        return np.zeros((2, 4))


def test_the_mourner_keeps_when_the_floor_before_a_tag_was_held_looked_and_how_long_it_was_missed_lit():
    deaths.known_at.clear()
    deaths.at_death.clear()
    deaths.map_diag.seen.clear()
    spy = deaths.Mourner(_Looker())
    tags = np.array([[[1.0, 0.0], [0.0, 1.0]]] * 2)
    truth = {"centres": np.zeros((2, 0, 2)), "radii": np.zeros((2, 0)), "tags": tags, "normals": -tags,
             "gone": np.array([[100.0, 0.0], [0.0, 0.0]])}
    for time in (1.0, 2.0, 3.0, 4.0, 5.0):
        spy({"time": time, "truth": truth, "alive": np.array([True, time < 3.0]), "pos": np.zeros((2, 2))})
    assert deaths.known_at["floor"].tolist() == [[2.0, 2.0], [2.0, 2.0]]
    # Robot 0's plate 0 was dark, its plate 1 lit and its floor held looked from 2 s till its memory knew it at 4 s;
    # robot 1 died at 3 s (a dead robot misses nothing).
    assert deaths.known_at["missed"].tolist() == [[0.0, 2.0], [1.0, 1.0]]


def test_deaths_sorts_a_death_in_each_arena_and_writes_their_plates(tmp_path):
    # A second arena's plate rows once went into a name a death before had taken for its plates in sight, and broke.
    env = dict(os.environ, PYTHONPATH=str(ROOT), SPIDER_FLAT="worlds/flat.json")
    done = subprocess.run([sys.executable, "-m", "spider.deaths", str(tmp_path), "tests/brains/flat-reflex/champion.npz",
                           "--seconds", "60", "--life", "20", "--episodes", "2", "--threads", "1"], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    rows = list(csv.DictReader((tmp_path / "deaths.tsv").open(), delimiter="\t"))
    assert sum(row["world"] == "nominal" and row["class"] != "lives" for row in rows) == 2
    # Every row, the living too, has its whole life's columns (those score's stats give without --fitness energy).
    assert all(row[c] for row in rows for c in ("meals", "walked_life", "seen", "contact_awake", "hits", "stocked",
                                                "left_life"))
    plates = list(csv.DictReader((tmp_path / "plates.tsv").open(), delimiter="\t"))
    assert {(row["world"], row["seed"]) for row in plates} == {(row["world"], row["seed"]) for row in rows}
    assert all(float(row["placed"]) >= 0 and float(row["faced"]) >= 0 and row["placed_at"] for row in plates)


def test_compare_pairs_each_run_s_deaths_with_the_first_run_s_in_the_same_arenas(tmp_path):
    from spider import deaths_compare

    def run(name, flat, classes):
        path = tmp_path / name / flat
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("world\tseed\tclass\n" + "".join(f"{w}\t{s}\t{c}\n" for (w, s), c in classes.items()))
        return name, str(tmp_path / name / "{f}")

    first = run("a", "1", {("robust", "0"): "stuck", ("robust", "1"): "lives", ("nominal", "0"): "astray"})
    other = run("b", "1", {("robust", "0"): "lives", ("robust", "1"): "asleep", ("nominal", "0"): "astray"})
    run("b", "2", {("robust", "0"): "stuck"})
    done, counts, against = deaths_compare.compare([first, other], ["1", "2"])
    assert done == ["1"]
    assert counts["a", "robust"] == {"stuck": 1} and counts["b", "robust"] == {"asleep": 1}
    assert against["b", "robust"] == ({"asleep": 1}, {"stuck": 1})
    assert against["b", "nominal"] == ({}, {}) and counts["b", "nominal"] == {"astray": 1}


def test_paired_counts_the_arenas_where_only_one_of_two_runs_dies(tmp_path):
    # Experiment 190: the deaths paired by arena, whose error is the square root of the arenas where only one run dies.
    from spider import deaths_compare

    def run(name, classes):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("world\tseed\tclass\n" + "".join(f"{w}\t{s}\t{c}\n" for (w, s), c in classes.items()))
        return name, str(tmp_path / name / "{f}")

    first = run("a", {("robust", "0"): "lives", ("robust", "1"): "lives", ("robust", "2"): "stuck",
                      ("nominal", "0"): "astray"})
    other = run("b", {("robust", "0"): "asleep", ("robust", "1"): "astray", ("robust", "2"): "lives",
                      ("nominal", "0"): "astray"})
    assert deaths_compare.paired([first, other], ["1"]) == {"b": (2, 1)}
    assert deaths_compare.paired([first, other], ["1"], lambda f, k: k[0] == "nominal") == {"b": (0, 0)}
    assert deaths_compare.net(2, 1) == "+1 ± 1.7"
    assert deaths_compare.paired([first, ("c", ",".join([other[1]] * 2))], ["1"]) == {"c": None}


def test_energy_pairs_each_run_s_score_with_the_first_run_s_in_the_same_arenas(tmp_path):
    from spider import deaths_compare

    def run(name, scores):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("world\tseed\tclass\tfitness\n" + "".join(f"{w}\t{s}\tlives\t{v}\n" for (w, s), v in scores.items()))
        return name, str(tmp_path / name / "{f}")

    first = run("a", {("robust", "0"): 1.0, ("robust", "1"): 5.0, ("nominal", "0"): 2.0, ("nominal", "1"): 2.0})
    other = run("b", {("robust", "1"): 6.0, ("robust", "0"): 3.0, ("nominal", "0"): 2.0, ("nominal", "1"): 3.0})
    scores = deaths_compare.energy([first, other], ["1"])
    assert scores["a", "robust"] == (3.0, 0.0, 0.0)
    mean, diff, error = scores["b", "robust"]
    assert (mean, diff) == (4.5, 1.5) and abs(error - 0.5) < 1e-12
    mean, diff, error = scores["b", "both"]
    assert (mean, diff) == (3.5, 1.0) and abs(error - (2 / 3) ** 0.5 / 2) < 1e-12


def test_energy_with_the_store_kept_adds_what_the_plates_held_as_each_life_ended(tmp_path):
    from spider import deaths_compare

    def run(name, rows, columns=("stocked", "left_life")):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("\t".join(("world", "seed", "class", "fitness") + columns) + "\n"
                    + "".join("\t".join(map(str, row)) + "\n" for row in rows))
        return name, str(tmp_path / name / "{f}")

    first = run("a", [("robust", 0, "lives", 5.0, 2.0, 1.0), ("nominal", 0, "astray", 1.0, 2.0, 1.5)])
    # In robust it takes 1 less and leaves it in the plates: a tie with the store kept, 1 behind without.
    other = run("b", [("robust", 0, "lives", 4.0, 2.0, 2.0), ("nominal", 0, "lives", 3.0, 2.0, 0.5)])
    mean, diff, error = deaths_compare.energy([first, other], ["1"], kept=True)["b", "both"]
    assert (mean, diff) == (2.75, 0.5) and abs(error - 0.5) < 1e-12
    old = run("c", [("robust", 0, "lives", 4.0), ("nominal", 0, "lives", 3.0)], ())
    assert deaths_compare.energy([first, old], ["1"], kept=True) is None


def test_both_live_says_how_much_of_the_energy_difference_the_arenas_both_live_in_hold_and_where_it_went(tmp_path):
    from spider import deaths_compare

    def run(name, rows, columns):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("\t".join(("world", "seed", "class", "fitness") + columns) + "\n"
                    + "".join("\t".join(map(str, row)) + "\n" for row in rows))
        return name, str(tmp_path / name / "{f}")

    first = run("a", [("robust", 0, "lives", 5.0, 10.0, 1.0), ("robust", 1, "lives", 6.0, 20.0, 1.0),
                      ("nominal", 0, "lives", 7.0, 30.0, 1.0), ("nominal", 1, "stuck", 0.0, 5.0, 0.5)],
                ("walked_life", "taken"))
    # Walking 4 and 8 m more where both live, it gathers 1 less in each; where either dies, the difference is not held.
    other = run("b", [("robust", 0, "lives", 4.0, 14.0), ("robust", 1, "lives", 5.0, 28.0),
                      ("nominal", 0, "astray", 1.0, 2.0), ("nominal", 1, "lives", 3.0, 9.0)], ("walked_life",))
    lives = deaths_compare.both_live([first, other], ["1"])
    n, of, held, columns = lives["b"]
    assert (n, of, held) == (2, 4, -0.5)
    assert columns == {"walked_life": pytest.approx((6.0, 2.0))}
    assert deaths_compare.both_live([first, ("c", ",".join([other[1]] * 2))], ["1"]) == {"c": None}


def test_bands_tell_the_robust_world_s_deaths_by_the_arena_s_forward_gain(tmp_path):
    # Experiment 187: knowing every plate from the start saves nearly every death but the slow robots' (below 0.7).
    from spider import deaths_compare
    from spider.world2d import robust_sensor

    seeds = list(range(2000100, 2000300))
    gains = robust_sensor(seeds)[:, 6]
    slow, mid, fast, faster = (next(s for s, g in zip(seeds, gains) if test(g)) for test in
                               (lambda g: g < 0.7, lambda g: 0.7 <= g < 1, lambda g: g >= 1, lambda g: g >= 1.1))
    path = tmp_path / "a" / "1"
    path.mkdir(parents=True)
    rows = [("robust", slow, "asleep"), ("robust", mid, "lives"), ("robust", fast, "astray"),
            ("robust", faster, "lives"), ("nominal", slow, "astray")]
    with open(path / "deaths.tsv", "w") as f:
        f.write("world\tseed\tclass\n" + "".join(f"{w}\t{s}\t{c}\n" for w, s, c in rows))
    first = "a", str(tmp_path / "a" / "{f}")
    banded = deaths_compare.bands([first, ("b", ",".join([first[1]] * 2))], ["1"])
    assert banded["arenas"] == {0: 1, 1: 1, 2: 2}
    assert banded["a", 0] == {"asleep": 1} and banded["a", 1] == {} and banded["a", 2] == {"astray": 1}
    assert banded["b", 0] == {"asleep": 2}
    assert [deaths_compare.band_name(i) for i in range(3)] == ["below 0.7", "0.7 to 1", "1 and above"]


def test_not_slow_tells_deaths_and_energy_over_the_arenas_where_the_robot_is_not_slow(tmp_path):
    # Experiment 188: exploring's mends are judged where the robot is not slow: the robust world's arenas at forward
    # gain 0.7 and above, and the nominal world's, whatever its seed's gain (experiment 187).
    from spider import deaths_compare
    from spider.world2d import robust_sensor

    seeds = list(range(2000100, 2000300))
    gains = robust_sensor(seeds)[:, 6]
    slow, fast = (next(s for s, g in zip(seeds, gains) if test(g)) for test in (lambda g: g < 0.7, lambda g: g >= 1))

    def run(name, rows):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("world\tseed\tclass\tfitness\n" + "".join(f"{w}\t{s}\t{c}\t{e}\n" for w, s, c, e in rows))
        return name, str(tmp_path / name / "{f}")

    first = run("a", [("robust", slow, "asleep", 0.0), ("robust", fast, "astray", 1.0),
                      ("nominal", slow, "lives", 2.0)])
    other = run("b", [("robust", slow, "lives", 9.0), ("robust", fast, "lives", 2.0),
                      ("nominal", slow, "stuck", 2.5)])
    got = deaths_compare.not_slow([first, other], ["1"])
    assert got["arenas"] == 2
    assert got["a"][0] == {"astray": 1} and got["b"][0] == {"stuck": 1}
    assert got["b"][1] == pytest.approx((2.25, 0.75, 0.25))
    assert got["b"][2] == (1, 1) and got["a"][2] is None


def test_cut_counts_the_deaths_with_a_frontier_only_over_floor_the_map_did_not_hold_free(tmp_path):
    # Issue 58: with --frontier-free a band of cells looked at but never held free sealed a doorway, and the robot died
    # with no frontier left over the floor held free (frontier inf) while one over any floor was (frontier_loose).
    from spider import deaths_compare

    def run(name, rows, columns=("frontier", "frontier_loose")):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("\t".join(("world", "seed", "class") + columns) + "\n"
                    + "".join("\t".join(map(str, row)) + "\n" for row in rows))
        return name, str(tmp_path / name / "{f}")

    # Of those, the sealed had less than SEALED of the floor seen; the rest had looked over the flat (experiment 181).
    rows = [("robust", 0, "asleep", "inf", 2.5, 0.99), ("robust", 1, "asleep", "inf", "inf", 0.5),
            ("robust", 2, "astray", 1.0, 1.0, 0.4), ("nominal", 0, "astray", "inf", 0.7, 0.6),
            ("nominal", 1, "lives", "inf", 3.0, 0.3)]
    first = run("a", rows, ("frontier", "frontier_loose", "seen"))
    old = run("b", [("robust", s, "lives") for s in range(3)] + [("nominal", s, "astray") for s in range(2)], ())
    unseen = run("c", [row[:-1] for row in rows])
    severed = deaths_compare.cut([first, old, unseen], ["1"])
    assert severed["a", "robust"] == {"asleep": 1} and severed["a", "nominal"] == {"astray": 1}
    assert severed["a", "robust", "sealed"] == {} and severed["a", "nominal", "sealed"] == {"astray": 1}
    assert severed["b"] is None
    assert severed["c", "nominal"] == {"astray": 1} and ("c", "nominal", "sealed") not in severed


def test_the_figure_draws_energy_against_the_first_run_only_when_there_is_another_run(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from spider import deaths_compare

    def run(name, rows):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("world\tseed\tclass\tfitness\n")
            f.write("".join(f"{w}\t{s}\t{c}\t{v}\n" for (w, s), (c, v) in rows.items()))
        return name, str(tmp_path / name / "{f}")

    first = run("a", {("robust", "0"): ("astray", 1), ("robust", "1"): ("lives", 5), ("nominal", "0"): ("lives", 2)})
    other = run("b", {("robust", "0"): ("lives", 3), ("robust", "1"): ("lives", 6), ("nominal", "0"): ("asleep", 1)})
    for runs, panels in (([first, other], 3), ([first], 2)):
        done, counts, _ = deaths_compare.compare(runs, ["1"])
        png = tmp_path / f"{len(runs)}.png"
        deaths_compare.draw(runs, done, counts, str(png), deaths_compare.energy(runs, done))
        assert png.stat().st_size > 0 and len(plt.gcf().axes) == panels
        plt.close("all")


def test_several_dirs_of_a_run_add_their_deaths_and_score_their_mean_in_each_arena(tmp_path):
    from spider import deaths_compare

    def run(name, rows):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        with open(path / "deaths.tsv", "w") as f:
            f.write("world\tseed\tclass\tfitness\n")
            f.write("".join(f"{w}\t{s}\t{c}\t{v}\n" for (w, s), (c, v) in rows.items()) + "nominal\t0\tlives\t2\n")
        return str(tmp_path / name / "{f}")

    first = ("a", run("a", {("robust", "0"): ("lives", 1.0), ("robust", "1"): ("astray", 5.0)}))
    seeds = ("b", run("b1", {("robust", "0"): ("stuck", 2.0), ("robust", "1"): ("lives", 6.0)}) + ","
             + run("b2", {("robust", "0"): ("stuck", 4.0), ("robust", "1"): ("astray", 9.0)}))
    done, counts, against = deaths_compare.compare([first, seeds], ["1"])
    assert counts["b", "robust"] == {"stuck": 2, "astray": 1} and against["b", "robust"] is None
    mean, diff, error = deaths_compare.energy([first, seeds], done)["b", "robust"]
    assert (mean, diff) == (5.25, 2.25) and abs(error - 0.25) < 1e-12


def test_known_splits_each_run_s_arenas_by_whether_its_memory_knew_every_plate_by_their_end(tmp_path):
    from spider import deaths_known

    path = tmp_path / "a" / "1"
    path.mkdir(parents=True)
    (path / "deaths.tsv").write_text("world\tseed\tclass\tlived\n"
                                     "robust\t0\tasleep\t100\nrobust\t1\tasleep\t300\nrobust\t2\tlives\t900\n")
    (path / "plates.tsv").write_text("world\tseed\tplate\tknown_at\tfloor_at\n"
                                     "robust\t0\t0\t50\t40\nrobust\t0\t1\t150\t90\nrobust\t0\t2\tinf\tinf\n"
                                     "robust\t1\t0\t50\t40\nrobust\t1\t1\t250\t90\n"
                                     "robust\t2\t0\t50\t40\nrobust\t2\t1\tinf\t500\n")
    (tmp_path / "a" / "2").mkdir()
    done, out = deaths_known.known([("a", str(tmp_path / "a" / "{f}"))], ["1", "2"])
    knew, missed, held, never = out["a", "robust"]
    assert done == ["1"] and knew == {"asleep": 1} and missed == {"asleep": 1, "lives": 1} and (held, never) == (1, 1)


def test_known_counts_deaths_asleep_away_and_the_plates_each_run_knew_where_the_other_lives(tmp_path):
    from spider import deaths_compare, deaths_known

    def run(name, deaths, known_at):
        path = tmp_path / name / "1"
        path.mkdir(parents=True)
        (path / "deaths.tsv").write_text("world\tseed\tclass\tlived\tslept_plate\tfrontier\n" + "".join(
            f"robust\t{s}\t{c}\t{lived}\t{plate}\t{frontier}\n" for s, (c, lived, plate, frontier) in deaths.items()))
        (path / "plates.tsv").write_text("world\tseed\tplate\tknown_at\tfloor_at\n" + "".join(
            f"robust\t{s}\t{p}\t{t}\tinf\n" for s, times in known_at.items() for p, t in enumerate(times)))
        return name, str(tmp_path / name / "{f}")

    runs = [run("a", {0: ("asleep", 100, 2.0, "inf"), 1: ("asleep", 300, 0.1, 4.0), 2: ("lives", 900, "", "")},
                {0: [50, 150], 1: [50, 250], 2: [50, 60]}),
            run("b", {0: ("lives", 900, "", ""), 1: ("lives", 900, "", ""), 2: ("astray", 200, "", "inf")},
                {0: [20, 80], 1: [400, 500], 2: [50, "inf"]})]
    done, data = deaths_compare.gather(runs, ["1"])
    assert deaths_known.asleep(runs, done, data)["a", "robust"] == [1, 1, 1, 0]
    assert deaths_known.lit_at_wake(runs, done, data)["a", "robust"] is None
    others = deaths_known.by_other(runs, done, data)
    assert others["a", "b", "robust"] == [2, 3, 2, 1, 1, 1] and others["b", "a", "robust"] == [1, 1, 2, 1, 0, 1]


def test_known_sorts_deaths_asleep_by_a_plate_with_a_frontier_left_by_what_was_lit_at_the_last_wake(tmp_path):
    from spider import deaths_compare, deaths_known

    path = tmp_path / "a" / "1"
    path.mkdir(parents=True)
    # Seed 0 woke at 100 s with plate 1 lit, known only at 150 s, and knew 3 plates by its death; seed 1 knew lit
    # plate 0; seed 2 saw none lit; seed 3 had no frontier left, seed 4 lay away from a plate, seed 5 lives.
    (path / "deaths.tsv").write_text("world\tseed\tclass\tlived\tslept_plate\tfrontier\twake\tlit\n" + "".join(
        f"robust\t{s}\t{c}\t300\t{plate}\t{frontier}\t100\t{lit}\n" for s, (c, plate, frontier, lit) in enumerate(
            [("asleep", 0.1, 2.0, "1"), ("asleep", 0.1, 1.0, "0,1"), ("asleep", 0.2, 3.0, "-"),
             ("asleep", 0.1, "inf", "1"), ("asleep", 2.0, 1.0, "1"), ("lives", "", "", "")])))
    (path / "plates.tsv").write_text("world\tseed\tplate\tknown_at\tfloor_at\n" + "".join(
        f"robust\t{s}\t{p}\t{t}\tinf\n" for s in range(6) for p, t in enumerate([50, 150, 60, "inf"])))
    runs = [("a", str(tmp_path / "a" / "{f}"))]
    done, data = deaths_compare.gather(runs, ["1"])
    assert deaths_known.lit_at_wake(runs, done, data)["a", "robust"] == [1, 1, 1, {3: 1}]


def test_the_mat_s_unknown_properties_come_from_spider_mat(tmp_path):
    # Experiment 244: SPIDER_MAT puts the mat's pad, reliability, flicker (and miss) in place of the brain's world's.
    # The brain's own values (pad 0.15, reliability 1, no flicker, miss 0.1) give its lives to the bit; a mat whose
    # contact always flickers gives no meal.
    def tsv(name, mat):
        env = dict(os.environ, PYTHONPATH=str(ROOT), SPIDER_FLAT="worlds/flat.json", **({"SPIDER_MAT": mat} if mat else {}))
        done = subprocess.run([sys.executable, "-m", "spider.deaths", str(tmp_path / name),
                               "tests/brains/flat-reflex/champion.npz", "--seconds", "300", "--life", "100",
                               "--episodes", "2", "--threads", "1"], cwd=ROOT, env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
        return list(csv.DictReader((tmp_path / name / "deaths.tsv").open(), delimiter="\t"))

    plain = tsv("plain", None)
    assert sum(float(row["meals"]) for row in plain) > 0
    assert tsv("same", "0.15,1,0,0.1") == plain
    assert sum(float(row["meals"]) for row in tsv("flicker", "0.15,1,1")) == 0
