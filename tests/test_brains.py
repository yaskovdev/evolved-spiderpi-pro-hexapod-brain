"""Pins the brains' behaviour and catches what breaks it: python -m pytest tests (a few minutes). Each run is in a
process of its own (tests/run_brain.py): the map's size is fixed when spider is imported. A pinned number that changes
means the behaviour changed: if that was meant, pin the new number in the same commit; if not (a bug, a stale numba
cache on one machine), find why before running experiments."""
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FLAT = "tests/brains/flat-reflex/champion.npz"
SQUARE = "tests/brains/square-reflex/champion.npz"


def run(flat, **job):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    env.pop("SPIDER_FLAT", None)
    if flat:
        env["SPIDER_FLAT"] = flat
    done = subprocess.run([sys.executable, "tests/run_brain.py", json.dumps(job)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_flat_reflex_is_pinned():
    # exp73 seed 1 in the home flat.
    fitness = run("worlds/flat.json", what="fitness", brain=FLAT, seconds=900, seeds=[2000000, 2000001])
    assert fitness == pytest.approx(FLAT_PIN, abs=1e-6)


def test_oracle_seen_is_pinned():
    fitness = run("worlds/flat.json", what="fitness", brain="oracle-seen", world=FLAT, seconds=600, seeds=[2000001])
    assert fitness == pytest.approx(ORACLE_PIN, abs=1e-6)


@pytest.mark.parametrize("brain, settings", [
    ("oracle", {}), ("oracle-sonar", {}), ("oracle-camera", {}), ("oracle-sonar-explorer", {}),
    ("oracle-sonar-settled", {}), ("oracle-sonar-map", {"sonar_cone": True}),
    (FLAT, {"occlude": True}), (FLAT, {"occlude": True, "camera_walls": True}), (FLAT, {"sonar_cone": True}),
    (FLAT, {"frontier_reach": True, "frontier_turn": 1.0})])
def test_runs(brain, settings):
    # One arena: the sensors' noise depends on the batch, and alone on this one the oracles start knowing no wall.
    fitness = run("worlds/flat.json", what="fitness", brain=brain, world=FLAT, seconds=120, seeds=[2000001],
                  set=settings)
    assert all(math.isfinite(f) for f in fitness)


@pytest.mark.parametrize("brain, settings", [("oracle-camera", {}), (FLAT, {"occlude": True, "camera_walls": True})])
def test_camera_near_limit_only_with_camera_near(brain, settings):
    # The near limit once cut the camera's near walls out of the map with --camera-near or without it (wiki experiment
    # 78): both maps were the same.
    far, near = (run("worlds/flat.json", what="knows", brain=brain, world=FLAT, seconds=120, seeds=[2000001],
                     set=dict(settings, camera_near=camera_near)) for camera_near in (False, True))
    assert far != near


def test_measured_camera_lasts_with_the_place():
    # camera_measured (wiki experiment 128): a look's error stays with the place it meets, and only a far wall can go
    # unseen, then at every look from there.
    from spider.forage2d import MEASURED_FRAME, MEASURED_SURE, WALL_REACH, CameraErrors
    n = 400
    camera = CameraErrors(list(range(n)), np.full(n, 5.0))
    rng = np.random.default_rng(0)
    here, there = rng.uniform(-4, 4, (2, n, 2))
    wall = np.full(n, 1.0)
    look, again, elsewhere = (camera.read(wall, points, rng) - 1 for points in (here, here, there))
    assert np.std(again - look) < 2 * MEASURED_FRAME < np.std(elsewhere - look) / 2
    closer, farther = np.full(n, MEASURED_SURE - 0.01), np.full(n, MEASURED_SURE + 0.01)
    assert not np.any(camera.read(closer, here, rng) == WALL_REACH)
    missed = camera.read(farther, here, rng) == WALL_REACH
    assert 0.3 < np.mean(missed) < 0.7
    assert np.array_equal(missed, camera.read(farther, here, rng) == WALL_REACH)


def test_measured_camera_reaches_the_map():
    plain, measured = (run("worlds/flat.json", what="knows", brain=FLAT, world=FLAT, seconds=120, seeds=[2000001],
                           set={"occlude": True, "camera_walls": True, "camera_measured": on}) for on in (False, True))
    assert plain != measured


@pytest.mark.parametrize("occlude", [False, True])
def test_fast_reflex_matches_torch(occlude):
    fast, torch = run(None, what="parity", brain=SQUARE, seconds=300, seeds=list(range(2000000, 2000004)),
                      set={"occlude": occlude})
    assert fast == pytest.approx(torch, abs=0.01)


def test_map_follows_path():
    # A map built for another size (a stale numba cache) puts its free cells metres off the path.
    assert run("worlds/flat.json", what="map", brain=FLAT, seconds=60, seeds=[2000003]) < 2.0


def test_film_shows_the_arena_as_score_ran_it(tmp_path):
    # Alone an arena draws other noise than in score's batch: film ran it alone and showed another episode than the
    # one scored (exp101's death in flat 5's 2000004 lived 77 s longer in the film). Its trace is that episode too.
    env = dict(os.environ, PYTHONPATH=str(ROOT), SPIDER_FLAT="worlds/flat.json")
    args = ["--seconds", "120", "--fitness", "energy", "--episodes", "3"]
    each, trace, maps = tmp_path / "each.tsv", tmp_path / "trace.csv", tmp_path / "maps.npz"
    for command in (["score", FLAT, *args, "--threads", "1", "--each", str(each)],
                    ["film", FLAT, "2000001", str(tmp_path / "film.gif"), *args, "--every", "30", "--trace",
                     str(trace), "--maps", str(maps), "--map-at", "1.2", "60"]):
        done = subprocess.run([sys.executable, "-m", "spider.planner2d", *command], cwd=ROOT, env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
    lines = [line.split("\t") for line in each.read_text().splitlines()]
    row = dict(zip(lines[0], next(line for line in lines if line[:2] == ["robust", "2000001"])))
    assert f"score {row['fitness']}," in done.stdout
    steps = list(csv.DictReader(trace.open()))
    assert len(steps) == 120
    assert sum(int(step["meals"]) for step in steps) == float(row["meals"])
    assert sum(int(step["blows"]) for step in steps) == float(row["blows"])
    assert float(steps[-1]["battery"]) == pytest.approx(float(row["end"]), abs=1e-4)
    assert float(steps[-1]["offspring"]) == pytest.approx(float(row["offspring"]), abs=1e-4)
    # What its way went for (issue 55): the frontier, then the plate it found, where it ends.
    aims = [step["aim"] for step in steps]
    assert aims[0] == "frontier" and aims[-1] == "plate" and set(aims) <= {"none", "plate", "dark", "frontier"}
    end = steps[-1]
    assert math.dist((float(end["x"]), float(end["y"])), (float(end["aim_x"]), float(end["aim_y"]))) < 0.2
    # The brain's command (experiment 154): it walked there, and lying it commands nothing.
    assert max(float(step["forward"]) for step in steps) > 0
    assert all(float(step[c]) == 0 for step in steps if step["asleep"] == "1" for c in ("turn", "forward", "side"))
    # The gains it learns on the model's move, by which --walk-gain prices its walks (experiment 186): none before it
    # has moved, then on the way to its body's own (the robust world's turn gain here).
    from spider import world2d
    body_turn = world2d.robust_sensor([2000001])[0][5]
    assert all(float(steps[0][c]) == 1 for c in ("gain_forward", "gain_left", "gain_turn"))
    assert float(steps[-1]["gain_turn"]) < 1 - (1 - body_turn) / 3 < 1
    # What its memory held: no plate at the start; at the end the plate it lies at, held lit, no relight to wait for.
    assert set(steps[0]["held"]) == {"."} and steps[0]["lit_near"] == steps[0]["relight"] == ""
    assert "L" in end["held"] and float(end["lit_near"]) < 0.2 and end["relight"] == "0"
    # Its memory at the decisions nearest the seconds asked for (--maps, experiment 190): the map grows as it walks,
    # and it faces no walls' sides without --frontier-face or --glance.
    from spider.planner2d import OBSTACLE
    held = np.load(maps)
    grid = round(2 * float(held["extent"]) / float(held["cell"]))
    assert list(held["t"]) == pytest.approx([1.0, 60.0])
    assert held["grid"].shape == held["looked"].shape == (2, grid, grid) and held["faced"].shape == (2, grid, 0)
    assert 0 < (held["grid"][0] > OBSTACLE).sum() < (held["grid"][1] > OBSTACLE).sum()
    assert 0 < (held["looked"][0] != 0).sum() < (held["looked"][1] != 0).sum()
    # Its figures (spider.trace_plot), the map with the meals at the arena's plates.
    for command in (["panels", str(tmp_path / "panels.png"), str(trace), "--seconds", "120"],
                    ["map", str(tmp_path / "map.png"), "worlds/flat.json", "2000001", str(trace)]):
        done = subprocess.run([sys.executable, "-m", "spider.trace_plot", *command], cwd=ROOT, env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0 and "warning" not in done.stderr, done.stderr[-3000:]
    awake = sum(step["aim"] == "frontier" and step["asleep"] == "0" for step in steps)
    assert f"trace: {awake} decisions awake went for the frontier" in done.stdout
    done = subprocess.run([sys.executable, "-m", "spider.trace_plot", "aims", "worlds/flat.json", "2000001",
                           str(trace)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    assert f", frontier {awake}, " in done.stdout and f"each: [{awake}]" in done.stdout
    # Recorded only from a set time (issue 72): the same episode, its trace the tail of the whole one.
    late = tmp_path / "late.csv"
    done = subprocess.run([sys.executable, "-m", "spider.planner2d", "film", FLAT, "2000001",
                           str(tmp_path / "late.gif"), *args, "--every", "30", "--trace", str(late)], cwd=ROOT,
                          env=dict(env, SPIDER_RECORD_FROM="60.4"), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    assert f"score {row['fitness']}," in done.stdout
    assert list(csv.DictReader(late.open())) == steps[60:]


def test_film_counts_the_blows_as_score_does():
    # The film counted every touch as a blow, also those slower than forage2d.HIT_SPEED (drift), which score does not:
    # exp102's film showed a blow where score had none.
    episodes = run("worlds/train/5.json", what="blows", brain=FLAT, seconds=600, robust=True, seeds=[2000000, 2000001])
    assert sum(slow for *_, slow in episodes) > 0
    for film, score, film_weight, score_weight, _ in episodes:
        assert film == score
        assert film_weight == pytest.approx(score_weight, abs=1e-12)


@pytest.mark.parametrize("by_hand", [None, "/tmp/numba-by-hand"])
def test_a_run_started_from_spider_keeps_its_own_numba_cache(by_hand):
    # A process that has imported spider (pytest, for tests/test_forage2d.py) passed its cache dir on to the runs it
    # started, in the flats too: they read the square arenas' cache and crashed. A dir set by hand is kept.
    code = ("import os, subprocess, sys, spider; print(os.environ['NUMBA_CACHE_DIR']); sys.stdout.flush(); "
            "subprocess.run([sys.executable, '-c', 'import os, spider; print(os.environ[\"NUMBA_CACHE_DIR\"])'], "
            "env=dict(os.environ, SPIDER_FLAT='worlds/flat.json'))")
    env = {key: value for key, value in os.environ.items()
           if key not in ("SPIDER_FLAT", "SPIDER_EXTENT", "NUMBA_CACHE_DIR", "NUMBA_CACHE_DIR_SET_BY_SPIDER")}
    env.update(PYTHONPATH=str(ROOT), **({"NUMBA_CACHE_DIR": by_hand} if by_hand else {}))
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    square, flat = done.stdout.split()
    if by_hand:
        assert square == flat == by_hand
    else:
        assert "numba-2.8-" in square and "numba-flat-" in flat



def test_numba_imported_before_spider_still_caches_apart():
    # A script that imported numba before spider cached spider's functions in numba's default dir, shared by every map
    # size: a run in a flat then read the square arenas' compiled map and went through walls.
    code = ("import numba, os, spider; from spider import fast_reflex; "
            "print(os.environ['NUMBA_CACHE_DIR']); print(fast_reflex.blocked._cache._cache_path)")
    env = {key: value for key, value in os.environ.items()
           if key not in ("SPIDER_FLAT", "SPIDER_EXTENT", "NUMBA_CACHE_DIR", "NUMBA_CACHE_DIR_SET_BY_SPIDER")}
    env.update(PYTHONPATH=str(ROOT), SPIDER_FLAT="worlds/flat.json")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    own, used = done.stdout.split()
    assert "numba-flat-" in own and used.startswith(own)


def test_profiled_return_uses_the_recorded_map_after_a_square_run(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SPIDER_", "NUMBA_CACHE_DIR"))}
    env["PYTHONPATH"] = str(ROOT)
    settings = dict(env=dict(SPIDER_EXTENT="15.2", SPIDER_MATS="1", SPIDER_WALL_SECTOR="9"),
                    flags="--model gaits/self-model1.npz --device cpu")
    for i in range(1, 7):
        folder = tmp_path / f"a{i}"
        folder.mkdir()
        (folder / "settings.json").write_text(json.dumps(settings))
    probe = ("from spider import memory_map as m; "
             "assert m.cell(0., 0.) == m.cell.py_func(0., 0.), (m.cell(0., 0.), m.cell.py_func(0., 0.))")
    profiled = ("import spider.profile, sys; from pathlib import Path; from robot import leg_trial; "
                "leg_trial.controller(Path(sys.argv[1])); ")
    for code in (probe, profiled + probe):
        done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=ROOT, env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]


def test_the_numba_cache_is_kept_while_only_modules_numba_cannot_read_change(tmp_path):
    # The cache was keyed on every module, so a change to a tool (deaths, distil) compiled everything anew: 172 of a
    # deaths run's 1360 s. numba reads only the modules that define its functions and those they import.
    import spider
    files = {"__init__.py": "",
             "step.py": "from numba import njit\nfrom spider.walls import W\n\n\n@njit(cache=True)\ndef f(x):\n"
                        "    from . import late\n    return x + W\n",
             "walls.py": "import spider.floor\nW = 1\n",
             "floor.py": "import spider\nF = spider.door.D\n",
             "door.py": "from .shelf import S\nD = 2\n",
             "shelf.py": "from spider import (\n    rug,\n)\nS = 3\n",
             "rug.py": "",
             "late.py": "",
             "tool.py": "from spider import step\n"}
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    key = spider.numba_key(str(tmp_path))
    (tmp_path / "tool.py").write_text("from spider import step, walls\n")
    assert spider.numba_key(str(tmp_path)) == key
    for name in set(files) - {"tool.py"}:
        (tmp_path / name).write_text(files[name] + "# changed\n")
        assert spider.numba_key(str(tmp_path)) != key, name
        (tmp_path / name).write_text(files[name])
    assert spider.numba_key(str(tmp_path)) == key


def test_a_launch_records_no_numba_cache_dir(tmp_path):
    # launches.txt took spider's mark of its cache dir for a world setting. A command copied from it set the mark by
    # hand, so a run of another version fell back to numba's default cache, which every map size shares.
    import spider  # noqa: F401 (marks its cache dir in the environment)
    from spider import provenance
    provenance.record(tmp_path)
    assert "NUMBA" not in (tmp_path / "launches.txt").read_text()


@pytest.mark.parametrize("brain", [FLAT, "oracle-seen"])
def test_knows_every_charger_from_the_start(brain):
    # --know-chargers 1 (experiment 90): from its first decision, every plate where it is.
    known, off = run("worlds/flat.json", what="remembers", brain=brain, world=FLAT, seconds=5, seeds=[2000001],
                     set={"know_chargers": 1.0})
    assert known == 4 and off < 1e-9


def test_harvester_waits_for_its_dark_charger():
    # Issue 46: its only charger emptied, a harvesting resident sleeps on it till it lights up again; it used to explore
    # till its battery was empty (at about 250 s here).
    stats = run("worlds/flat.json", what="stats", brain="oracle-seen", world=FLAT, seconds=400,
                seeds=[2000001, 2000002],
                set={"fitness": "energy", "refill": [1200, 2400], "know_chargers": 1.0, "foods": 1, "life": 300})
    assert stats["darks"] == [1.0, 1.0] and stats["sleeps"] == [1.0, 1.0]
    assert [a + b for a, b in zip(stats["awake"], stats["asleep"])] == pytest.approx([400.0, 400.0])


def test_chargers_energy_adds_up():
    # What a charger held at the start and its refill went to the robot (taken), was lost while it was full (wasted)
    # or is still in it (left). Refilling in 10 s, the one charger here is full nearly all the time, also before the
    # robot first gets to it.
    from spider.forage2d import STOCKED
    seconds, refill, reserve = 400, 10, 0.5
    stats = run("worlds/flat.json", what="stats", brain="oracle-seen", world=FLAT, seconds=seconds,
                seeds=[2000001, 2000002],
                set={"fitness": "energy", "reserve": reserve, "refill": [refill, refill], "know_chargers": 1.0,
                     "foods": 1, "life": 300})
    for taken, wasted, before, left in zip(stats["taken"], stats["wasted"], stats["wasted_before"], stats["left"]):
        start = taken + wasted + left - reserve / refill * seconds
        assert reserve * STOCKED[0] - 1e-6 <= start <= reserve * STOCKED[1] + 1e-6
        assert 0 < before < wasted and taken > 0


def test_oracle_holds_its_spot_where_it_counts_as_on_the_plate():
    # Experiment 94: a post by the plate pushed the oracle's spot out to ON of the pad's radius; held within HOLD of
    # it, but beyond ON, it stood awake by its lit plate till its battery ran out.
    from spider.oracle import CLEAR, HOLD, ON, Oracle
    pad = 0.15
    spot, clear = Oracle.spot(5.0, np.array([[CLEAR + 0.05, 0.0]]), np.array([0.1]), np.zeros(2), pad)
    assert clear and np.hypot(*spot) + HOLD * pad <= ON * pad


FLAT_PIN = [12.866666666668449, 10.07825486377665]
ORACLE_PIN = [9.016666666667573]


@pytest.mark.parametrize("case, sleep", [
    # Awake on its plate, facing the tag: it lies down.
    ({8: 1.0, 9: 0.05 / 4, 11: 1.0}, 1.0),
    # Asleep on its plate and charging: it sleeps on.
    ({8: 1.0, 9: 0.02 / 4, 11: 1.0, 29: 1.0, 30: 1.0}, 1.0),
    # Asleep, not charging, no plate held lit (all found dark): it waits.
    ({29: 1.0}, 1.0),
    # Asleep, not charging, a plate held lit 2 m away: it gets up.
    ({8: 1.0, 9: 2.0 / 4, 11: 1.0, 29: 1.0}, -1.0)])
def test_digest_teacher_harvests(case, sleep):
    # Issue 42: the teacher reads only the network's inputs (exp90's layout: the way at 21, the sleep at 29).
    from spider.fast_reflex import teach, tutor_state
    x, out, state = np.zeros(31), np.zeros(4), tutor_state(1)[0]
    for i, value in case.items():
        x[i] = value
    state[0], state[2] = 10.0, 1.0
    teach(x, 21, 29, state, out)
    assert out[3] == sleep


def test_digest_teacher_lies_down_only_within_lie_within_of_the_plate():
    # Experiment 248: awake, facing a plate held lit 5 cm ahead, the teacher lies down at the default ON_PLATE (0.1)
    # but steps on with --teach-lie-within 0.02.
    from spider.fast_reflex import teach, tutor_state
    for within, sleep in ((None, 1.0), (0.02, -1.0)):
        x, out, state = np.zeros(31), np.zeros(4), tutor_state(1, lie_within=within)[0]
        x[8], x[9], x[11] = 1.0, 0.05 / 4, 1.0
        teach(x, 21, 29, state, out)
        assert out[3] == sleep


def test_digest_teacher_waits_on_its_plate_for_it_to_relight():
    # Experiment 120: with --teach-wait, asleep on a plate that has charged it, the teacher gets up for a plate lit
    # elsewhere only as the charge stops; after that it waits there for its own plate to relight, unless hungry.
    from spider.fast_reflex import teach, tutor_state

    def sleeps(wait, battery, lit):
        # Lying on its plate, charging, then not; lit: whether a plate 2 m away is held lit as the charge stops (else
        # only at the next decision).
        state, out = tutor_state(1, wait=wait)[0], np.zeros(4)
        state[0] = 10.0
        for food, charging in ((lit, 1.0), (lit, 0.0), (1.0, 0.0)):
            x = np.zeros(31)
            x[2], x[8], x[9], x[11], x[29], x[30] = battery, food, food * 2.0 / 4, food, 1.0, charging
            teach(x, 21, 29, state, out)
            if out[3] < 0:
                break
        return out[3] > 0

    assert not sleeps(None, 0.9, 0.0)
    assert sleeps(0.3, 0.9, 0.0)
    assert not sleeps(0.3, 0.2, 0.0)
    assert not sleeps(0.3, 0.9, 1.0)


def test_digest_teacher_sets_out_sooner_for_a_plate_far_along_its_way():
    # Experiment 183: with --teach-wait-far B, lying on its plate after a charge, the teacher waits for it to relight
    # only above B when the plate held lit lies 4 m or farther along its way (the way's length sensed at its cap, though
    # the plate be nearer crow-flies), so that it sets out with the battery the long walk needs; a plate nearer along
    # the way keeps --teach-wait's battery.
    from spider.fast_reflex import teach, tutor_state

    def sleeps(far, battery, way):
        # Lying on its plate, charging, then not; a plate 3 m away crow-flies and WAY metres along the way held lit
        # from the decision after the charge stops.
        state, out = tutor_state(1, wait=0.3, wait_far=far)[0], np.zeros(4)
        state[0] = 10.0
        for food, charging in ((0.0, 1.0), (0.0, 0.0), (1.0, 0.0)):
            x = np.zeros(31)
            x[2], x[8], x[9], x[11], x[29], x[30] = battery, food, food * 3.0 / 4, food, 1.0, charging
            x[22], x[23] = food, food * min(way, 4.0) / 4
            teach(x, 21, 29, state, out)
            if out[3] < 0:
                break
        return out[3] > 0

    assert sleeps(None, 0.4, 5.0)
    assert not sleeps(0.5, 0.4, 5.0)
    assert sleeps(0.5, 0.4, 3.0)
    assert sleeps(0.5, 0.6, 5.0)
    assert not sleeps(0.5, 0.2, 3.0)


def test_digest_teacher_holds_its_call_to_get_up_as_a_charge_stops():
    # Experiment 131: with --teach-hold-rise K the waiting teacher's call to get up for a plate lit elsewhere, made as a
    # charge stops, holds for K decisions more while the robot still lies (getting up, or a pupil that lay on past the
    # stop); without it, it waits from the next decision. A call to lie on as the charge stops is not held.
    from spider.fast_reflex import teach, tutor_state

    def calls(hold, lit, charging):
        # Lying on its plate; lit: whether a plate 2 m away is held lit, each decision.
        state, out, said = tutor_state(1, wait=0.3, hold=hold)[0], np.zeros(4), []
        state[0] = 10.0
        for food, charge in zip(lit, charging):
            x = np.zeros(31)
            x[2], x[8], x[9], x[11], x[29], x[30] = 0.9, food, food * 2.0 / 4, food, 1.0, charge
            teach(x, 21, 29, state, out)
            said.append(int(out[3]))
        return said

    charging = [1, 0, 0, 0, 0, 1, 1, 0, 0]
    assert calls(0, [1] * 9, charging) == [1, -1, 1, 1, 1, 1, 1, -1, 1]
    assert calls(2, [1] * 9, charging) == [1, -1, -1, -1, 1, 1, 1, -1, -1]
    assert calls(2, [1, 0, 1], [1, 0, 0]) == calls(0, [1, 0, 1], [1, 0, 0]) == [1, 1, 1]


def test_digest_teacher_stays_on_its_plate_rather_than_set_out_far_on_a_low_battery():
    # Experiment 143: with --teach-stay B, lying on a dark plate, the teacher gets up for a plate held lit at the
    # distance sense's cap (4 m or farther) only with its battery at B or more; a nearer plate still gets it up, and so
    # does a far one if it has not lain on a plate.
    from spider.fast_reflex import teach, tutor_state

    def gets_up(stay, battery, far, on_plate=True):
        # Asleep: its own plate under it (hungry, the senses show it dark), then a plate held lit 5 m or 2 m away.
        state, out = tutor_state(1, wait=0.3, stay=stay)[0], np.zeros(4)
        state[0], state[2] = 10.0, 1.0
        for food, dist in ((float(on_plate), 0.02), (1.0, 5.0 if far else 2.0)):
            x = np.zeros(31)
            x[2], x[8], x[9], x[11], x[29] = battery, food, food * min(dist, 4.0) / 4, food, 1.0
            teach(x, 21, 29, state, out)
        return out[3] < 0

    assert gets_up(None, 0.2, True)
    assert not gets_up(0.3, 0.2, True)
    assert gets_up(0.3, 0.4, True)
    assert gets_up(0.3, 0.2, False)
    assert gets_up(0.3, 0.2, True, on_plate=False)


def test_digest_teacher_explores_fed_until_it_knows_more_plates():
    # Experiment 120: X0U3 explores at any battery till it knows three plates; with --teach-explore-fed 0.8 and
    # --teach-explore-fed-until 4 it also explores while its battery is above 0.8 and it knows fewer than four.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import teach

    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.teach_explore, args.teach_explore_until = hidden, 0.0, 3.0
    args.teach_explore_fed, args.teach_explore_fed_until, args.teach_wait, args.teach_stay = 0.8, 4.0, 0.3, 0.25
    args.teach_wait_far = 0.45
    teacher = planner2d.reflex_of(model, params, 1, args, teach=True)
    assert teacher.tutor[0, 3:9].tolist() == [0.0, 0.0, 3.0, 0.8, 4.0, 0.3]
    assert teacher.tutor[0, 13] == 0.25 and teacher.tutor[0, 16] == 0.45

    def walks(fed, battery, known):
        # Awake, no plate held lit, a frontier straight ahead (the way at 21), having known a plate.
        state, out = teacher.tutor[0].copy(), np.zeros(4)
        if fed is None:
            state[6] = 2.0
        state[2], state[4] = 1.0, known
        x = np.zeros(31)
        x[1], x[2], x[17], x[21], x[22] = 1.0, battery, 1.0, 0.0, 1.0
        teach(x, 21, 29, state, out)
        return out[3] < 0 and out[1] > 0

    assert walks(None, 0.1, 2) and not walks(None, 0.9, 3)
    assert walks(0.8, 0.9, 3) and not walks(0.8, 0.7, 3) and not walks(0.8, 0.9, 4)


def test_known_walls_take_every_cell_a_post_overlaps():
    # --know-walls: a post a little wider than a cell, at a cell's centre, overlaps that cell and its four side
    # neighbours (0.01 m into each), not the diagonal ones (their corners 0.071 m away); a post of radius 0 is none.
    from spider.fast_reflex import CELL, EXTENT, GRID, LIMIT, know_walls
    g = np.zeros((1, GRID * GRID))
    i, j = GRID // 2, GRID // 3
    centres = np.array([[[-EXTENT + (i + 0.5) * CELL, -EXTENT + (j + 0.5) * CELL], [0.0, 0.0]]])
    know_walls(g, centres, np.array([[0.06, 0.0]]))
    side = ((i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
    assert sorted(np.flatnonzero(g)) == sorted(a * GRID + b for a, b in side)
    assert np.all(g[g > 0] == LIMIT)


def test_know_walls_fills_the_map():
    # A minute's sonar takes a few dozen cells; the home flat's walls take well over a thousand.
    plain, known = (run("worlds/flat.json", what="knows", brain=FLAT, seconds=60, seeds=[2000001],
                        set={"know_walls": walls})[0] for walls in (False, True))
    assert plain < 100 and known > 1000


def test_clean_map_holds_no_false_wall():
    # Issue 48: the map puts walls 0.1-0.3 m out into the floor (the sonar's side rays, the surprise), which can close
    # a doorway. --clean-map, a diagnostic of what they cost, holds no cell off a true surface as a wall.
    plain, clean = (run("worlds/flat.json", what="knows", brain=FLAT, seconds=120, seeds=[2000002],
                        set={"clean_map": c}) for c in (False, True))
    assert plain[2] > 5 and clean[2] == 0 and clean[0] > 0


def test_sonar_cone_spreads_an_echo_over_its_arc():
    # Issue 48: the echo may come from anywhere across the sonar's cone (a door jamb on a side ray), so the map puts
    # it on the arc at its range, split, not on the centre line, where it closed doorways; the cone's inside is free.
    from spider.fast_reflex import CELL, CONE, CONE_CELLS, EXTENT, FREE, GRID, OCCUPIED, cone
    from spider.planner2d import OBSTACLE
    g = np.zeros(GRID * GRID)
    touched = np.empty(CONE_CELLS, np.int64)
    o = CELL / 2
    count = cone(g, o, o, 1.0, 0.0, 2.0, touched, 0)
    i, j = np.divmod(np.arange(GRID * GRID), GRID)
    x, y = -EXTENT + (i + 0.5) * CELL - o, -EXTENT + (j + 0.5) * CELL - o
    arc = g > 0
    assert sorted(touched[:count]) == sorted(np.flatnonzero(g))
    assert g[arc].sum() == pytest.approx(OCCUPIED) and g.max() < OBSTACLE
    assert np.all(np.abs(np.hypot(x[arc], y[arc]) - 2.0) <= CELL / 2 + 1e-9)
    assert np.abs(y[arc]).max() > 2.0 * math.tan(CONE) - CELL
    assert np.all(g[(x > 0.0) & (x < 2.0 - 1.5 * CELL) & (np.abs(y) < 1e-9)] == FREE)


def test_wall_cost_sends_the_way_round_a_known_wall():
    # Issue 49: a step into a wall cost as much as a step near one, so a narrow doorway (near a wall all through) cost
    # almost as much as the wall itself, and the way crossed the wall rather than go round, 4 m along it, through the
    # doorway. With a wall cost it goes round.
    from spider.fast_reflex import CELL, EXTENT, GRID, INFLATE, LIMIT, path
    g = np.zeros(GRID * GRID)
    c = GRID // 2
    g[c * GRID:(c + 1) * GRID] = LIMIT
    g[c * GRID + 43] = 0.0
    at = lambda i: -EXTENT + (i + 0.5) * CELL
    px, py, tx, ty = at(c - 10), at(3), at(c + 10), at(3)
    length, _, crossed = path(g, px, py, tx, ty, 0.0, INFLATE)
    assert crossed == 1 and length == pytest.approx(2.0)
    length, direction, crossed = path(g, px, py, tx, ty, 200.0, INFLATE)
    assert crossed == 0 and length > 8.0 and direction > 0.5


def test_way_margin_keeps_the_way_off_a_mapped_wall():
    # Exp100: the way held only the cells within 0.2 m of a mapped wall's as near it, less than the body's radius
    # (0.28 m), and led the robot along walls close enough to rub them. Along a wall 0.3 m off its cells the way runs
    # straight; with --way-margin 3 it first steps away from the wall.
    from spider.fast_reflex import CELL, EXTENT, GRID, INFLATE, LIMIT, path
    g = np.zeros(GRID * GRID)
    c = GRID // 2
    g[c * GRID:(c + 1) * GRID] = LIMIT
    at = lambda i: -EXTENT + (i + 0.5) * CELL
    px, py, tx, ty = at(c - 3), at(c - 10), at(c - 3), at(c + 10)
    length, direction, _ = path(g, px, py, tx, ty, 0.0, INFLATE)
    assert length == pytest.approx(2.0) and direction == pytest.approx(math.pi / 2)
    length, direction, _ = path(g, px, py, tx, ty, 0.0, 3)
    assert length > 2.0 and direction > math.pi / 2 + 0.3


def test_way_sight_heads_straight_from_beside_a_leg():
    # Exp265: with a margin as wide as the body no line from beside a chair's leg is clear of the cells near it, so
    # the way's first steps went to the next grid cell, an eighth of a turn off, and the robot zigzagged. By the way's
    # own prices (sight) the straight line costs what the way does and it heads within 10° of the goal.
    from spider.fast_reflex import GRID, LIMIT, cell, path
    g = np.full(GRID * GRID, -1.0)
    g[cell(0.0, 0.3)[0]] = LIMIT
    px, py, tx, ty = 0.0, 0.0, 2.0, -1.0
    straight = math.atan2(ty - py, tx - px)
    length, grid, _ = path(g, px, py, tx, ty, 0.0, 3, 1.0, False)
    assert grid == pytest.approx(-math.pi / 4)
    same, sight, _ = path(g, px, py, tx, ty, 0.0, 3, 1.0, True)
    assert same == length and abs(sight - straight) < math.radians(10)


def test_unknown_cost_keeps_the_way_on_the_known_floor():
    # Exp103: the way priced an unseen cell as known floor, so with a doorway's cells near a stray echo it went round
    # through the unseen, where walls not yet mapped stood. A wall across the straight line, known floor round its
    # longer end, unseen round its shorter: as a free step the unseen gives the shorter way; at 3 the known floor.
    from spider.fast_reflex import CELL, EXTENT, GRID, INFLATE, LIMIT, path
    c = GRID // 2
    g = np.zeros((GRID, GRID))
    g[c:, :] = -1.0
    g[c - 2:c + 7, c] = LIMIT
    g = g.ravel()
    at = lambda i: -EXTENT + (i + 0.5) * CELL
    px, py, tx, ty = at(c), at(c - 10), at(c), at(c + 10)
    short, direction, _ = path(g, px, py, tx, ty, 0.0, INFLATE)
    assert math.cos(direction) < 0
    long, direction, _ = path(g, px, py, tx, ty, 0.0, INFLATE, 3.0)
    assert math.cos(direction) > 0 and long > short


def test_frontier_reach_finds_the_unlooked_floor_it_can_walk_to():
    # Issue 55: the frontier was the nearest unlooked block as the crow flies, so it lay behind a mapped wall (or
    # outside the flat) half the explorer's time. Everything looked on the robot's side of a wall across the map but a
    # pocket 2.2 m back, nothing beyond the wall, 1 m ahead: reach takes the pocket; through a wide door, the far side;
    # with the pocket looked too and no door, nothing.
    from spider.fast_reflex import BLOCK, BLOCKS, CELL, EXTENT, GRID, INFLATE, LIMIT, reach
    c = GRID // 2
    at = lambda i: -EXTENT + (i + 0.5) * CELL

    def frontier(door, pocket):
        g = np.full((GRID, GRID), -1.0)
        g[c + 6, :] = LIMIT
        if door:
            g[c + 6, c - 5:c + 6] = -1.0
        looked = np.zeros((GRID, GRID))
        looked[:c + 7, :] = 1.0
        if pocket:
            looked[:8, :] = 0.0
        counts = looked.reshape(BLOCKS, BLOCK, BLOCKS, BLOCK).sum(axis=(1, 3)).ravel()
        found = reach(g.ravel(), looked.ravel(), counts, at(c), at(c), 0.0, 1.0, INFLATE, 1.0)
        return (at(found // GRID), at(found % GRID)) if found >= 0 else None

    assert frontier(door=False, pocket=True)[0] < -2.0
    x, y = frontier(door=True, pocket=True)
    assert x > at(c + 6) and abs(y - at(c)) < 0.5
    assert frontier(door=False, pocket=False) is None


def test_frontier_free_goes_through_no_gap_the_map_has_no_evidence_of():
    # Experiment 136: the frontier along the way led out of the flat through gaps in walls not yet mapped, which the
    # camera's look passes. Everything looked on the robot's side of a wall across the map, nothing beyond, a gap in
    # the wall 1 m ahead: held unknown, the way through it finds the far side, but with free (--frontier-free) it goes
    # on only from the floor the map holds free, so finds nothing; a door the camera saw the free floor through leads
    # through.
    from spider.fast_reflex import BLOCK, BLOCKS, CELL, EXTENT, GRID, INFLATE, LIMIT, reach
    c = GRID // 2
    at = lambda i: -EXTENT + (i + 0.5) * CELL

    def frontier(door, free):
        g = np.zeros((GRID, GRID))
        g[:c + 6, :] = -1.0
        g[c + 6, :] = LIMIT
        g[c + 6, c - 5:c + 6] = -1.0 if door else 0.0
        if door:
            g[c + 7:c + 20, c - 5:c + 6] = -1.0
        looked = np.zeros((GRID, GRID))
        looked[:c + 7, :] = 1.0
        counts = looked.reshape(BLOCKS, BLOCK, BLOCKS, BLOCK).sum(axis=(1, 3)).ravel()
        found = reach(g.ravel(), looked.ravel(), counts, at(c), at(c), 0.0, 1.0, INFLATE, 1.0, free)
        return at(found // GRID) if found >= 0 else None

    assert frontier(door=False, free=False) > at(c + 6)
    assert frontier(door=False, free=True) is None
    assert frontier(door=True, free=True) > at(c + 6)


def test_frontier_fallback_senses_the_frontier_past_floor_not_held_free_once_none_is_found_over_the_free():
    # Experiment 166: a doorway its look had marked looked at but its map not free walled the free floor in, so with
    # --frontier-free its frontier senses went quiet and it lay down for good, a room unexplored (flat 1's 2000153,
    # teacher and pupil). Free floor within 1.2 m, ringed by a band to 1.6 m looked at but unknown, unlooked beyond:
    # with --frontier-free it senses no frontier, with --frontier-fallback too the one past the band.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import BLOCK, BLOCKS, CELL, EXTENT, GRID
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    x = (np.arange(GRID) + 0.5) * CELL - EXTENT
    ring = np.maximum(np.abs(x)[:, None], np.abs(x)[None, :])

    def frontier(fallback):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, reach=True, free=True,
                                      fallback=fallback)
        agent.until[0, 0] = 1e4
        agent.grid[0] = np.where(ring < 1.2, -1.0, 0.0).ravel()
        agent.looked[0] = (ring < 1.6).astype(float).ravel()
        agent.counts[0] = agent.looked[0].reshape(BLOCKS, BLOCK, BLOCKS, BLOCK).sum(axis=(1, 3)).ravel()
        agent({"time": 0.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [0.5], "battery": [0.7], "seen": [False], "bearing": [0.0], "distance": [1.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [[True]],
               "truth": {"dock": np.array([[[-3.0, 0.0]]]), "normals": np.array([[[1.0, 0.0]]])}})
        return float(agent.sensed[0, 17]), float(agent.sensed[0, 18]) * 4

    assert frontier(False)[0] == 0.0
    sensed, far = frontier(True)
    assert sensed == 1.0 and 1.6 <= far < 2.4
    with pytest.raises(ValueError, match="frontier-fallback"):
        planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, reach=True, fallback=True)


def test_frontier_border_senses_a_closed_blocks_unlooked_cells_beside_an_open_block():
    # Issue 58: at a doorway the near side's blocks closed with their cells across it not looked at, so with
    # --frontier-free the way to the open blocks past it had no cell to go through, its frontier senses went quiet and
    # it lay down for good, a room unexplored. Free floor within 1.1 m, all of it looked at, unknown beyond; its edge is
    # the third row of its blocks, so they close with their fourth row not looked at: with --frontier-free it senses no
    # frontier, with --frontier-border too that row.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import BLOCK, BLOCKS, CELL, EXTENT, GRID
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    x = (np.arange(GRID) + 0.5) * CELL - EXTENT
    ring = np.maximum(np.abs(x)[:, None], np.abs(x)[None, :])

    def frontier(border):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, reach=True, free=True,
                                      border=border)
        agent.until[0, 0] = 1e4
        agent.grid[0] = np.where(ring < 1.1, -1.0, 0.0).ravel()
        agent.looked[0] = (ring < 1.1).astype(float).ravel()
        agent.counts[0] = agent.looked[0].reshape(BLOCKS, BLOCK, BLOCKS, BLOCK).sum(axis=(1, 3)).ravel()
        agent({"time": 0.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [0.5], "battery": [0.7], "seen": [False], "bearing": [0.0], "distance": [1.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [[True]],
               "truth": {"dock": np.array([[[-3.0, 0.0]]]), "normals": np.array([[[1.0, 0.0]]])}})
        return float(agent.sensed[0, 17]), float(agent.sensed[0, 18]) * 4

    assert frontier(False)[0] == 0.0
    sensed, far = frontier(True)
    assert sensed == 1.0 and 1.1 <= far < 1.4
    with pytest.raises(ValueError, match="frontier-border"):
        planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, border=True)


def test_frontier_renew_forgets_the_floor_looked_at_while_its_flat_has_plates_it_does_not_know():
    # Experiment 171: a plate whose tag it never read, its floor held looked at, has no frontier leading to it. Free
    # floor within 1.1 m, all of it looked at, unknown beyond (so with --frontier-free no frontier is left), the flat
    # has 2 plates: knowing 1, with half a battery or more, it forgets the floor looked at and senses a frontier near
    # it, at most once a minute, the frontier quiet below half a battery and once it knows both; knowing both it does
    # not forget. Reopened (--frontier-reopen), it forgets only the blocks' counts: the floor looked at stays so, and
    # the cells not looked at in the blocks looked at enough, just past it, are frontier again. With --frontier-renew-
    # way (experiment 175) the renewed frontier is quiet with no plate held lit, and with the known plate held lit it
    # is sensed only while the battery spares the walk to it and on to that plate, as the crow flies, with 0.3 to spare.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import BLOCK, BLOCKS, CELL, EXTENT, GRID, WALK
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    x = (np.arange(GRID) + 0.5) * CELL - EXTENT
    ring = np.maximum(np.abs(x)[:, None], np.abs(x)[None, :])

    def frontier(agent, known, now, battery=0.7, looked=True, until=1e4):
        agent.until[0, :2] = until
        agent.grid[0] = np.where(ring < 1.1, -1.0, 0.0).ravel()
        if looked:
            agent.looked[0] = (ring < 1.1).astype(float).ravel()
            agent.counts[0] = agent.looked[0].reshape(BLOCKS, BLOCK, BLOCKS, BLOCK).sum(axis=(1, 3)).ravel()
        agent.kept[:] = 0.0
        agent({"time": now, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [0.5], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [1.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [known],
               "truth": {"dock": np.array([[[-3.0, 0.0], [3.0, 0.0]]]),
                         "tags": np.array([[[-3.4, 0.0], [3.4, 0.0]]]),
                         "normals": np.array([[[1.0, 0.0], [-1.0, 0.0]]])}})
        return float(agent.sensed[0, 17]), float(agent.sensed[0, 18]) * 4

    def make(renew=None, reopen=False, way=None):
        return planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, reach=True, free=True, renew=renew,
                                     reopen=reopen, renew_way=way)

    assert frontier(make(), [True, False], 0.0)[0] == 0.0
    assert frontier(make((60.0, 0.5)), [True, True], 0.0)[0] == 0.0
    agent = make((60.0, 0.5))
    sensed, far = frontier(agent, [True, False], 0.0)
    assert sensed == 1.0 and far < 0.5 and agent.renew[0].tolist() == [2.0, 0.0, 1.0]
    assert frontier(agent, [True, False], 1.0, battery=0.4, looked=False)[0] == 0.0
    assert frontier(agent, [True, False], 2.0, looked=False)[0] == 1.0
    assert frontier(agent, [True, False], 59.0)[0] == 0.0 and agent.renew[0, 2] == 0.0
    assert frontier(agent, [True, False], 61.0, battery=0.4)[0] == 0.0
    assert frontier(agent, [True, False], 62.0)[0] == 1.0 and agent.renew[0, 1] == 62.0
    agent.known[0, 1] = True
    assert frontier(agent, [True, False], 63.0, looked=False)[0] == 0.0
    agent = make((60.0, 0.5), reopen=True)
    sensed, far = frontier(agent, [True, False], 0.0)
    assert sensed == 1.0 and 1.1 < far < 1.3 and agent.looked[0][(ring < 1.1).ravel()].all()
    assert agent.counts[0].sum() == 0.0 and agent.renew[0].tolist() == [2.0, 0.0, 1.0]
    agent = make((60.0, 0.0), way=0.3)
    assert frontier(agent, [True, False], 0.0)[0] == 0.0 and agent.renew[0, 2] == 1.0
    sensed, far = frontier(agent, [True, False], 1.0, looked=False, until=0.0)
    gx, gy = far * agent.sensed[0, 20], far * agent.sensed[0, 19]
    need = WALK * (far + math.hypot(gx + 3.0, gy)) / agent.flags[26] + 0.3
    assert sensed == 1.0 and 0.32 < need < 0.6
    assert frontier(agent, [True, False], 2.0, looked=False)[0] == 0.0 and agent.renew[0, 2] == 1.0
    assert frontier(agent, [True, False], 3.0, battery=need + 0.005, looked=False, until=0.0)[0] == 1.0
    assert frontier(agent, [True, False], 4.0, battery=need - 0.005, looked=False, until=0.0)[0] == 0.0
    with pytest.raises(ValueError, match="frontier-renew"):
        planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, renew=(60.0, 0.5))
    with pytest.raises(ValueError, match="frontier-reopen"):
        planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, reach=True, reopen=True)
    with pytest.raises(ValueError, match="frontier-renew-way"):
        make(way=0.3)
    with pytest.raises(ValueError, match="frontier-renew-way"):
        make((60.0, 0.0), way=1.5)


def test_frontier_kept_while_the_robot_stands_still_senses_what_a_fresh_search_does():
    # reach_kept keeps the frontier found last while the robot stands where it was and its map changes nothing reach
    # reads (asleep, 80 to 92 % of the teacher's life). A robot standing still for a while, turning or moving now and
    # then, its camera's readings changing now and then, senses at each decision what one searching afresh each
    # decision does; a copy whose kept frontier is made wrong before the decision senses otherwise when it is kept.
    from argparse import Namespace
    from copy import deepcopy
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    kept, fresh = (planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, reach=True, free=True, turn=1.0)
                   for _ in range(2))
    rng = np.random.default_rng(1)
    pos, heading, walls, reading, sensed, hits = np.zeros(2), 0.0, np.full(7, 2.0), 1.0, set(), 0
    for t in range(120):
        if t % 20 == 19:
            pos = pos + rng.uniform(-0.4, 0.4, 2)
        if t % 15 == 14:
            heading = rng.uniform(-math.pi, math.pi)
        if t % 6 == 5:
            walls, reading = rng.uniform(0.6, 3.0, 7), rng.uniform(0.3, 2.0)
        o = {"time": 0.5 * t, "pos": [pos], "heading": [heading], "temperature": [25.0], "overheated": [0.0],
             "reading": [reading], "battery": [0.7], "seen": [False], "bearing": [0.0], "distance": [1.0],
             "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "walls": [walls]}
        probe = deepcopy(kept)
        probe.kept[0, :, 4] = np.where(probe.kept[0, :, 4] >= 0, -1.0, 0.0)
        fresh.kept[:] = 0.0
        for agent in (kept, fresh, probe):
            agent(o)
        assert np.array_equal(kept.sensed, fresh.sensed) and np.array_equal(kept.command, fresh.command)
        sensed.add(tuple(kept.sensed[0, 17:21]))
        hits += not np.array_equal(probe.sensed, fresh.sensed)
    assert len(sensed) > 10 and hits > 15


def test_frontier_face_goes_to_face_the_walls_the_camera_has_not():
    # Issue 53: plates hang on walls, and the floor before a plate was held looked at while its wall was never faced.
    # The floor all looked at, a wall across the map 1 m ahead (along +x): without faced sides no frontier is left;
    # with none faced, the robot's own cell is a viewpoint of the wall straight ahead (+x, side 0). The camera facing
    # the wall from there faces its sides within its field (+-0.74 m at 1 m), smeared a cell along it, but not those
    # farther along the wall, nor the wall's other face; the frontier is then a viewpoint of an unfaced stretch.
    from spider.fast_reflex import (BLOCK, BLOCKS, CAMERA_X, CELL, EXTENT, GRID, INFLATE, LIMIT, VIEW_FAR, face_walls,
                                    reach)
    c = GRID // 2
    at = lambda i: -EXTENT + (i + 0.5) * CELL
    g = np.full((GRID, GRID), -1.0)
    g[c + 10, :] = LIMIT
    looked = np.ones((GRID, GRID))
    counts = looked.reshape(BLOCKS, BLOCK, BLOCKS, BLOCK).sum(axis=(1, 3)).ravel()
    faced = np.zeros(GRID * GRID, np.uint8)
    view = np.zeros(2, np.int64)

    def frontier(heading):
        found = reach(g.ravel(), looked.ravel(), counts, at(c), at(c), heading, 1.0, INFLATE, 1.0, False, faced, view)
        return found, int(view[0]), int(view[1])

    assert reach(g.ravel(), looked.ravel(), counts, at(c), at(c), 0.0, 1.0, INFLATE, 1.0) == -1
    assert frontier(np.pi) == (c * GRID + c, (c + 10) * GRID + c, 0)
    face_walls(g.ravel(), faced, at(c) + CAMERA_X, at(c), 0.0)
    wall = faced.reshape(GRID, GRID)[c + 10]
    assert all(wall[c - 6:c + 7] == 1) and not wall[c + 9:].any() and not wall[:c - 9].any()
    assert not faced.reshape(GRID, GRID)[c + 11].any()
    found, w, side = frontier(0.0)
    assert side == 0 and w // GRID == c + 10 and abs(w % GRID - c) > 6
    assert c + 10 - VIEW_FAR <= found // GRID and abs(found % GRID - w % GRID) == 0


def test_face_price_puts_the_floor_frontier_before_the_viewpoints():
    # Experiment 151: viewpoints as cheap as the floor kept the robot facing the walls of the rooms it had seen while
    # the floor frontier into the rooms not yet seen waited. The wall 1 m ahead as above, faced nowhere, and a block
    # about 1 m behind not looked at: a viewpoint costs price metres more than its way, so the robot's own cell (a
    # viewpoint of the wall straight ahead) wins at a low price, the block behind (its way and turn about 4 m) at a high
    # one and at inf; with the floor all looked at, inf takes the cheapest viewpoint all the same.
    from spider.fast_reflex import BLOCK, BLOCKS, CELL, EXTENT, GRID, INFLATE, LIMIT, reach
    c = GRID // 2
    at = lambda i: -EXTENT + (i + 0.5) * CELL
    g = np.full((GRID, GRID), -1.0)
    g[c + 10, :] = LIMIT
    behind = (c - 10) // BLOCK
    looked = np.ones((GRID, GRID))
    looked[behind * BLOCK:(behind + 1) * BLOCK, c // BLOCK * BLOCK:(c // BLOCK + 1) * BLOCK] = 0
    faced = np.zeros(GRID * GRID, np.uint8)
    view = np.zeros(2, np.int64)

    def frontier(price, seen):
        counts = seen.reshape(BLOCKS, BLOCK, BLOCKS, BLOCK).sum(axis=(1, 3)).ravel()
        found = reach(g.ravel(), seen.ravel(), counts, at(c), at(c), 0.0, 1.0, INFLATE, 1.0, False, faced, view, price)
        return found, int(view[0]), int(view[1])

    own = (c * GRID + c, (c + 10) * GRID + c, 0)
    assert frontier(0.0, looked) == own and frontier(2.0, looked) == own
    for price in (5.0, np.inf):
        found, w, side = frontier(price, looked)
        assert (found // GRID // BLOCK, found % GRID // BLOCK, w, side) == (behind, c // BLOCK, -1, -1)
    assert frontier(np.inf, np.ones((GRID, GRID))) == own


def ring_reflex(known, unlooked=(), **options):
    """A reflex facing the walls (planner2d.make_reflex's options) after its first step at the centre of a ring: free
    floor within 1.1 m, all of it looked at but the blocks unlooked (their first cells), walled round out to 1.3 m (the
    wall behind it is not faced); the plates 3 m behind it and ahead, known as known says; its battery 0.7."""
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import BLOCK, BLOCKS, CELL, EXTENT, GRID, LIMIT
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    hidden = 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    agent = planner2d.make_reflex(planner2d.Model(args.model, "cpu"), params, 1, args.life, hidden=hidden,
                                  **{"reach": True, "free": True, "face": True, "face_price": np.inf} | options)
    x = (np.arange(GRID) + 0.5) * CELL - EXTENT
    ring = np.maximum(np.abs(x)[:, None], np.abs(x)[None, :])
    looked = (ring < 1.1).astype(float)
    for i, j in unlooked:
        looked[i:i + BLOCK, j:j + BLOCK] = 0.0
    agent.grid[0] = np.where(ring < 1.1, -1.0, np.where(ring < 1.3, LIMIT, 0.0)).ravel()
    agent.looked[0] = looked.ravel()
    agent.counts[0] = looked.reshape(BLOCKS, BLOCK, BLOCKS, BLOCK).sum(axis=(1, 3)).ravel()
    agent(ring_seen(known))
    return agent


def ring_seen(known, time=0.0):
    """What the robot in ring_reflex's ring senses at time, standing at its centre facing along +x."""
    return {"time": time, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
            "reading": [0.5], "battery": [0.7], "seen": [False], "bearing": [0.0], "distance": [1.0],
            "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [known],
            "truth": {"dock": np.array([[[-3.0, 0.0], [3.0, 0.0]]]),
                      "tags": np.array([[[-3.4, 0.0], [3.4, 0.0]]]),
                      "normals": np.array([[[1.0, 0.0], [-1.0, 0.0]]])}}


def test_teacher_follows_a_refused_sighting_without_mapping_a_plate(monkeypatch):
    from spider import forage2d
    from spider.fast_reflex import AIM_PLATE
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setenv("SPIDER_LOCAL_MAT", "refused")
    agent = ring_reflex([True, False], teach=True)
    old = agent.food.copy()
    o = dict(ring_seen([True, False], 1.), seen=[True], which=[-1], distance=[0.7], dock_out=0.)
    assert agent(o)[0, 1] > 0
    np.testing.assert_allclose(agent.aim[0], [0.8, 0., AIM_PLATE])
    np.testing.assert_array_equal(agent.food, old)
    assert agent.known.sum() == 1
    agent(dict(o, time=2., seen=[False], pos=[[0.3, 0.]]))
    np.testing.assert_allclose(agent.aim[0], [0.8, 0., AIM_PLATE])


def test_step_check_applies_during_the_last_40_cm_before_predicting_the_move(monkeypatch):
    from spider import fast_reflex, forage2d
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setenv("SPIDER_LOCAL_MAT", "sight")
    monkeypatch.setenv("SPIDER_STEP_GUARD", "full")
    agent = ring_reflex([True, False], teach=True)
    old = agent.previous.copy()
    o = dict(ring_seen([True, False], 1.), seen=[True], which=[-1], distance=[0.22], dock_out=0.,
             reading=[4.], walls=np.array([[2., 2., .63, .63, .63, 2., 2.]]), walls_near=True)
    command = agent(o)[0]
    assert agent.taught[0, 1] > 0.5 and command[1] == 0. and command[3] < 0.
    np.testing.assert_array_equal(agent.previous[0], command[:3])
    features = np.r_[command[:3], old[0], fast_reflex.heat_level(25.), 0.]
    move = fast_reflex.model_move(features, *agent.model)
    np.testing.assert_allclose(agent.expected[0], move * agent.gain_sums[0, 0] / agent.gain_sums[0, 1])


def test_face_until_quiets_the_viewpoints_once_the_memory_knows_that_many_plates():
    # Experiments 151 to 157: knowing every plate, the teacher facing the walls walked on to the viewpoints for hours.
    # In the ring only viewpoints are frontier. With --face-until 2 it senses one knowing 1 plate and none knowing 2;
    # without it, one knowing 2 as well.
    assert ring_reflex([True, False], face_until=2).sensed[0, 17] == 1.0
    assert ring_reflex([True, True], face_until=2).sensed[0, 17] == 0.0
    assert ring_reflex([True, True]).sensed[0, 17] == 1.0
    with pytest.raises(ValueError, match="face-until"):
        ring_reflex([], face=False, face_price=0.0, face_until=2)
    with pytest.raises(ValueError, match="face-until"):
        ring_reflex([], face_until=0)


def test_face_way_keeps_the_viewpoints_only_while_the_battery_spares_the_walk_on_to_a_known_plate():
    # Experiment 178: woken on a dark plate, the teacher facing the walls walked from viewpoint to viewpoint until its
    # battery ran out. In the ring, the plate behind known, the battery spares the walk (under 4 m) with --face-way 0
    # and never with 1, and no floor frontier is left; knowing no plate, it has none to walk on to. At a price of 0
    # its own cell, a viewpoint of the wall beside it, wins over a block not looked at behind it, the one it makes for
    # once gated.
    from spider.fast_reflex import BLOCK, CELL, EXTENT, GRID, WALK
    c = GRID // 2
    block = ((c - 6) // BLOCK * BLOCK, c // BLOCK * BLOCK)
    assert 0.7 * ring_reflex([], face_way=0.0).flags[26] > WALK * 4
    assert ring_reflex([True, False], face_way=0.0).sensed[0, 17] == 1.0
    assert ring_reflex([True, False], face_way=1.0).sensed[0, 17] == 0.0
    assert ring_reflex([False, False], face_way=1.0).sensed[0, 17] == 1.0
    assert np.hypot(*ring_reflex([True, False], [block], face_price=0.0, face_way=0.0).goal[0]) > 1.0
    goal = ring_reflex([True, False], [block], face_price=0.0, face_way=1.0).goal[0]
    assert all(0 <= (goal + EXTENT) // CELL - block) and all((goal + EXTENT) // CELL - block < BLOCK)
    with pytest.raises(ValueError, match="face-way"):
        ring_reflex([], face=False, face_price=0.0, face_way=0.1)
    with pytest.raises(ValueError, match="face-way"):
        ring_reflex([], face_way=1.5)


def test_glance_turns_on_the_spot_to_the_walls_the_camera_has_not_faced():
    # Experiment 189: the robot died having passed plates whose walls its camera, looking ahead, never faced. In the
    # ring, knowing no plate, the camera has faced the wall within its field at the first step: with --glance the way's
    # target lies GLANCE_AT off along the least turn to a side not faced, just past the field, and the digest teacher
    # turns there on the spot; knowing as many plates as --glance, it does not glance.
    from spider.fast_reflex import AIM_GLANCE, FIELD, GLANCE_AT
    agent = ring_reflex([False, False], glance=4, teach=True)
    turn = math.atan2(agent.goal[0, 1], agent.goal[0, 0])
    assert agent.aim[0, 2] == AIM_GLANCE and np.hypot(*agent.goal[0]) == pytest.approx(GLANCE_AT)
    assert FIELD < abs(turn) < FIELD + np.radians(10)
    assert np.sign(agent.taught[0, 0]) == np.sign(turn) and agent.taught[0, 1] == agent.taught[0, 2] == 0.0
    assert ring_reflex([True, True], glance=2, teach=True).aim[0, 2] != AIM_GLANCE
    with pytest.raises(ValueError, match="glance"):
        ring_reflex([], glance=0)
    with pytest.raises(ValueError, match="glance"):
        ring_reflex([], reach=False, free=False, face=False, face_price=0.0, glance=4)
    with pytest.raises(ValueError, match="glance-every"):
        ring_reflex([], glance_every=1.0)


def test_a_sweep_of_glances_faces_the_walls_round_and_ends():
    # Turning as glance says and facing the walls each time, the robot in the ring faces them all round, turning one
    # way, less than a full turn in all, after which no glance is left from any heading.
    from spider.fast_reflex import CAMERA_X, CELL, EXTENT, GRID, LIMIT, face_walls, glance
    x = (np.arange(GRID) + 0.5) * CELL - EXTENT
    ring = np.maximum(np.abs(x)[:, None], np.abs(x)[None, :])
    g = np.where(ring < 1.1, -1.0, np.where(ring < 1.3, LIMIT, 0.0)).ravel()
    faced = np.zeros(GRID * GRID, np.uint8)
    hd, turns = 0.0, []
    for _ in range(20):
        face_walls(g, faced, CAMERA_X * math.cos(hd), CAMERA_X * math.sin(hd), hd)
        turn = glance(g, faced, 0.0, 0.0, hd)
        if turn == np.inf:
            break
        turns.append(turn)
        hd += turn
    assert turn == np.inf and 3 <= len(turns) <= 10
    assert all(np.sign(turns) == np.sign(turns[0])) and abs(sum(turns)) < 2 * np.pi
    assert all(glance(g, faced.copy(), 0.0, 0.0, h) == np.inf for h in np.linspace(-np.pi, np.pi, 13))


def test_glance_every_waits_for_the_metres_walked_since_the_last_sweep():
    # A sweep ends once no side is left to face; with --glance-every the next starts only once the robot has walked
    # that far since, without it as soon as a side not faced turns up.
    from spider.fast_reflex import AIM_GLANCE
    for every, again in ((1.0, False), (0.0, True)):
        agent = ring_reflex([False, False], glance=4, glance_every=every)
        assert agent.aim[0, 2] == AIM_GLANCE and agent.explored[0, 2] == np.inf
        agent.faced[0] = 15
        agent(ring_seen([False, False], 1.0))
        assert agent.aim[0, 2] != AIM_GLANCE and agent.explored[0, 2] == 0.0
        agent.faced[0] = 0
        agent(ring_seen([False, False], 2.0))
        assert (agent.aim[0, 2] == AIM_GLANCE) == again


def test_pan_turns_the_camera_to_either_side_in_turn_away_from_the_plates_known():
    # Experiment 193: looking ahead, the camera passed the plates on the walls beside the robot's way (experiment 189).
    # With --pan the commands get a fifth column, the camera's turn for its next look: ahead, right, ahead, left, a
    # decision each, while awake and farther than PAN_NEAR from every plate the memory knows; else ahead. The walls the
    # camera faces turn with it.
    from spider import world2d
    from spider.fast_reflex import CAMERA_X, CELL, EXTENT, FIELD, GRID, PAN_NEAR
    pan = math.radians(38.0)
    agent = ring_reflex([True, False], pan=38.0, teach=True)
    turns = [agent(ring_seen([True, False], k * world2d.DECIDE))[0, 4] for k in (1, 2, 3, 4)]
    assert turns == pytest.approx([0.0, -pan, 0.0, pan])
    o = ring_seen([True, False], 4 * world2d.DECIDE)
    assert np.linalg.norm(agent.food[0, 0, :2] - [-2.5, 0.0]) < PAN_NEAR
    assert agent.panned(o | {"pos": [[-2.5, 0.0]]})[0] == 0.0
    assert agent.panned(o | {"asleep": [1.0]})[0] == 0.0
    assert ring_reflex([True, False], teach=True)(ring_seen([True, False], 1.0)).shape == (1, 4)
    widest = {}
    for turn in (0.0, pan):
        agent = ring_reflex([False, False])
        agent.faced[0] = 0
        agent(ring_seen([False, False], 1.0) | {"pan": [turn]})
        i, j = np.divmod(np.flatnonzero(agent.faced[0]), GRID)
        widest[turn] = np.arctan2((j + 0.5) * CELL - EXTENT, (i + 0.5) * CELL - EXTENT - CAMERA_X).max()
    assert widest[0.0] < FIELD + math.radians(10) < FIELD + pan - math.radians(10) < widest[pan]
    with pytest.raises(ValueError, match="pan"):
        ring_reflex([], pan=40.0)
    with pytest.raises(ValueError, match="pan"):
        ring_reflex([], pan=38.0, glance=4)


def test_occlude_depth_looks_past_the_wall_as_far_as_asked():
    # Experiment 138: the occluded look stopped at a wall's first cell, so the far half of a block on the wall stayed
    # unlooked, frontier until the explorer walked up to it. A wall across the map 0.6 m ahead: the look passes it
    # without occlude, stops at it with occlude, and with a depth of 0.3 m (6 steps) goes on that far past it.
    from spider.fast_reflex import BLOCKS, CELL, EXTENT, GRID, LIMIT, look
    c = GRID // 2
    at = lambda i: -EXTENT + (i + 0.5) * CELL

    def looked(occlude, depth):
        g = np.zeros((GRID, GRID))
        g[c + 6, :] = LIMIT
        seen = np.zeros(GRID * GRID)
        look(g.ravel(), seen, np.zeros(BLOCKS * BLOCKS), at(c) + 0.02, at(c), 0.0, occlude, depth)
        return seen.reshape(GRID, GRID)

    assert looked(False, 0)[c + 15, c] == 1
    assert looked(True, 0)[c + 6, c] == 1 and not looked(True, 0)[c + 7:].any()
    deep = looked(True, 6)
    assert deep[c + 7:c + 10, c].all() and not deep[c + 11:].any()


def test_occlude_known_looks_past_the_wall_only_over_what_the_map_knows():
    # Experiment 140: the look 0.5 m past a wall looked at the next room's floor too, whose unlooked rest then no
    # longer bordered the floor held free, so a room behind a doorway went unexplored. A wall two cells thick 0.6 m
    # ahead: with known, past its first cell the look goes on over the cells the map knows (the wall's, then the floor
    # held free behind it) and stops at the first it knows nothing of, looked at.
    from spider.fast_reflex import BLOCKS, CELL, EXTENT, GRID, LIMIT, look
    c = GRID // 2
    at = lambda i: -EXTENT + (i + 0.5) * CELL

    def looked(free_behind, known):
        g = np.zeros((GRID, GRID))
        g[c + 6:c + 8, :] = LIMIT
        g[c + 8:c + 8 + free_behind, :] = -1.0
        seen = np.zeros(GRID * GRID)
        look(g.ravel(), seen, np.zeros(BLOCKS * BLOCKS), at(c) + 0.02, at(c), 0.0, True, 10, known)
        return seen.reshape(GRID, GRID)

    assert looked(0, False)[c + 9:c + 11, c].all()
    blind = looked(0, True)
    assert blind[c + 6:c + 9, c].all() and not blind[c + 9:].any()
    free = looked(2, True)
    assert free[c + 6:c + 11, c].all() and not free[c + 11:].any()


def test_occlude_wall_looks_through_the_wall_before_it_looks_only_over_what_the_map_knows():
    # Experiment 141: the look past a wall only over what the map knows stopped at the first unknown cell in the outer
    # wall or just past it, so the blocks on the wall stayed frontier. A wall two cells thick 0.6 m ahead, nothing
    # known behind it: with through 0.3 m (6 steps) the look first goes on over any cells that far past the wall's
    # first cell, then on over what the map knows (the floor held free) to the first it knows nothing of, looked at.
    from spider.fast_reflex import BLOCKS, CELL, EXTENT, GRID, LIMIT, look
    c = GRID // 2
    at = lambda i: -EXTENT + (i + 0.5) * CELL

    def looked(through, free_at=None):
        g = np.zeros((GRID, GRID))
        g[c + 6:c + 8, :] = LIMIT
        if free_at is not None:
            g[free_at, :] = -1.0
        seen = np.zeros(GRID * GRID)
        look(g.ravel(), seen, np.zeros(BLOCKS * BLOCKS), at(c) + 0.02, at(c), 0.0, True, 10, True, through)
        return seen.reshape(GRID, GRID)

    assert not looked(0)[c + 9:].any()
    thick = looked(6)
    assert thick[c + 6:c + 10, c].all() and not thick[c + 10:].any()
    free = looked(6, free_at=c + 9)
    assert free[c + 6:c + 11, c].all() and not free[c + 11:].any()


def test_camera_margin_keeps_the_free_floor_short_of_a_reading_too_far():
    # Issue 57: the camera's readings too far (a place read 17 % far or more, one in five; a wall past MEASURED_SURE
    # missed, read as none at WALL_REACH) took the floor free past the wall, and the way got out of the flat through
    # it. A ray along a row of cells: with a margin of 0.35 the floor is free only to a cell short of the reading over
    # 1.35, the reading's own cell still occupied, and a reading of none frees nothing as far as a wall the camera can
    # miss (cell c + 15 on). Such a ray looks only as far, so the unlooked floor beyond borders the floor held free
    # (with --frontier-free the frontier must).
    from spider.fast_reflex import BLOCKS, CAMERA_STEPS, CELL, EXTENT, GRID, OCCUPIED, camera_ray, look
    from spider.forage2d import MEASURED_SURE, WALL_REACH
    c = GRID // 2
    at = lambda i: -EXTENT + (i + 0.5) * CELL
    ex = at(c) + 0.02

    def ray(reading, margin):
        g = np.zeros((GRID, GRID))
        touched = np.empty(CAMERA_STEPS + 1, np.int64)
        count = camera_ray(g.ravel(), ex, at(c), 0.0, reading, margin, touched, 0)
        assert set(touched[:count]) == set(np.flatnonzero(g))
        return g[:, c]

    plain, doubted = ray(1.0, 0.0), ray(1.0, 0.35)
    assert (plain[c:c + 10] < 0).all() and plain[c + 10] == OCCUPIED
    assert (doubted[c:c + 7] < 0).all() and not doubted[c + 7:c + 10].any() and doubted[c + 10] == OCCUPIED
    assert at(c + 15) - CELL / 2 - ex <= MEASURED_SURE
    missed, doubted = ray(WALL_REACH, 0.0), ray(WALL_REACH, 0.35)
    assert (missed[c:c + 20] < 0).all() and not missed[c + 20:].any()
    assert (doubted[c:c + 15] < 0).all() and not doubted[c + 15:].any()
    seen = np.zeros(GRID * GRID)
    look(np.zeros(GRID * GRID), seen, np.zeros(BLOCKS * BLOCKS), ex, at(c), 0.0, True, 0, False, 0,
         np.full(7, WALL_REACH / 1.35 - CELL))
    assert np.array_equal(seen.reshape(GRID, GRID)[c:, c] > 0, doubted[c:] < 0)


@pytest.mark.parametrize("margin", [0.0, 0.35])
def test_look_near_stops_a_ray_at_the_cameras_near_limit(margin):
    # Experiment 181: with the camera's near limit (walls_near) a ray at that limit says only that something is that
    # near or nearer and marks nothing in the map, and its look went on through what stood there out to TAG_REACH: by a
    # doorway the next room's floor, looked at through the jamb but never held free, then led no frontier there
    # (--frontier-free). With look_near such a ray looks no farther than its reading, while the ray that reads no wall
    # looks as far as before; without the near limit look_near changes nothing.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import CAMERA_X, CELL, EXTENT, FIELD, GRID
    from spider.forage2d import TAG_REACH, WALL_NEAR, WALL_REACH
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    walls = WALL_NEAR.copy()
    walls[0] = WALL_REACH

    def looked(look_near, near=True):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, reach=True, free=True,
                                      camera_margin=margin, look_near=look_near)
        agent({"time": 0.0, "pos": [np.zeros(2)], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [0.7], "seen": [False], "bearing": [0.0], "distance": [1.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "walls": [walls],
               "walls_near": near})
        k = np.flatnonzero(agent.looked[0])
        x, y = -EXTENT + (k // GRID + 0.5) * CELL - CAMERA_X, -EXTENT + (k % GRID + 0.5) * CELL
        return k, np.hypot(x, y), np.arctan2(y, x)

    _, d, a = looked(False)
    assert d[np.abs(a) < 0.1].max() > TAG_REACH - 2 * CELL
    _, d, a = looked(True)
    along = np.abs(a + FIELD) < 0.12
    assert d[~along].max() < WALL_NEAR.max() + CELL
    reach = TAG_REACH if margin == 0 else WALL_REACH / (1 + margin) - CELL
    assert reach - 2 * CELL < d[along].max() < reach + CELL
    assert np.array_equal(looked(False, near=False)[0], looked(True, near=False)[0])


def test_look_reach_keeps_the_look_and_the_walls_faced_within_it():
    # Experiment 192: with the tags read within 1.5 m (SPIDER_TAG_REACH) the look still marked the floor looked at out
    # to TAG_REACH, and a plate's tag between went unread with no frontier left by it. With look_reach the look goes no
    # farther, nor do the walls it faces and its glances; at TAG_REACH it changes nothing.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import CAMERA_X, CELL, EXTENT, GRID, LIMIT, face_walls, glance
    from spider.forage2d import TAG_REACH, WALL_REACH
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))

    def looked(look_reach):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, reach=True, free=True,
                                      look_near=True, look_reach=look_reach)
        agent({"time": 0.0, "pos": [np.zeros(2)], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [0.7], "seen": [False], "bearing": [0.0], "distance": [1.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42,
               "walls": [np.full(7, WALL_REACH)], "walls_near": True})
        k = np.flatnonzero(agent.looked[0])
        return k, np.hypot(-EXTENT + (k // GRID + 0.5) * CELL - CAMERA_X, -EXTENT + (k % GRID + 0.5) * CELL)

    k, d = looked(None)
    assert d.max() > TAG_REACH - 2 * CELL
    assert np.array_equal(looked(TAG_REACH)[0], k)
    assert 1.5 - 2 * CELL < looked(1.5)[1].max() < 1.5 + CELL
    with pytest.raises(ValueError, match="look-reach"):
        looked(TAG_REACH + 0.5)
    # The walls of a ring 1.1 m round the robot: faced and glanced at within TAG_REACH, not within 0.5 m.
    x = (np.arange(GRID) + 0.5) * CELL - EXTENT
    ring = np.maximum(np.abs(x)[:, None], np.abs(x)[None, :])
    g = np.where(ring < 1.1, -1.0, np.where(ring < 1.3, LIMIT, 0.0)).ravel()
    faced = {}
    for reach in (np.inf, TAG_REACH, 0.5):
        faced[reach] = np.zeros(GRID * GRID, np.uint8)
        face_walls(g, faced[reach], CAMERA_X, 0.0, 0.0, reach)
        assert (glance(g, np.zeros(GRID * GRID, np.uint8), 0.0, 0.0, 0.0, reach) < np.inf) == (reach > 1)
    assert faced[np.inf].any() and np.array_equal(faced[np.inf], faced[TAG_REACH]) and not faced[0.5].any()


def test_dark_after_holds_a_plate_dark_only_after_misses_in_a_row():
    # Issue 50: the camera misses a lit tag now and then (forage2d.MISS, BLINK), and one decision on a plate, facing
    # it, with its tag out of sight held the plate dark for 15 minutes or more. With dark_after 4 it takes 4 such
    # decisions in a row; a sighting between them starts the count again.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import CAMERA_X
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, params = planner2d.Model(args.model, "cpu"), np.atleast_2d(planner2d.brain_params(args))
    out = 0.42

    def dark(agent, t, seen):
        # On the plate known at (1, 0), its tag facing west, the robot facing it.
        agent({"time": float(t), "pos": [[1.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [0.9], "seen": [seen], "bearing": [0.0],
               "distance": [out - CAMERA_X if seen else 0.0], "which": [0 if seen else -1], "normal": [[-1.0, 0.0]],
               "alive": [True], "dock_out": out, "known": [[True]],
               "truth": {"dock": np.array([[[1.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
        return agent.until[0, 0] > t

    def reflex(dark_after):
        return planner2d.make_reflex(model, params, 1, args.life, hidden=getattr(args, "hidden", None),
                                     dark_after=dark_after)

    assert dark(reflex(1), 0, False)
    four = reflex(4)
    seen = [False] * 3 + [True] + [False] * 4
    assert [dark(four, t, s) for t, s in enumerate(seen)] == [False] * 7 + [True]


def test_dark_lying_finds_a_plate_dark_by_its_tag_unseen_only_lying_on_it():
    # Experiment 248: a teacher aiming for 2 cm of a plate's centre stood on it awake, its tag unseen, till the
    # memory found it dark, and walked on. With dark_lying only decisions lying there count.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, params = planner2d.Model(args.model, "cpu"), np.atleast_2d(planner2d.brain_params(args))

    def dark(dark_lying, lying):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=getattr(args, "hidden", None),
                                      dark_after=4, dark_lying=dark_lying)
        for t in range(4):
            # On the plate known at (1, 0), its tag facing west, the robot facing it and seeing no tag.
            agent.command[0, 3] = 1.0 if lying else -1.0
            agent({"time": float(t), "pos": [[1.0, 0.0]], "heading": [0.0], "temperature": [25.0],
                   "overheated": [0.0], "reading": [2.0], "battery": [0.9], "seen": [False], "bearing": [0.0],
                   "distance": [0.0], "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42,
                   "known": [[True]], "truth": {"dock": np.array([[[1.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
        return agent.until[0, 0] > 3

    assert dark(False, False) and dark(False, True) and dark(True, True)
    assert not dark(True, False)


def test_map_forget_fades_the_map_toward_unknown():
    # Experiment 240: over days the told position drifts metres off, and the walls mapped before stay where they were
    # mapped. With map_forget every cell fades with that time constant, at most every FORGET_EVERY seconds.
    from argparse import Namespace
    from spider import fast_reflex, planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, params = planner2d.Model(args.model, "cpu"), np.atleast_2d(planner2d.brain_params(args))

    def wall(map_forget, times):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=getattr(args, "hidden", None),
                                      map_forget=map_forget)
        agent.grid[0, 0] = 4.0
        for t in times:
            agent({"time": float(t), "pos": [[1.0, 0.0]], "heading": [0.0], "temperature": [25.0],
                   "overheated": [0.0], "reading": [2.0], "battery": [0.9], "seen": [False], "bearing": [0.0],
                   "distance": [0.0], "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True]})
        return agent.grid[0, 0]

    assert wall(None, [0.0, 3600.0]) == 4.0
    assert wall(3600.0, [0.0, fast_reflex.FORGET_EVERY / 2]) == 4.0
    assert wall(3600.0, [0.0, 3600.0]) == pytest.approx(4.0 / math.e)
    assert wall(3600.0, [0.0, 1800.0, 3600.0]) == pytest.approx(4.0 / math.e)


def test_keep_relight_keeps_the_relight_expected_of_a_plate_found_dark_again():
    # Experiment 121's check: lying on a dark plate, facing its tag, the memory found it dark at every decision and
    # started its wait again, so a robot that left a plate it had waited on held it dark for a whole wait more. With
    # keep_relight a plate found dark while held dark keeps the relight expected; still dark after it, a miss again.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, params = planner2d.Model(args.model, "cpu"), np.atleast_2d(planner2d.brain_params(args))

    def lie(keep, times):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=getattr(args, "hidden", None),
                                      keep_relight=keep)
        until = []
        for t in times:
            # On the plate known at (1, 0), its tag facing west, the robot facing it and seeing no tag.
            agent({"time": float(t), "pos": [[1.0, 0.0]], "heading": [0.0], "temperature": [25.0],
                   "overheated": [0.0], "reading": [2.0], "battery": [0.9], "seen": [False], "bearing": [0.0],
                   "distance": [0.0], "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42,
                   "known": [[True]], "truth": {"dock": np.array([[[1.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
            until.append(agent.until[0, 0])
        return np.array(until), agent.misses[0, 0], agent

    times = list(range(10))
    restarted, misses, agent = lie(False, times)
    wait = agent.regrow[0] * np.exp(agent.growth[0])
    assert misses == 1 and wait > 10
    assert np.allclose(restarted, np.array(times) + wait)
    kept, misses, _ = lie(True, times)
    assert misses == 1 and np.allclose(kept, wait)
    kept, misses, _ = lie(True, times + [int(wait) + 1])
    assert misses == 2 and np.isclose(kept[-1], int(wait) + 1 + agent.regrow[0] * np.exp(2 * agent.growth[0]))


def test_dark_when_emptied_holds_a_plate_dark_once_its_charge_stops_under_a_sleeper():
    # Issue 50: a dock's plate with a reserve runs out under a robot charging on it, but the memory took a dock for food
    # that never runs out and found a plate dark only standing on it, facing its tag: a robot lying askew on the plate
    # it had emptied waited by it till its battery ran out. With dark_when_emptied a charge that stops while it still
    # asks to sleep holds the plate dark, as one found dark (a miss); one that stops as it asked to get up does not.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    size = planner2d.reflex_size(frontier=True, path=True, hidden=hidden, near=True, sleep=True)

    def lie(agent, t, charging):
        # Asleep on the plate known at (1, 0) (its tag 0.42 m east, facing west), the robot turned 0.5 rad from it.
        agent({"time": float(t), "pos": [[1.0, 0.0]], "heading": [0.5], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [0.9], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "vanishes": False,
               "asleep": [1.0], "charging": [float(charging)], "known": [[True]],
               "truth": {"dock": np.array([[[1.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
        return agent.until[0, 0] > t

    def reflex(wish, emptied, keep=False):
        # A network whose fourth output (sleep) is its bias alone: wish > 0 asks to sleep, < 0 to get up.
        params = np.zeros((1, size))
        params[0, hidden * (planner2d.REFLEX_INPUTS + planner2d.FRONTIER_INPUTS + planner2d.PATH_INPUTS
                            + planner2d.NEAR_INPUTS + planner2d.SLEEP_INPUTS + hidden) + 3 * (hidden + 1)] = wish
        return planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, emptied=emptied, keep_relight=keep)

    def held(wish, emptied):
        agent = reflex(wish, emptied)
        return [lie(agent, t, c) for t, c in enumerate([1, 1, 0, 0])], agent.misses[0, 0]

    assert held(5.0, True) == ([False, False, True, True], 1.0)
    assert held(5.0, False) == ([False] * 4, 0.0)
    assert held(-5.0, True) == ([False] * 4, 0.0)
    # With keep_relight (experiment 121) too, a charge that stops on a plate held dark (it relit under the robot, its
    # tag unseen) starts the wait again from its end: the charge shows the plate was lit.
    agent = reflex(5.0, True, keep=True)
    for t, c in enumerate([1, 1, 0, 1, 1, 0]):
        lie(agent, t, c)
    wait = agent.regrow[0] * np.exp(agent.growth[0])
    assert wait > 3 and agent.misses[0, 0] == 1 and np.isclose(agent.until[0, 0], 5 + wait)


def test_plates_known_sense_shows_the_plates_its_memory_knows_and_grows_in_silently():
    # Experiment 113: the explorer teacher stops exploring once it knows enough plates, so the pupil senses how many
    # its memory knows (KNOWN_INPUTS, after the sleep senses). A brain grown to it behaves as before.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    old = np.random.default_rng(0).normal(0, 0.5, planner2d.reflex_size(True, True, hidden=hidden, near=True,
                                                                         sleep=True))
    new = planner2d.grow(old, True, True, hidden=hidden, has_hidden=hidden, near=True, sleep=True, known=True)
    assert planner2d.layout(len(new), hidden)[-1] and not planner2d.layout(len(old), hidden)[-1]
    seen = {"time": 0.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
            "reading": [2.0], "battery": [0.9], "seen": [False], "bearing": [0.0], "distance": [0.0], "which": [-1],
            "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "vanishes": False, "asleep": [0.0],
            "charging": [0.0], "known": [[True, False, True]],
            "truth": {"dock": np.array([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]]),
                      "normals": np.array([[[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]]])}}
    commands = []
    for params in (old, new):
        agent = planner2d.make_reflex(model, params[None], 1, args.life, hidden=hidden)
        commands.append(agent(seen))
    assert agent.sensed[0, -1] == 2 / planner2d.KNOWN_SCALE
    assert np.array_equal(commands[0], commands[1])


def test_memory_keeps_each_of_ten_plates_apart():
    # Experiment 129: a flat may have a charger per 12 m² of rooms, up to 10, and the memory a slot for each
    # (planner2d.TAG_LIMIT; tags past the last share it), the compiled step reading them from its arrays.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.random.default_rng(0).normal(0, 0.5, planner2d.reflex_size(True, True, hidden=hidden, near=True,
                                                                            sleep=True))
    agent = planner2d.make_reflex(model, params[None], 1, args.life, hidden=hidden)
    angle = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    out = np.stack([np.cos(angle), np.sin(angle)], -1)
    # It knows plates 0 to 5 from the start, and sees tag 9 straight ahead, 1 m off.
    agent({"time": 0.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
           "reading": [2.0], "battery": [0.9], "seen": [True], "bearing": [0.0], "distance": [1.0], "which": [9],
           "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "vanishes": False, "asleep": [0.0],
           "charging": [0.0], "known": [[True] * 6 + [False] * 4],
           "truth": {"dock": 2 * out[None], "normals": -out[None]}})
    assert agent.known[0].tolist() == [True] * 6 + [False] * 3 + [True] + [False] * (planner2d.TAG_LIMIT - 10)
    assert np.allclose(agent.food[0, 3, :2], 2 * out[3]) and np.allclose(agent.food[0, 5, :2], 2 * out[5])
    assert agent.food[0, 9, 0] < 1.0


def test_charged_sense_holds_a_charge_since_lying_down_and_grows_in_silently():
    # Experiment 126: the waiting teacher stays on a plate that has charged it since it lay down (fast_reflex.teach's
    # state[9]), so the pupil senses that (CHARGED_INPUTS, its last input, after the plates known) from the first
    # charge asleep till it gets up. A brain grown to it behaves as before.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    old = np.random.default_rng(0).normal(0, 0.5, planner2d.reflex_size(True, True, hidden=hidden, near=True,
                                                                         sleep=True, known=True))
    new = planner2d.grow(old, True, True, hidden=hidden, has_hidden=hidden, near=True, sleep=True, known=True,
                         charged=True)
    assert len(new) == len(old) + hidden * planner2d.CHARGED_INPUTS
    assert planner2d.layout(len(new), hidden, charged=True)[-1]
    with pytest.raises(ValueError, match="sleep"):
        planner2d.grow(old[:planner2d.reflex_size(True, True, hidden=hidden, near=True)], True, True, hidden=hidden,
                       has_hidden=hidden, near=True, charged=True)
    seen = {"pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0], "reading": [2.0],
            "battery": [0.9], "seen": [False], "bearing": [0.0], "distance": [0.0], "which": [-1],
            "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "vanishes": False,
            "known": [[True, False, True]],
            "truth": {"dock": np.array([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]]),
                      "normals": np.array([[[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0]]])}}
    was = planner2d.make_reflex(model, old[None], 1, args.life, hidden=hidden)
    now = planner2d.make_reflex(model, new[None], 1, args.life, hidden=hidden, charged=True)
    sensed = []
    for t, (asleep, charging) in enumerate(((0, 0), (1, 0), (1, 1), (1, 0), (1, 0), (0, 0), (1, 0))):
        o = {**seen, "time": 2.0 * t, "asleep": [float(asleep)], "charging": [float(charging)]}
        assert np.array_equal(was(o), now(o))
        assert now.sensed[0, -2] == was.sensed[0, -1] == 2 / planner2d.KNOWN_SCALE
        sensed.append(now.sensed[0, -1])
    assert sensed == [0, 0, 1, 1, 1, 0, 0]
    # Experiment 209: --sense-charged 2 adds, last, whether it was charging at the last decision (the teacher's
    # state[10]), grown in silently after the charge since lying down.
    two = planner2d.grow(new, True, True, hidden=hidden, has_hidden=hidden, near=True, sleep=True, known=True,
                         charged=2, has_charged=1)
    assert len(two) == len(new) + hidden * planner2d.CHARGED_INPUTS
    assert np.array_equal(two, planner2d.grow(old, True, True, hidden=hidden, has_hidden=hidden, near=True,
                                              sleep=True, known=True, charged=2))
    now = planner2d.make_reflex(model, new[None], 1, args.life, hidden=hidden, charged=True)
    both = planner2d.make_reflex(model, two[None], 1, args.life, hidden=hidden, charged=2)
    since, last = [], []
    for t, (asleep, charging) in enumerate(((0, 0), (1, 0), (1, 1), (1, 1), (1, 0), (1, 0), (0, 0))):
        o = {**seen, "time": 2.0 * t, "asleep": [float(asleep)], "charging": [float(charging)]}
        assert np.array_equal(now(o), both(o))
        assert np.array_equal(both.sensed[0, :-1], now.sensed[0])
        since.append(both.sensed[0, -2])
        last.append(both.sensed[0, -1])
    assert since == [0, 0, 1, 1, 1, 1, 0]
    assert last == [0, 0, 0, 1, 1, 0, 0]


def test_dark_below_shows_a_hungry_pupil_the_plates_its_memory_holds_dark():
    # Experiment 116: below its explore battery, holding no plate lit, the explorer teacher's senses show the plates its
    # memory holds dark, and its pupils learnt with them; with dark (--dark-below) a pupil senses so when scored too.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, params = planner2d.Model(args.model, "cpu"), np.atleast_2d(planner2d.brain_params(args))

    def food_sensed(dark, battery, fed=None):
        # The one plate it knows, at (1, 0), held dark; the robot 2 m from it.
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=getattr(args, "hidden", None), dark=dark,
                                      dark_fed=fed)
        agent.until[0, 0] = 1e9
        agent({"time": 0.0, "pos": [[-1.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [[True]],
               "truth": {"dock": np.array([[[1.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
        return agent.sensed[0, 8]

    assert food_sensed(0.8, 0.5) == 1.0
    assert food_sensed(None, 0.5) == 0.0
    assert food_sensed(0.8, 0.9) == 0.0
    # Experiment 121: with dark_fed (--dark-fed BATTERY PLATES), so too below BATTERY once it knows PLATES plates.
    assert food_sensed(None, 0.5, (0.6, 1)) == 1.0
    assert food_sensed(None, 0.7, (0.6, 1)) == 0.0
    assert food_sensed(None, 0.5, (0.6, 2)) == 0.0


def test_dark_relight_shows_a_hungry_robot_the_dark_plate_cheapest_to_eat_from_or_the_nearest_it_lasts():
    # Experiment 145: of two plates held dark, one 0.5 m ahead relighting in 1000 s, the other 3 m behind in 100 s,
    # the senses show the nearest; with --dark-relight WALK the one costing least, WALK seconds of lying a metre walked
    # and the wait left on arrival: 50 a metre makes the far one worth the walk (226 against 1021), 500 not. With
    # --dark-afford, the nearest whose cost the battery lasts lying (2000 s a battery in a life of 600 s): at 0.55
    # (1100 s) the near one, at 0.3 (600 s) the far, and at 0.05 (100 s), lasting neither, the cheapest.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, params = planner2d.Model(args.model, "cpu"), np.atleast_2d(planner2d.brain_params(args))
    assert args.life == 600

    def distance_sensed(relight, battery=0.5, afford=False):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=getattr(args, "hidden", None),
                                      dark_fed=(0.9, 1), relight=relight, afford=afford)
        agent.until[0, :2] = 1000.0, 100.0
        agent({"time": 0.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [[True, True]],
               "truth": {"dock": np.array([[[0.5, 0.0], [-3.0, 0.0]]]),
                         "normals": np.array([[[-1.0, 0.0], [1.0, 0.0]]])}})
        return 4 * agent.sensed[0, 9]

    assert distance_sensed(0.0) == pytest.approx(0.5)
    assert distance_sensed(50.0) == pytest.approx(3.0)
    assert distance_sensed(500.0) == pytest.approx(0.5)
    assert distance_sensed(50.0, 0.55, afford=True) == pytest.approx(0.5)
    assert distance_sensed(50.0, 0.3, afford=True) == pytest.approx(3.0)
    assert distance_sensed(50.0, 0.05, afford=True) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="dark-afford"):
        distance_sensed(0.0, afford=True)


def test_dark_reserve_shows_the_dark_plate_once_the_battery_lasts_only_the_walk_and_the_wait_there():
    # Experiment 148: a plate held dark 2 m ahead relights in 1000 s. With --dark-reserve 0.1 the senses show it below
    # what the walk (fast_reflex.WALK, 50 s of lying a metre: 100 s) and the wait left on arrival (1000 - 8 * 2 = 984 s)
    # take of a battery (2000 s of lying in a life of 600 s), plus 0.1: 0.642, rather than below --dark-fed's 0.9; the
    # teacher explores fed above that line rather than above --teach-explore-fed's 0.8.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed, args.teach_explore_fed = hidden, (0.9, 1), 0.8
    assert args.life == 600

    def senses(battery, reserve):
        args.dark_reserve = reserve
        teacher = planner2d.reflex_of(model, params, 1, args, teach=True)
        teacher.until[0, 0] = 1000.0
        teacher({"time": 0.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
                 "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
                 "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [[True]],
                 "truth": {"dock": np.array([[[2.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
        return float(teacher.sensed[0, 8]), float(teacher.tutor[0, 6])

    assert senses(0.6, None) == (1.0, 0.8) and senses(0.7, None) == (1.0, 0.8)
    assert senses(0.6, 0.1) == (1.0, pytest.approx(0.642))
    assert senses(0.7, 0.1) == (0.0, pytest.approx(0.642))
    args.dark_fed = None
    with pytest.raises(ValueError, match="dark-reserve"):
        senses(0.6, 0.1)


def test_lit_afford_hides_a_lit_plate_the_battery_lasts_no_walk_to_from_a_robot_lying_on_its_plate():
    # Experiment 148: lying on its plate held dark, a plate held lit 6 m away (fast_reflex.WALK, 50 s of lying a metre:
    # 300 s) is shown (at the distance sense's cap, 4 m) unless, with --lit-afford 0.05 (100 s of 2000 more), its
    # battery lasts less: at 0.19 (380 s) the senses show its own plate instead (hungry, --dark-fed), at 0.25 (500 s)
    # the lit one; awake, or lying off a plate, always the lit one. Priced at 75 s a metre (--lit-afford-price,
    # experiment 172) the walk takes 550 s: at 0.25 its own plate, at 0.28 (560 s) the lit one. So it does for a robot
    # whose gains learnt a forward gain 1.5 ** 0.5 times below --walk-gain's (experiment 186), and at 75 s a metre the
    # walk takes 775 s: at 0.38 (760 s) its own plate, at 0.39 (780 s) the lit one; at --walk-gain's own, as WALK.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, params = planner2d.Model(args.model, "cpu"), np.atleast_2d(planner2d.brain_params(args))

    def distance_sensed(battery, lit_afford, asleep=True, at=0.0, lit_price=None, walk_gain=None, slower=1.0):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=getattr(args, "hidden", None),
                                      dark_fed=(0.9, 1), lit_afford=lit_afford, lit_price=lit_price,
                                      walk_gain=walk_gain)
        agent.until[0, 0] = 1000.0
        agent.gain_sums[0, 0, 0] = agent.gain_sums[0, 1, 0] * 0.83 / slower ** 0.5
        agent({"time": 0.0, "pos": [[at, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "asleep": [float(asleep)],
               "charging": [0.0], "known": [[True, True]],
               "truth": {"dock": np.array([[[0.0, 0.0], [-6.0, 0.0]]]),
                         "normals": np.array([[[0.0, 1.0], [1.0, 0.0]]])}})
        return 4 * agent.sensed[0, 9]

    assert distance_sensed(0.19, None) == pytest.approx(4.0)
    assert distance_sensed(0.19, 0.05) == pytest.approx(0.0)
    assert distance_sensed(0.25, 0.05) == pytest.approx(4.0)
    assert distance_sensed(0.19, 0.05, asleep=False) == pytest.approx(4.0)
    assert distance_sensed(0.19, 0.05, at=0.5) == pytest.approx(4.0)
    assert distance_sensed(0.25, 0.05, lit_price=75.0) == pytest.approx(0.0)
    assert distance_sensed(0.28, 0.05, lit_price=75.0) == pytest.approx(4.0)
    with pytest.raises(ValueError, match="lit-afford-price"):
        distance_sensed(0.28, None, lit_price=75.0)
    assert distance_sensed(0.19, 0.05, walk_gain=0.83) == pytest.approx(0.0)
    assert distance_sensed(0.25, 0.05, walk_gain=0.83) == pytest.approx(4.0)
    assert distance_sensed(0.25, 0.05, walk_gain=0.83, slower=1.5) == pytest.approx(0.0)
    assert distance_sensed(0.28, 0.05, walk_gain=0.83, slower=1.5) == pytest.approx(4.0)
    assert distance_sensed(0.38, 0.05, lit_price=75.0, walk_gain=0.83, slower=1.5) == pytest.approx(0.0)
    assert distance_sensed(0.39, 0.05, lit_price=75.0, walk_gain=0.83, slower=1.5) == pytest.approx(4.0)
    with pytest.raises(ValueError, match="walk-gain"):
        distance_sensed(0.28, 0.05, walk_gain=0.0)


def test_dark_idle_shows_a_fed_robot_its_dark_plate_once_no_frontier_is_left():
    # Experiment 149: fed (0.7, not hungry), a robot knowing only a plate held dark 2 m ahead senses no food, frontier
    # or not; with --dark-idle, once every block is looked at (no frontier left) its senses show that plate, so it goes
    # back to wait there rather than lie down where it is.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))

    def senses(dark_idle, frontier_left):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, dark_idle=dark_idle)
        agent.until[0, 0] = 1000.0
        if not frontier_left:
            agent.looked[0], agent.counts[0] = 1.0, planner2d.BLOCK * planner2d.BLOCK
        agent({"time": 0.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [0.7], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [[True]],
               "truth": {"dock": np.array([[[2.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
        return float(agent.sensed[0, 8]), 4 * float(agent.sensed[0, 9]), float(agent.sensed[0, 17])

    assert senses(False, True) == (0.0, 0.0, 1.0)
    assert senses(False, False) == (0.0, 0.0, 0.0)
    assert senses(True, True) == (0.0, 0.0, 1.0)
    assert senses(True, False) == (1.0, pytest.approx(2.0), 0.0)
    with pytest.raises(ValueError, match="dark-idle"):
        planner2d.make_reflex(model, np.zeros((1, planner2d.reflex_size(hidden=hidden))), 1, args.life, hidden=hidden,
                              dark_idle=True)


def test_dark_hold_sets_how_long_the_memory_holds_a_plate_dark_at_its_first_miss():
    # Experiment 152: the memory held a plate found dark for the brain's own wait at the first miss (the teacher's:
    # 1200 s, the longest a plate emptied stays dark), so a robot waiting on one plate took the others for dark long
    # after they had relit. With --dark-hold 900 the first miss holds it 900 s; a miss after that, the brain's growth
    # times longer.
    from argparse import Namespace
    from spider import planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, params = planner2d.Model(args.model, "cpu"), np.atleast_2d(planner2d.brain_params(args))

    def lie(dark_hold, times):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=getattr(args, "hidden", None),
                                      keep_relight=True, dark_hold=dark_hold)
        until = []
        for t in times:
            # On the plate known at (1, 0), its tag facing west, the robot facing it and seeing no tag.
            agent({"time": float(t), "pos": [[1.0, 0.0]], "heading": [0.0], "temperature": [25.0],
                   "overheated": [0.0], "reading": [2.0], "battery": [0.9], "seen": [False], "bearing": [0.0],
                   "distance": [0.0], "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42,
                   "known": [[True]], "truth": {"dock": np.array([[[1.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
            until.append(agent.until[0, 0])
        return np.array(until), agent

    until, agent = lie(900.0, range(10))
    assert np.allclose(until, 900.0)
    until, agent = lie(900.0, list(range(10)) + [901])
    assert agent.misses[0, 0] == 2 and np.isclose(until[-1], 901 + 900 * np.exp(agent.growth[0]))
    with pytest.raises(ValueError, match="dark-hold"):
        lie(0.0, [0])


def test_dark_lasts_has_the_teacher_explore_rather_than_wait_for_a_relight_its_battery_does_not_last():
    # Experiment 150's deaths: hungry, the robot lay down on a plate held dark whose relight its memory expected after
    # its battery would run out. With --dark-lasts 0, while a frontier is left, the senses hide a plate held dark whose
    # walk (fast_reflex.WALK, 50 s of lying a metre) and wait left on arrival its battery (2000 s of lying in a life of
    # 600 s) does not last: 2 m ahead, relighting in 1000 s, 100 + 984 = 1084 s, so at 0.5 (1000 s) the teacher aims
    # at the frontier, at 0.6 (1200 s) at the plate, and with --dark-lasts 0.1 (200 s more) at the frontier again;
    # with no frontier left, at the plate. Lying on that plate at 0.45 (900 s of a 1000-s wait) it gets up to explore;
    # without --dark-lasts it lies on.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import AIM_DARK, AIM_FRONTIER
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed, args.keep_relight = hidden, (0.9, 1), True
    assert args.life == 600

    def teacher(battery, lasts, frontier_left=True, lying=False):
        args.dark_lasts = lasts
        agent = planner2d.reflex_of(model, params, 1, args, teach=True)
        agent.until[0, 0] = 1000.0
        agent.tutor[0, 0] = 10.0
        if not frontier_left:
            agent.looked[0], agent.counts[0] = 1.0, planner2d.BLOCK * planner2d.BLOCK
        agent({"time": 0.0, "pos": [[2.0 if lying else 0.0, 0.0]], "heading": [0.0], "temperature": [25.0],
               "overheated": [0.0], "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0],
               "distance": [0.0], "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42,
               "asleep": [float(lying)], "charging": [0.0], "known": [[True]],
               "truth": {"dock": np.array([[[2.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
        return agent

    assert teacher(0.5, None).aim[0, 2] == AIM_DARK
    assert teacher(0.5, 0.0).aim[0, 2] == AIM_FRONTIER
    assert teacher(0.6, 0.0).aim[0, 2] == AIM_DARK
    assert teacher(0.6, 0.1).aim[0, 2] == AIM_FRONTIER
    assert teacher(0.5, 0.0, frontier_left=False).aim[0, 2] == AIM_DARK
    assert teacher(0.45, None, lying=True).taught[0, 3] > 0
    assert teacher(0.45, 0.0, lying=True).taught[0, 3] < 0
    args.dark_fed = None
    with pytest.raises(ValueError, match="dark-lasts"):
        teacher(0.5, 0.0)


def test_dark_early_has_a_robot_that_lasts_no_wait_check_a_plate_held_dark_long_enough_to_have_relit():
    # Experiment 164: the memory holds a plate emptied dark for the world's longest dark time (1200 s here, as the
    # teacher's), so lying down with no plate held lit the teacher learnt of the relight too late to walk there and
    # died (experiment 159's films). With --dark-early 600, 700 s after the plate 2 m ahead was emptied, its battery
    # (2000 s of lying in a life of 600 s) lasting not the walk (fast_reflex.WALK, 50 s of lying a metre: 100 s) and
    # the wait left on arrival (1200 - 700 - 16 = 484 s), its senses show that plate though not hungry: at 0.25
    # (500 s) the teacher makes for it, getting up where it lay. At 0.35 (700 s), or with --dark-early 900, or with
    # another plate held dark 1 m away whose walk and wait (50 + 12 s) it lasts, they do not, and it lies on.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import AIM_EARLY, AIM_NONE
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed, args.keep_relight, args.dark_hold = hidden, None, True, 1200.0
    assert args.life == 600

    def teacher(battery, early, lying=False, other=False):
        args.dark_early = early
        agent = planner2d.reflex_of(model, params, 1, args, teach=True)
        agent.until[0, 0], agent.until[0, 1] = 1200.0, 720.0
        agent.tutor[0, 0] = 10.0
        agent.looked[0], agent.counts[0] = 1.0, planner2d.BLOCK * planner2d.BLOCK
        agent({"time": 700.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "asleep": [float(lying)],
               "charging": [0.0], "known": [[True, other]],
               "truth": {"dock": np.array([[[2.0, 0.0], [0.0, 1.0]]]),
                         "normals": np.array([[[-1.0, 0.0], [0.0, -1.0]]])}})
        return agent

    assert teacher(0.25, None).aim[0, 2] == AIM_NONE
    agent = teacher(0.25, 600.0)
    assert agent.aim[0, 2] == AIM_EARLY and 4 * agent.sensed[0, 9] == pytest.approx(2.0)
    assert teacher(0.35, 600.0).aim[0, 2] == AIM_NONE
    assert teacher(0.25, 900.0).aim[0, 2] == AIM_NONE
    assert teacher(0.25, 600.0, other=True).aim[0, 2] == AIM_NONE
    assert teacher(0.25, None, lying=True).taught[0, 3] > 0
    assert teacher(0.25, 600.0, lying=True).taught[0, 3] < 0
    with pytest.raises(ValueError, match="dark-early"):
        teacher(0.25, -1.0)


def test_dark_last_has_a_robot_dying_on_its_plate_walk_last_to_the_plate_held_dark_expected_to_relight_soonest():
    # Experiment 198: lying on the plate it emptied last, whose relight its memory expects after its battery runs
    # out, the teacher died waiting, though the plate it would walk to last was lit on arrival in 23 of 25. Lying on
    # plate 0 at 700 s, held dark till 1200 s, with plate 1 held dark till 900 s and 2.24 m away (fast_reflex.WALK, 50 s
    # of lying a metre: 112 s), with --dark-last 0.05 (100 s of lying in a battery of 2000 s) it gets up at 0.08 (160
    # s: 48 s to spare), and the senses show plate 1 as it walks there, till it lies down again. At 0.12 (128 s to
    # spare), at 0.05 (short of the walk), lasting its own plate's wait, or its own plate relighting first, it lies on.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import AIM_LAST
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed, args.keep_relight = hidden, None, True
    assert args.life == 600

    def seen(agent, now, pos, battery, lying):
        agent({"time": now, "pos": [pos], "heading": [math.pi], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "asleep": [float(lying)],
               "charging": [0.0], "known": [[True, True]],
               "truth": {"dock": np.array([[[2.0, 0.0], [0.0, 1.0]]]),
                         "normals": np.array([[[-1.0, 0.0], [0.0, -1.0]]])}})
        return agent

    def teacher(battery, last, own=1200.0, other=900.0):
        args.dark_last = last
        agent = planner2d.reflex_of(model, params, 1, args, teach=True)
        agent.until[0, 0], agent.until[0, 1] = own, other
        agent.tutor[0, 0] = 10.0
        agent.looked[0], agent.counts[0] = 1.0, planner2d.BLOCK * planner2d.BLOCK
        return seen(agent, 700.0, [2.0, 0.0], battery, True)

    agent = teacher(0.08, 0.05)
    assert agent.aim[0, 2] == AIM_LAST and agent.taught[0, 3] < 0
    assert 4 * agent.sensed[0, 9] == pytest.approx(math.sqrt(5.0))
    seen(agent, 701.0, [1.0, 0.5], 0.075, False)
    assert agent.aim[0, 2] == AIM_LAST and 4 * agent.sensed[0, 9] == pytest.approx(math.sqrt(1.25))
    seen(agent, 702.0, [0.0, 1.0], 0.07, True)
    assert agent.aim[0, 2] != AIM_LAST
    for battery, last, own, other in ((0.08, None, 1200.0, 900.0), (0.12, 0.05, 1200.0, 900.0),
                                      (0.05, 0.05, 1200.0, 900.0), (0.08, 0.05, 800.0, 750.0),
                                      (0.08, 0.05, 1200.0, 1300.0)):
        agent = teacher(battery, last, own, other)
        assert agent.aim[0, 2] != AIM_LAST and agent.taught[0, 3] > 0, (battery, last, own, other)
    with pytest.raises(ValueError, match="dark-last"):
        teacher(0.08, -0.05)


def test_dark_last_relight_has_the_last_walk_take_each_plate_to_relight_its_shortest_dark_time_after_found_dark():
    # Experiment 202: of 17 deaths asleep, the plate the robot lay on would have relit in time in 12, but 13 set out
    # on a last walk by the memory's wait (1200 s at a first miss, 1620 s at a second: the world's longest dark time).
    # With --dark-last-relight 600 the last walk takes each plate held dark to relight 600 s after the memory found it
    # dark. Lying on plate 0 at 700 s, found dark at 400 s, with plate 1 2.24 m away (fast_reflex.WALK, 50 s of lying a
    # metre: 112 s) found dark at 0 s, with --dark-last 0.2 (400 s of lying in a battery of 2000 s: 288 s to spare) it
    # gets up by the memory (plate 0 held dark till 1600 s, plate 1 till 1200 s), but with 600 it lies on, its own
    # plate expected at 1000 s, within its battery. Plate 1 found dark a second time at 100 s (held till 1720 s, after
    # its own), at 0.08 (160 s: 48 s to spare of --dark-last 0.05) it lies on by the memory, but with 600 it walks
    # there, expected at 700 s, before its own.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import AIM_LAST
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed, args.keep_relight = hidden, None, True

    def teacher(battery, last, relight, misses):
        args.dark_last, args.dark_last_relight = last, relight
        agent = planner2d.reflex_of(model, params, 1, args, teach=True)
        agent.regrow[0], agent.growth[0] = 1200.0 / math.exp(0.3), 0.3
        agent.misses[0, 0], agent.misses[0, 1] = 1.0, misses
        agent.until[0, 0] = 400.0 + 1200.0
        agent.until[0, 1] = (0.0 if misses == 1 else 100.0) + agent.regrow[0] * math.exp(0.3 * misses)
        agent.tutor[0, 0] = 10.0
        agent.looked[0], agent.counts[0] = 1.0, planner2d.BLOCK * planner2d.BLOCK
        agent({"time": 700.0, "pos": [[2.0, 0.0]], "heading": [math.pi], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "asleep": [1.0],
               "charging": [0.0], "known": [[True, True]],
               "truth": {"dock": np.array([[[2.0, 0.0], [0.0, 1.0]]]),
                         "normals": np.array([[[-1.0, 0.0], [0.0, -1.0]]])}})
        return agent

    def walks(agent):
        return agent.aim[0, 2] == AIM_LAST and agent.taught[0, 3] < 0

    def lies(agent):
        return agent.aim[0, 2] != AIM_LAST and agent.taught[0, 3] > 0

    assert walks(teacher(0.2, 0.2, None, 1))
    assert lies(teacher(0.2, 0.2, 600.0, 1))
    assert lies(teacher(0.08, 0.05, None, 2))
    agent = teacher(0.08, 0.05, 600.0, 2)
    assert walks(agent) and 4 * agent.sensed[0, 9] == pytest.approx(math.sqrt(5.0))
    with pytest.raises(ValueError, match="dark-last-relight"):
        teacher(0.08, None, 600.0, 2)


def test_dark_reserve_any_has_a_robot_holding_no_plate_lit_turn_back_to_wait_at_any_count_of_plates_known():
    # Experiment 202's films: 11 of 17 deaths asleep got up from a plate that had just run out under them to explore,
    # knowing fewer plates than it explores hungry until, or fed, and came back to a plate held dark with less battery
    # than its wait. With --dark-reserve-any 0.05, holding no plate lit, below the walk (fast_reflex.WALK, 50 s of
    # lying a metre) to the nearest plate held dark, 2 m ahead (100 s), and the wait there (1000 - 16 s on arrival)
    # plus 0.05 of its battery (2000 s of lying): 0.592, the senses show that plate though it knows only that one, so
    # that at 0.55 the teacher makes for it rather than the frontier; at 0.65, without the flag, or holding a plate lit
    # (hidden by --lit-explore 0 while a frontier is left), it explores on.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import AIM_DARK, AIM_FRONTIER
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed, args.keep_relight, args.lit_explore = hidden, None, True, 0.0

    def teacher(battery, reserve, lit=False):
        args.dark_reserve_any = reserve
        agent = planner2d.reflex_of(model, params, 1, args, teach=True)
        agent.until[0, 0] = 1000.0
        agent.tutor[0, 0] = 10.0
        agent({"time": 0.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "asleep": [0.0],
               "charging": [0.0], "known": [[True, lit]],
               "truth": {"dock": np.array([[[2.0, 0.0], [0.0, 3.0]]]),
                         "normals": np.array([[[-1.0, 0.0], [0.0, -1.0]]])}})
        return agent

    assert teacher(0.55, None).aim[0, 2] == AIM_FRONTIER
    assert teacher(0.55, 0.05).aim[0, 2] == AIM_DARK
    assert teacher(0.65, 0.05).aim[0, 2] == AIM_FRONTIER
    assert teacher(0.55, 0.05, lit=True).aim[0, 2] == AIM_FRONTIER
    with pytest.raises(ValueError, match="dark-reserve-any"):
        teacher(0.55, -0.05)


def test_know_relight_has_the_memory_hold_each_plate_it_knows_truly_dark_till_its_true_relight():
    # Experiment 206's oracle: with --know-relight the memory holds each plate it knows that is truly dark till its
    # true relight (the world's truth's relight, 0 if lit), and of those lit keeps its own hold. Lying on plate 0 at
    # 700 s with plate 1 2.24 m away (fast_reflex.WALK, 50 s of lying a metre: 112 s), at 0.2 (400 s of lying) with
    # --dark-last 0.2, held dark till 1600 s by its memory and plate 1 till 1200 s, it gets up for a last walk, but
    # knowing its own relights at 1000 s, within its battery, it lies on. At 0.08 (160 s: 48 s to spare of --dark-last
    # 0.05), held dark till 1200 s and plate 1 till 1720 s, after its own, it lies on, but knowing plate 1 relights at
    # 750 s, before its own (1600 s), it walks there; with plate 1 truly lit, held dark by its memory, it lies on.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import AIM_LAST
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed, args.keep_relight = hidden, None, True

    def teacher(battery, last, own, other, relight=None):
        args.dark_last, args.know_relight = last, relight is not None
        agent = planner2d.reflex_of(model, params, 1, args, teach=True)
        agent.until[0, 0], agent.until[0, 1] = own, other
        agent.tutor[0, 0] = 10.0
        agent.looked[0], agent.counts[0] = 1.0, planner2d.BLOCK * planner2d.BLOCK
        truth = {"dock": np.array([[[2.0, 0.0], [0.0, 1.0]]]), "normals": np.array([[[-1.0, 0.0], [0.0, -1.0]]])}
        if relight is not None:
            truth["relight"] = np.array([relight])
        agent({"time": 700.0, "pos": [[2.0, 0.0]], "heading": [math.pi], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [battery], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "asleep": [1.0],
               "charging": [0.0], "known": [[True, True]], "truth": truth})
        return agent

    def walks(agent):
        return agent.aim[0, 2] == AIM_LAST and agent.taught[0, 3] < 0

    def lies(agent):
        return agent.aim[0, 2] != AIM_LAST and agent.taught[0, 3] > 0

    assert walks(teacher(0.2, 0.2, 1600.0, 1200.0))
    agent = teacher(0.2, 0.2, 1600.0, 1200.0, [1000.0, 1100.0])
    assert lies(agent) and list(agent.until[0, :2]) == [1000.0, 1100.0]
    assert lies(teacher(0.08, 0.05, 1200.0, 1720.0))
    agent = teacher(0.08, 0.05, 1200.0, 1720.0, [1600.0, 750.0])
    assert walks(agent) and 4 * agent.sensed[0, 9] == pytest.approx(math.sqrt(5.0))
    agent = teacher(0.08, 0.05, 1200.0, 1720.0, [1600.0, 0.0])
    assert lies(agent) and list(agent.until[0, :2]) == [1600.0, 1720.0]


def test_lit_explore_has_the_fed_teacher_explore_while_its_battery_reaches_a_frontier_with_some_to_spare():
    # Experiment 167: dying, the teacher knew a median 3 of its 6 to 7 plates, as fed it explored only once no plate it
    # knew was lit. With --lit-explore 0.7, while a frontier is left that its battery (2000 s of lying in a life of
    # 600 s) reaches with 0.7 to spare (fast_reflex.WALK, 50 s of lying a metre as the crow flies), the senses hide
    # the plate held lit 2 m ahead: at 0.9 the teacher aims at the frontier, at 0.6 at the plate, and just below the
    # spare plus the walk to the frontier at the plate too; so too with no frontier left, or without the flag. Lying on
    # that plate (its tag seen), its charge stopped, at 0.9 it gets up to explore; without the flag, or charging, it
    # lies on.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import AIM_FRONTIER, AIM_PLATE, CAMERA_X, WALK
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed, args.teach_explore_fed = hidden, None, 0.5
    assert args.life == 600

    def teacher(battery, spare, frontier_left=True, lying=False, charging=False):
        args.lit_explore = spare
        agent = planner2d.reflex_of(model, params, 1, args, teach=True)
        agent.tutor[0, 0] = 10.0
        if not frontier_left:
            agent.looked[0], agent.counts[0] = 1.0, planner2d.BLOCK * planner2d.BLOCK
        agent({"time": 0.0, "pos": [[2.0 if lying else 0.0, 0.0]], "heading": [0.0], "temperature": [25.0],
               "overheated": [0.0], "reading": [2.0], "battery": [battery], "seen": [lying], "bearing": [0.0],
               "distance": [0.42 - CAMERA_X if lying else 0.0], "which": [0 if lying else -1], "normal": [[-1.0, 0.0]],
               "alive": [True], "dock_out": 0.42, "asleep": [float(lying)], "charging": [float(charging)],
               "known": [[True]],
               "truth": {"dock": np.array([[[2.0, 0.0]]]), "normals": np.array([[[-1.0, 0.0]]])}})
        return agent

    assert teacher(0.9, None).aim[0, 2] == AIM_PLATE
    agent = teacher(0.9, 0.7)
    assert agent.aim[0, 2] == AIM_FRONTIER and agent.flags[26] == 2000
    least = 0.7 + WALK * np.hypot(*agent.goal[0]) / 2000
    assert teacher(least + 0.002, 0.7).aim[0, 2] == AIM_FRONTIER
    assert teacher(least - 0.002, 0.7).aim[0, 2] == AIM_PLATE
    assert teacher(0.6, 0.7).aim[0, 2] == AIM_PLATE
    assert teacher(0.9, 0.7, frontier_left=False).aim[0, 2] == AIM_PLATE
    assert teacher(0.9, None, lying=True).taught[0, 3] > 0
    assert teacher(0.9, 0.7, lying=True).taught[0, 3] < 0
    assert teacher(0.9, 0.7, lying=True, charging=True).taught[0, 3] > 0
    with pytest.raises(ValueError, match="lit-explore"):
        teacher(0.9, -0.1)


def test_explore_patience_quiets_the_frontier_after_metres_walked_for_it_without_a_new_plate():
    # Experiment 153: fed, the teacher explored on long after its memory knew every plate (79 m in flat 5's 2000104).
    # With --explore-patience 2 1, a robot knowing one plate (held dark, so its way goes for the frontier) senses the
    # frontier after 1.5 m walked for it, not after 2.5 m; a plate learnt (lit, so its way goes for it) brings it
    # back. Knowing fewer plates than asked (3), or without patience, it senses the frontier all along.
    from argparse import Namespace
    from spider import planner2d
    from spider.fast_reflex import AIM_FRONTIER, AIM_NONE, AIM_PLATE
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))

    def frontier(patience):
        agent = planner2d.make_reflex(model, params, 1, args.life, hidden=hidden, patience=patience)
        agent.until[0, 0] = 1e4
        sensed = []
        for x, tag in ((0.0, -1), (1.5, -1), (2.5, -1), (2.5, 1)):
            agent({"time": 0.0, "pos": [[x, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
                   "reading": [2.0], "battery": [0.7], "seen": [tag >= 0], "bearing": [0.0], "distance": [1.0],
                   "which": [tag], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "known": [[True]],
                   "truth": {"dock": np.array([[[-3.0, 0.0]]]), "normals": np.array([[[1.0, 0.0]]])}})
            sensed.append((float(agent.sensed[0, 17]), int(agent.aim[0, 2])))
        return sensed

    F, N, P = AIM_FRONTIER, AIM_NONE, AIM_PLATE
    assert frontier((2.0, 1)) == [(1.0, F), (1.0, F), (0.0, N), (1.0, P)]
    assert frontier((2.0, 3)) == [(1.0, F)] * 3 + [(1.0, P)]
    assert frontier(None) == [(1.0, F)] * 3 + [(1.0, P)]
    with pytest.raises(ValueError, match="explore-patience"):
        planner2d.make_reflex(model, np.zeros((1, planner2d.reflex_size(hidden=hidden))), 1, args.life, hidden=hidden,
                              patience=(2.0, 1))


def test_a_brain_without_its_runs_args_refuses_to_run(tmp_path):
    # A champion copied without its run's args.json would run in the defaults' world (scored as another brain).
    from argparse import Namespace
    from spider import planner2d
    brain = tmp_path / "champion.npz"
    brain.write_bytes(Path(ROOT, FLAT).read_bytes())
    with pytest.raises(FileNotFoundError, match="args.json"):
        planner2d.settings(str(brain), Namespace(brain=str(brain), device="cpu"))


def test_digest_teacher_goes_round_to_a_plate_behind_a_wall():
    # Its plate 1 m ahead on the other side of a wall (its tag faces the robot's way back), the way leading left: it
    # follows the way rather than squaring on to the plate through the wall.
    from spider.fast_reflex import teach, tutor_state
    x, out = np.zeros(31), np.zeros(4)
    x[8], x[9], x[10], x[11], x[12] = 1.0, 1.0 / 4, np.sin(0.2), np.cos(0.2), 0.9
    x[1], x[21], x[22], x[23] = 1.0, 1.0, 0.0, 2.5 / 4
    teach(x, 21, 29, tutor_state(1)[0], out)
    assert out[0] > 0.5 and out[1] == 0.0 and out[3] < 0


def test_a_dark_mat_seen_marks_a_known_plate_again_where_it_is_seen():
    # Experiment 221 (forage2d.MATS_DARK): a plate the robot knows is marked where its dark mat is seen; one it does
    # not know stays unknown (a dark mat is not food until it has been seen lit).
    from types import SimpleNamespace
    from spider.fast_reflex import CAMERA_X, TAG_LIMIT, FastReflex
    food, known = np.zeros((2, TAG_LIMIT, 3)), np.zeros((2, TAG_LIMIT), bool)
    food[0, 1] = [5.0, 5.0, 0.3]
    known[0, 1] = True
    me = SimpleNamespace(food=food, known=known)
    FastReflex.remark(me, dict(pos=np.array([[1.0, 0.0], [0.0, 0.0]]), heading=np.array([math.pi / 2, 0.0]),
                               mat_which=np.array([1, 2]), mat_bearing=np.array([-math.pi / 2, 0.0]),
                               mat_distance=np.array([1.5, 1.0])))
    assert np.allclose(food[0, 1], [1.0 + 1.5, CAMERA_X, 0.3])
    assert not known[1].any() and not food[1].any()


def test_sticky_walls_keep_a_wall_the_rays_see_through_but_not_one_the_body_stands_on(monkeypatch):
    # Experiment 222: with SPIDER_STICKY_WALLS a ray's free floor leaves a cell held as an obstacle just above
    # OBSTACLE; the body standing on one clears it. The sonar reads 2 m ahead: a wall drawn at 1 m and one under the
    # robot, both just above OBSTACLE, go free without the knob; with it the one at 1 m stays.
    from argparse import Namespace
    from spider import fast_reflex, planner2d
    args = planner2d.settings(FLAT, Namespace(brain=FLAT, device="cpu"))
    model, hidden = planner2d.Model(args.model, "cpu"), 4
    params = np.zeros((1, planner2d.reflex_size(True, True, hidden=hidden, near=True, sleep=True)))
    args.hidden, args.dark_fed = hidden, None
    ahead, under = fast_reflex.cell(1.0, 0.0)[0], fast_reflex.cell(0.0, 0.0)[0]

    def after(sticky):
        monkeypatch.setattr(fast_reflex, "STICKY_WALLS", sticky)
        agent = planner2d.reflex_of(model, params, 1, args, teach=True)
        agent.grid[0, ahead] = agent.grid[0, under] = planner2d.OBSTACLE + 0.1
        agent({"time": 10.0, "pos": [[0.0, 0.0]], "heading": [0.0], "temperature": [25.0], "overheated": [0.0],
               "reading": [2.0], "battery": [0.9], "seen": [False], "bearing": [0.0], "distance": [0.0],
               "which": [-1], "normal": [[-1.0, 0.0]], "alive": [True], "dock_out": 0.42, "asleep": [0.0],
               "charging": [0.0], "known": [[False, False]],
               "truth": {"dock": np.array([[[5.0, 5.0], [6.0, 6.0]]]),
                         "normals": np.array([[[-1.0, 0.0], [0.0, -1.0]]])}})
        return float(agent.grid[0, ahead]), float(agent.grid[0, under])

    assert all(v <= planner2d.OBSTACLE for v in after(False))
    ahead_kept, under_kept = after(True)
    assert ahead_kept > planner2d.OBSTACLE and under_kept <= planner2d.OBSTACLE
