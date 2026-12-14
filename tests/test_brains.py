"""Pins the brains' behaviour and catches what breaks it: python -m pytest tests (a few minutes). Each run is in a
process of its own (tests/run_brain.py): the map's size is fixed when spider is imported. A pinned number that changes
means the behaviour changed: if that was meant, pin the new number in the same commit; if not (a bug, a stale numba
cache on one machine), find why before running experiments."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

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
    ("oracle-sonar-settled", {}),
    (FLAT, {"occlude": True}), (FLAT, {"occlude": True, "camera_walls": True})])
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


@pytest.mark.parametrize("occlude", [False, True])
def test_fast_reflex_matches_torch(occlude):
    fast, torch = run(None, what="parity", brain=SQUARE, seconds=300, seeds=list(range(2000000, 2000004)),
                      set={"occlude": occlude})
    assert fast == pytest.approx(torch, abs=0.01)


def test_map_follows_path():
    # A map built for another size (a stale numba cache) puts its free cells metres off the path.
    assert run("worlds/flat.json", what="map", brain=FLAT, seconds=60, seeds=[2000003]) < 2.0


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


FLAT_PIN = [12.650000000001734, 10.481754268590462]
ORACLE_PIN = [9.016666666667573]
