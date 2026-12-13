"""spider.ppo's policy is the reflex: its weights round-trip exactly, it decides as the reflex does (the same fitness),
and its rewards sum to the fitness, with and without its noise."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_ppo_policy_is_the_reflex():
    env = dict(os.environ, PYTHONPATH=str(ROOT), SPIDER_FLAT="worlds/flat.json")
    done = subprocess.run([sys.executable, "-m", "spider.ppo", "check", "--init", "tests/brains/flat-reflex/champion.npz",
                           "--seconds", "120"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["params_error"] == 0.0
    assert got["hidden_error"] < 1e-12
    assert got["exported"] == got["reflex"]
    assert got["reward_sum"] == pytest.approx(got["exported"], abs=1e-9)
    assert got["noisy_reward_sum"] == pytest.approx(got["noisy"], abs=1e-9)
    assert got["noisy"] != got["reflex"]
