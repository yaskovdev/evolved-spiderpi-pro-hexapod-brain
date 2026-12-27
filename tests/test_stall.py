"""robot/stall.py's stall flag and live_brain's pose held and rewound: python -m pytest tests/test_stall.py (seconds)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "robot"))
import live_brain  # noqa: E402
import stall  # noqa: E402


def feed(detector, seconds, spread, forward=1.0, start=0.0):
    """25 Hz of a pitch rate nodding with the given spread (°/s); returns the flags."""
    return [detector.add(start + k * 0.04, spread * math.sqrt(2) * math.sin(k * 0.04 * 2 * math.pi * 1.3), forward)
            for k in range(round(seconds * 25))]


def test_a_calm_pitch_under_a_forward_command_is_a_stall_once_the_window_is_full_and_a_nodding_one_is_not():
    d = stall.Stall()
    assert not any(feed(d, 5, 11.0))
    flags = feed(d, 4, 5.0, start=5.0)
    # Found once the calm fills the window, not before.
    assert not any(flags[:round(0.5 * 25)]) and all(flags[round(2.1 * 25):])
    assert d.spread == pytest.approx(5.0, rel=0.1)
    assert not feed(d, 3, 11.0, start=9.0)[-1]


def test_treading_or_turning_calm_is_no_stall_and_dropping_the_forward_command_starts_the_window_anew():
    d = stall.Stall()
    assert not any(feed(d, 4, 5.0, forward=0.0))
    flags = feed(d, 3, 5.0, start=4.0)
    assert not any(flags[:round(1.5 * 25)]) and flags[-1]


def test_a_found_stall_holds_the_pose_and_rewind_takes_back_the_last_seconds_walk():
    pose = live_brain.Pose()
    for k in range(5):
        pose.walked((0.0, 1.0, 0.0), 0.0, 0.0, 1.0, now=k + 1.0)
    moves = [m[2][0] for m in pose.steps]
    at = pose.pos.copy()
    pose.rewind(5.0, 2.5)
    assert pose.pos[0] == pytest.approx(at[0] - moves[4] - moves[3] - 0.5 * moves[2])
    assert pose.pos[1] == pytest.approx(0.0) and not pose.steps
