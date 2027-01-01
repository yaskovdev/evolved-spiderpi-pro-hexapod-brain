import numpy as np
import pytest

from robot import calibration_audit as audit
from robot.calibration_channels import stamp


def test_lost_and_new_routes_do_not_cancel_or_mask_changed_commands():
    same = dict(command=np.zeros((2, 3)), target=np.full((1, 2), np.nan))
    step = dict(same, command=np.array([[0., .08, 0.], [0., 0., 0.]]))
    old = {"left0": same, "turn": same, "right1": step}
    new = {"right1": same, "turn": same, "left2": step}
    commands, targets = audit.compare("delivered", old, new, ("command", "target"), arrays=True)
    assert (commands["missing"], commands["added"], commands["paired"], commands["changed"]) == (1, 1, 2, 1)
    assert not targets["changed"]


def test_a_brief_load_does_not_count_as_a_requested_hit_or_a_valid_standing_control():
    row = dict(stop="timeout", arm="straight", walking_ms="2", lowering_ms="0", loaded="0", clean="0",
               hit="0", obstacle="", touch="0", contact_s="0", first_s="")
    assert audit.events(row)["any_load"] == 1
    for change in (dict(hit="1"), dict(stop="still", arm="still"), dict(first_s="0.0")):
        with pytest.raises(ValueError, match="contact or landing"):
            audit.events(dict(row, **change))


def test_channel_comparison_ignores_missing_reading_bits_but_not_a_changed_command():
    observed = np.array([0., np.nan, .25])
    same = np.array([-0., -np.nan, .25])
    assert stamp(observed) == stamp(same)
    assert np.signbit(same[0])
    same[-1] = np.nextafter(.25, 1.)
    assert stamp(observed) != stamp(same)
    assert stamp(observed) != stamp(observed[None, :])


def test_reusing_forecasts_rejects_swapped_labels_even_with_identical_totals():
    from robot.calibration_report import require_same

    miss = dict(touch="0", hit="0", clean="0", any_load=0, contact_s="0")
    brief = dict(miss, any_load=1)
    old = {"left": miss, "right": brief}
    require_same(old, {"right": brief, "left": miss}, audit.LABELS)
    for new in ({"right": miss, "left": brief}, {"right": brief, "other": miss}):
        with pytest.raises(ValueError, match="refit"):
            require_same(old, new, audit.LABELS)
