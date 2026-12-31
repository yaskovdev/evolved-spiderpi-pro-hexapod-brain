import numpy as np
import pytest

from robot import early_audit, early_report, early_routes, early_trial, return_scan, transport_trial


def test_extended_view_clock_keeps_the_delays_and_permanent_masks_past_the_flat_world_deadline():
    key = next(early_trial.keys())
    samples = np.arange(210).reshape(105, 2) / 500
    old = transport_trial.clocks(samples, key[2], "mid")
    extended = transport_trial.clocks(samples, key[2], "mid", seconds=early_trial.SECONDS)
    for a, b in zip(old, extended, strict=True):
        np.testing.assert_array_equal(a, b[:len(a)])
    room = early_trial.scene(key)
    _, _, mask, ghost = early_trial.prior.draw(key[2], key[1])
    assert room.ghost[63, 0] == ghost and room.hidden[63, 0] == mask.all()
    np.testing.assert_array_equal(room.missed_posts[0], mask)


def test_fixed_offsets_keep_the_endpoint_even_when_the_original_sonar_detour_was_nonzero():
    points = np.array([[.5, .05, .3], [1., .1, .3]])
    reference = return_scan.Scan("region", None)
    fixed = early_routes.Fixed(None, "wide+72")
    for scan in (reference, fixed):
        scan.distance[0], scan.intrusion, scan.axis[0] = 1., .18, .73
    assert reference.choose(0, points) < 0.
    assert fixed.choose(0, points) == .72
    assert fixed.goal == reference.goal != 0
    np.testing.assert_array_equal(fixed.shift, reference.shift)
    np.testing.assert_array_equal(fixed.axis, reference.axis)


@pytest.mark.parametrize("side", [-1., 1.])
def test_crossings_interpolate_the_first_pass_and_keep_a_row_together_after_it_crosses_the_axis(side):
    posts = np.array([[.5, .2], [.8, -.03], [.6, -.4], [.9, -.5]]) * [1., side]
    q = np.array([[0., 0.], [1., .6], [0., 0.], [1., -.8]]) * [1., side]
    actual = early_audit.crossings(q, posts)
    assert actual["crossing"] == "near"
    assert actual["side0"] == pytest.approx(.1)
    assert actual["side1"] == pytest.approx(.51)
    q[1, 1] = -.3 * side
    assert early_audit.crossings(q, posts)["crossing"] == "between"
    assert early_audit.crossings(q[:1], posts)["crossing"] == "partial"


def test_one_clean_action_per_room_is_not_necessarily_one_shared_action_or_a_wide_rescue():
    miss = dict(clean="0", touch="1", seconds="40", bend="0.0")
    clean = dict(miss, clean="1", touch="0", seconds="45", audit=dict(crossing="near"))
    paths = ("straight", "wide+60")
    a = early_report.opportunities({"spinhold": miss, "straight": clean, "wide+60": miss}, paths)
    b = early_report.opportunities({"spinhold": miss, "straight": miss, "wide+60": clean}, paths)
    assert b["wide_only"] and b["wide_outside"] and b["possible"] and not b["possible40"]
    assert early_report.shared(a, b, True)["disjoint"]
    c = early_report.opportunities({"spinhold": miss, "straight": clean, "wide+60": clean}, paths)
    assert not c["wide_only"] and early_report.shared(b, c, False)["common"] == "wide+60"
    none = early_report.opportunities({"spinhold": dict(miss, bend="")}, paths)
    assert not none["departed"] and not none["possible"]
    assert not early_report.shared(none, c, False)["disjoint"]


@pytest.mark.parametrize("seconds,asked,done", [(36, 1, 1), (40, 1, 0), (41, 0, 0)])
def test_a_landing_request_before_the_old_deadline_may_finish_after_it(seconds, asked, done):
    ref = dict(clean="1", touch="0", seconds=str(seconds), bend="0.0")
    options = early_report.opportunities({"spinhold": ref}, ())
    assert (options["possible40"], options["done40"]) == (asked, done)
