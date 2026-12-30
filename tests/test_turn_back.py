import numpy as np
import pytest

from robot import common_route_report as old, turn_back_report as report, turn_back_trial as trial
from spider import sonar_route


@pytest.mark.parametrize("fraction", [1., .5, 0., -.5])
def test_second_offset_changes_only_after_the_first_waypoint_and_finishes_at_the_same_aim(fraction):
    def follow(target, leg, **kw):
        return sonar_route.follow(target, 0., 1., .24, leg, (1., 1., 1.), **kw)

    start = (1., 0.)
    assert follow(start, 0, second_fraction=fraction) == follow(start, 0)
    first = (.75, -.24)
    assert follow(first, 0)[0][1:] == (.5, 0.)
    command, leg = follow(first, 0, second_fraction=fraction)
    assert leg == 1
    np.testing.assert_allclose(command[1:], [.5, .24 * (fraction - 1.)])
    last = (.25, -.24 * fraction)
    assert follow(last, 1, second_fraction=fraction) == follow(last, 2)


def test_first_waypoint_is_in_the_original_axis_not_the_current_body_frame():
    trace = dict(action=np.zeros((100, 4)), decision=np.zeros((3, 18)), signal=np.zeros((21, 6)))
    trace["action"][:25, 3] = 1.
    trace["decision"][:, 0] = [25, 50, 75]
    trace["decision"][:, 11:13] = [[1., 0.], [.75, -.24], [-.24, -.75]]
    trace["signal"][10:, 2] = np.pi / 2
    assert report.handoff(trace, .24) == 75
    assert report.handoff(trace, -.24) is None


def test_extension_does_not_select_a_good_route_with_the_wrong_first_displacement():
    common = dict(walk="a1", goal="0", used="23", scan_s="5", gap="7", intrusion_cm="0",
                  offset=".15", hidden="0", ghost="1")
    g = dict(still=dict(touch="0", loaded="0"), simple=dict(walk="a1"),
             residual=dict(common, bend="0.24", clean="0", touch="1"))
    paths = {f"path{i}": dict(common, bend=str(b), clean="0", touch="1")
             for i, b in enumerate(sonar_route.OFFSETS)}
    rows = [dict(common, rule=rule, bend=str(b), arm=f"{rule}{i}", exit_cm=str(100 * b * f),
                 clean=str(int(i == 2)), touch=str(int(i != 2)))
            for rule, f in trial.RULES.items() for i, b in enumerate(sonar_route.OFFSETS) if i]
    with pytest.raises(ValueError, match="missing or duplicate"):
        report.extend(g, paths, rows[1:] + [rows[-1]])
    report.extend(g, paths, rows)
    groups = {0: g, 1: g}
    histories = dict.fromkeys(groups, (np.zeros(3),))
    original = {k: str(v) for k, v in old.compare(groups, histories, [0, 1]).items()}
    result = report.compare(groups, histories, [0, 1], original)
    assert result["shared"] and not result["retained"] and g["taper"] is g["taper3"]
    assert g["taper"]["clean"] == "0"
