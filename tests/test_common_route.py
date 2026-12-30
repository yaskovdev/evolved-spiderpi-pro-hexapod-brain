import numpy as np
import pytest

from robot import common_route_report as report


def menu(clean, clear=()):
    choices = {k: dict(touch=int(i not in clean and i not in clear), clean=int(i in clean))
               for i, k in enumerate(report.PATHS)}
    return dict(simple=dict(walk="a1"), residual=dict(bend=".12", clean=int(1 in clean)), **choices)


def test_no_shared_answer_can_mean_different_needs_or_no_working_path():
    a = menu([1, 2], [3])
    category, _, shared, clear = report.common([a, menu([4], [3])])
    assert (category, shared, clear) == ("disjoint", set(), {"path3"})
    assert report.common([a, menu([])])[0] == "some_missing"
    assert report.common([menu([]), menu([])])[0] == "none"
    assert report.common([a, menu([2, 4])])[2] == {"path2"}


def test_common_across_floors_requires_the_same_bend_and_the_same_observations():
    groups = {0: menu([1, 2]), 1: menu([2]), 2: menu([1, 3]), 3: menu([3])}
    histories = {i: (np.array([.20, np.nan]),) for i in groups}
    assert report.compare(groups, histories, [0, 1])["shared"] == "2"
    assert report.compare(groups, histories, [2, 3])["shared"] == "3"
    joint = report.compare(groups, histories, list(groups))
    assert joint["split"] and not joint["shared"] and joint["category"] == "disjoint"
    histories[3][0][0] = .19
    joint = report.compare(groups, histories, list(groups))
    assert not joint["same"] and not joint["split"] and joint["category"] == "unmatched"


def test_non_departure_gets_no_alternative_and_duplicate_bends_cannot_replace_missing_ones():
    group = {k: dict(arm=k, bend="", goal="") for k in ("region", "simple", "regret", "spread", "residual", "core")}
    assert all(r is group["simple"] for r in report.expand(group, []).values())
    with pytest.raises(ValueError, match="without a departure"):
        report.expand(group, [dict(arm="path1", bend=".12")])
    for r in group.values():
        r.update(bend="0.0", goal="0")
    with pytest.raises(ValueError, match="duplicate"):
        report.expand(group, [dict(arm="path0", bend="0.")])
    with pytest.raises(ValueError, match="incomplete"):
        report.expand(group, [])
