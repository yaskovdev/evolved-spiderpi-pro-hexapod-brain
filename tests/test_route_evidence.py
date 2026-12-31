import numpy as np
import pytest

from robot import rank_routes, route_evidence as evidence


def test_conflict_requires_a_clean_option_on_each_side_and_no_shared_one():
    hit, miss, graze = [dict(clean=c, touch=t) for c, t in ((1, 0), (0, 0), (0, 1))]
    left = {"spinhold": miss, "wide+84": graze, "wide-84": hit}
    right = {"spinhold": miss, "wide+84": hit, "wide-84": graze}
    assert evidence.regions(left, right)["strong"]
    right["wide-84"] = miss
    split = evidence.regions(left, right)
    assert split["conflict"] and not split["strong"]
    left["wide-84"] = miss
    assert evidence.regions(left, right)["unsolved"]
    left["spinhold"] = right["spinhold"] = hit
    assert evidence.regions(left, right)["common"]


def test_the_old_last_second_is_not_part_of_the_five_second_sweep():
    a = (np.ones((41, 4)), np.ones((8, 13)), np.zeros((200, 3)))
    a[1][:, 0] = 25 * np.arange(1, 9)
    a[1][:3, 11:13] = np.nan
    b = tuple(x.copy() for x in a)
    x = rank_routes.replay(a).inputs

    def check(layer):
        result = evidence.compare(a, b, x, rank_routes.replay(b).inputs)
        assert result["layer"] == layer
        return evidence.counts(dict(result, conflict=1, strong=0, common=0, unsolved=0))

    check("same")
    b[0][0, 3] = 4.
    assert not check("history")["either10"]
    b[0][14, 3] = 4.
    assert check("history")["extra10"]
    b[0][15, 3] += .01
    assert check("history")["either"] and not check("history")["either10"]
    b[1][2, 10] = 2.
    counts = check("history")
    assert counts["sector10"] and counts["either10"] and not counts["extra10"]
    b[0][15, 3] = 4.
    assert check("history")["echo10"]
    b[0][16, 3] = 4.
    assert evidence.compare(a, b, x, x)["layer"] == "sweep"
    b[1][-1, 11] = .80
    assert not check("inputs")["either10"]
    with pytest.raises(ValueError, match="same observations"):
        evidence.compare(a, a, x, x + 1.)
