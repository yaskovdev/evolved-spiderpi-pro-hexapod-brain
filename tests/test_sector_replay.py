from types import SimpleNamespace

import numpy as np

from robot import sector_replay as replay
from spider import forage2d


def test_coverage_requires_the_lens_and_the_whole_sector_not_just_its_centre():
    poses = np.array([[0., 0., 0.], [-.2, 0., 0.], [np.nan] * 3])
    mask = replay.coverage(poses, np.array([[0., -.05], [.81, .05]]))
    assert not mask.any()
    mask = replay.coverage(poses, np.array([[0., -.10], [.81, .10]]))
    assert mask[0, 3] and not mask[0, :3].any() and not mask[1:].any()


def test_a_repeated_warning_needs_the_same_draw_and_consecutive_available_fixes():
    x = np.full((2, 4, 7), forage2d.WALL_REACH)
    x[0, :2, :4] = x[1, 2:, :4] = .7
    e = replay.events(x)
    np.testing.assert_array_equal(e["repeat"][:, :, 0].mean(axis=0), [0., .5, 0., .5])
    np.testing.assert_array_equal(e["broad"][:, :, 0], ~e["blank"][:, :, 0])
    q = np.zeros((4, 3))
    q[2] = np.nan
    inside = np.ones((4, 7), bool)
    inside[0, 0] = False
    rows = list(replay.forecasts("a1", x[0], q, inside, {"each": {k: a.mean(axis=0) for k, a in e.items()}}))
    pairs = [r for r in rows if r["event"] == "repeat"]
    assert len(pairs) == 7 and {r["decision"] for r in pairs} == {2}
    assert not pairs[0]["inside"] and pairs[1]["inside"]
    assert {r["decision"] for r in rows if r["event"] == "near"} == {2, 4}


def test_all_the_circles_of_one_box_disappear_together_but_not_the_other_box():
    def box(x):
        return SimpleNamespace(centre=[x, .1], axes=np.eye(2), half=np.array([.2, .08]))

    room = SimpleNamespace(furniture=SimpleNamespace(legs=[0], boxes=[box(.1), box(.6)]))
    sizes = replay.sizes(room)
    room.radii = np.full((1, sum(sizes) + 1), .025)
    room.radii[0, -1] = 0.
    coins = np.array([[False, True, True, False]])
    each = replay.visible(room, "each", coins)[0]
    assert each[0] > 0 and each[-1] > 0
    assert not each[1:1 + sizes[1]].any()
    assert each[1 + sizes[1]:-1].all()
    assert replay.visible(room, "patch", coins).all()
    np.testing.assert_array_equal(replay.visible(room, "shown", coins), room.radii)


def test_rate_excludes_the_partner_and_weights_walks_not_frames_in_scoring():
    rows = [dict(setting="one", event="near", sector=1, walk=walk, actual=int(walk.endswith("1")), inside=0,
                 patch=0., each=0., shown=0., still=0.) for walk in ("a1", "a1", "a1", "b1", "a2", "b2")]
    replay.rates(rows)
    assert [r["rate"] for r in rows] == [0., 0., 0., 0., 1., 1.]
    _, summary = replay.score(rows)
    each, = (r for r in summary if r["model"] == "each")
    assert each["brier"] == .5 and each["positive"] == 1 and each["negative"] == 0
    assert each["better"] == 1 and each["pairs"] == 2
