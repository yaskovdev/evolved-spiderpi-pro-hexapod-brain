import numpy as np

from robot import forecast_report, return_body, route_forecast as f, veto_report
from spider import forage2d, world2d


def test_reflection_and_missing_observations_in_the_same_scan():
    samples = np.zeros((25, 4))
    samples[:, 2] = np.linspace(-.35, .35, 25)
    samples[:, 3] = world2d.SONAR_MAX
    samples[1, 3] = .37
    walls = np.full((5, 7), forage2d.WALL_REACH)
    walls[0, 1] = .7
    left = f.inputs(.36, 3, .95, 0., samples, walls)
    samples[:, 2] *= -1.
    right = f.inputs(-.36, 7, .95, 0., samples, walls[:, ::-1])
    np.testing.assert_allclose(left["history"], right["history"], atol=1e-12)
    samples[1, 3] = world2d.SONAR_MAX
    lost = f.inputs(-.36, 7, .95, 0., samples, walls[:, ::-1])
    np.testing.assert_array_equal(right["now"], lost["now"])
    assert np.count_nonzero(right["history"] != lost["history"]) == 2


def test_joint_forecast_keeps_contact_and_request_distinct_even_for_constant_features():
    x = np.full((10, 2), .3)
    y = np.array([[0] * 2 + [1] * 2 + [2] * 3 + [3] * 3, [0] + [1] * 6 + [2] * 2 + [3]]).T
    scores = f.predict(f.fit(x, y), x[0])
    np.testing.assert_allclose(scores, [[.6, .5, .2], [.3, .7, .6]], atol=1e-5)
    assert f.narrow(scores)
    scores[1, 1:] = .4, .4
    assert not f.narrow(scores)


def test_veto_and_strict_event_comparisons():
    scores = np.array([[.4, .8, .5], [.2, .7, .6]])
    assert veto_report.choices(scores) == {"": "region", "_both": "half", "_risk": "half", "_clean": "half"}
    scores[1, 2] = .5
    assert veto_report.choices(scores) == {"": "region", "_both": "region", "_risk": "half", "_clean": "region"}
    scores[1] = .4, .8, .6
    assert veto_report.choices(scores) == {"": "region", "_both": "region", "_risk": "region", "_clean": "half"}
    assert set(veto_report.choices(None).values()) == {"region"}


def test_hindsight_does_not_invent_a_clean_hit_from_two_incompatible_runs():
    wide = dict(bend=".24", touch="1", hit="1", clean="0")
    half = dict(bend=".12", touch="0", hit="0", clean="0")
    bound = veto_report.limits(dict(region=wide, half=half))
    assert (bound["min_touch"], bound["max_hit"], bound["max_clean"], bound["conflict"]) == (0, 1, 0, 1)
    for bend, route in (("", "none"), ("0.0", "straight")):
        bound = veto_report.limits(dict(region=dict(wide, bend=bend)))
        assert (bound["route"], bound["min_touch"], bound["conflict"]) == (route, 1, 0)


def test_only_the_second_post_changes_between_new_layouts_and_each_is_in_physics():
    for seed in (320000, 320013, 320095):
        first = return_body.transfer_posts("peg", seed, .9)[0]
        for layout in ("gate", "row"):
            room = return_body.Room(dict(dx=.9, dy=0., heading=0.), seed, layout, "ordinary")
            m = room.physics()
            posts = [m.geom(f"arena_leg{k}").pos[:2] for k in range(2)]
            np.testing.assert_allclose(posts, room.centres[0, :-1])
            np.testing.assert_allclose(posts[0], first)
            assert (posts[0][1] * posts[1][1] < 0.) == (layout == "gate")


def test_forecast_error_counts_the_choice_not_taken_too():
    full = dict(goal="0", bend="0.36", touch="0", contact_s="0", obstacle="", hit="1", clean="1",
                stop="rest", seconds="18")
    half = dict(full, bend="0.18", touch="1", contact_s="1", obstacle="leg1", clean="0")
    group = dict(still=dict(touch="0", hit="0"), region=full, half=half)
    rows = []
    for arm in forecast_report.SELECTORS:
        group[arm] = dict(half, selected="half")
        if arm != "simple":
            for option, contact in (("region", .5), ("half", .1)):
                rows.append(dict(condition="ordinary", layout="gate", seed="320000", arm=arm, option=option,
                                 touch=contact, hit=.9, clean=.9 - contact))
    scored = forecast_report.forecasts({("ordinary", "gate", 320000): group}, rows)
    errors = [r for r in forecast_report.errors(scored) if r["layout"] == "new" and r["metric"] == "touch"]
    assert len(errors) == 3
    for result in errors:
        assert result["n"] == 2 and result["error"] == (.5**2 + .9**2) / 2
