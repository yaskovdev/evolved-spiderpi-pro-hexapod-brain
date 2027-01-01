import math

import numpy as np
import pytest

from robot import body_query as query
from spider import forage2d, world2d


def test_missing_range_is_not_open_space_or_an_unobserved_direction():
    point = np.array([[1., 0.]])
    rays = np.array([[0., 0., 1., 0., 4., 0.], [0., 0., 1., 0., 1.8, 0.],
                     [0., 0., 1., 0., .63, 1.]])
    blank = query.neighbourhood(point, rays[:1], 4.).reshape(-1, 8)
    assert blank[3, 0] and not blank[3, 1:].any() and not blank[0].any()
    view = query.neighbourhood(point, rays, 4.)
    np.testing.assert_allclose(view.reshape(-1, 8)[3], [1, 1, -.37, .8, -.37, 0., .37, 1.])
    np.testing.assert_array_equal(view, query.neighbourhood(point, np.repeat(rays, 6, axis=0), 4.))


def test_old_echo_and_delayed_view_are_registered_at_their_own_origins():
    reports = np.zeros((31, 4))
    reports[:, 3] = world2d.SONAR_MAX
    reports[0, 2:] = math.pi/2, .4
    reports[4, :3] = .04, .12, math.pi
    reports[30, :2] = .2, .1
    walls = np.full((6, 7), forage2d.WALL_REACH)
    sound, vision = query.beams(reports, walls, math.pi/2)
    np.testing.assert_allclose(sound[0, :4], [-.1 + world2d.SONAR_X, .2, 1., 0.], atol=1e-12)
    np.testing.assert_allclose(vision[3, :4], [.02, .16 + forage2d.CAMERA_X, 0., 1.], atol=1e-12)
    yaw, _ = query.beams(reports, walls, math.pi/2, yaw_only=True)
    np.testing.assert_allclose(yaw[0], [world2d.SONAR_X, 0., 1., 0., .4, 0.], atol=1e-12)
    last, recent = query.beams(reports, walls, math.pi/2, sweep=True)
    np.testing.assert_array_equal(last, sound[-25:])
    np.testing.assert_array_equal(recent, vision[-35:])


def test_masking_one_channel_keeps_where_it_looked_but_not_its_readings():
    x = np.zeros((2, 7, 8))
    x[:, 0, 0] = 1
    blank = np.r_[np.zeros(6), x.ravel()]
    x[0, 0, 1:] = 1
    echo = np.r_[np.zeros(6), x.ravel()]
    for name in ("sectors", "blind"):
        mask = query.columns(name)
        np.testing.assert_array_equal(echo[mask], blank[mask])
    assert not np.array_equal(echo[query.columns("echo")], blank[query.columns("echo")])


def test_shortest_route_in_the_band_depends_on_the_worst_position_not_the_mean():
    points, lengths = query.queries(1.2)
    wide = query.ROUTES.index("wide+84")
    np.testing.assert_allclose(points[wide, ::8], [[0., 0.], [.3, .84], [.9, .84], [1.2, 0.]])
    risks = np.full(points.shape[:2], .5)
    risks[wide] = .2
    risks[0] = 0.
    risks[0, 7] = .25
    assert query.select(risks, lengths) == "straight"
    assert query.select(risks, lengths, 0.) == "wide+84"
    risks[0, 7] = .26
    assert query.select(risks, lengths) == "wide+84"
    risks[0, 7] = np.nan
    with pytest.raises(ValueError, match="risk"):
        query.select(risks, lengths)


def test_training_label_is_a_body_overlap_not_a_hit_by_its_centreline():
    from robot.body_query_fit import occupied

    points, _ = query.queries(1.2)
    hit = occupied(points, [[.6, .304], [.9, -.841]]).reshape(points.shape[:2])
    assert hit[0, 12] and not hit[0, 11]
    assert hit[query.ROUTES.index("wide-84"), 16] and not hit[query.ROUTES.index("wide+84"), 16]


def test_low_risk_ranks_first_but_a_shorter_path_in_the_band_can_still_strike():
    from robot import body_query_report as report

    ref = dict(room="centre", layout="left-block", seed="1", schedule="left2", departure="150", inputs="same")
    menu = {r: dict(ref, clean=0, touch=1, obstacle="leg1") for r in query.ROUTES}
    clean = "wide+84"
    menu[clean].update(clean=1, touch=0, obstacle="")
    case = dict(retry=menu["straight"], many=menu[clean], points=menu[clean], menus={"left2": menu})
    choice = dict(ref, **dict.fromkeys(query.FIELDS, "straight"), min=clean)
    points, lengths = query.queries(1.2)
    risks = np.full((len(query.FIELDS), *points.shape[:2]), .5)
    risks[:, query.ROUTES.index(clean)] = .47
    row = report.diagnose(case, choice, (risks, lengths), [[.6, .1]], 1.2)
    assert row["rank_field"] == 1 and row["first_field"] == 0 and row["first_min"] == 1
    with pytest.raises(ValueError, match="forecasts"):
        report.diagnose(case, dict(choice, field=clean), (risks, lengths), [[.6, .1]], 1.2)
