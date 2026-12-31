import numpy as np
import pytest

from robot import decoy_audit, decoy_report, decoy_trial as trial, view_persistence, weak_post
from spider import forage2d


def test_switching_the_real_post_does_not_redraw_either_site_or_the_mat_error():
    for seed in (trial.PILOT[0], trial.PILOT[1]):
        start, _, _, ghost = trial.draw(seed, "left-true")
        left, right = start["sector_posts"]
        assert left[1] > 0. > right[1]
        for side, real, other in (("left", left, right), ("right", right, left)):
            for stream, visible in (("twin", (left, right)), ("true", (real,)), ("false", (other,)), ("neither", ())):
                world, posts, mask, error = trial.draw(seed, f"{side}-{stream}")
                assert (world, posts, error) == (start, (real,), ghost)
                assert tuple(p for p, hidden in zip((left, right), mask) if not hidden) == visible


@pytest.mark.parametrize("mode", trial.MODES)
def test_a_camera_only_post_neither_blocks_the_mat_nor_returns_an_echo(monkeypatch, mode):
    monkeypatch.setattr(forage2d, "MATS", True)
    monkeypatch.setattr(forage2d, "SLANT", np.pi)
    seed = trial.PILOT[0]
    start, posts, _, _ = trial.draw(seed, "left-false")
    real, decoy = np.array(start["sector_posts"])
    room = trial.scene((f"view-mid-{mode}", "left-false", seed))
    body = weak_post.Body(room, 1)
    np.testing.assert_array_equal(body.m.geom_pos[body.m.geom_group == 2, :2], posts)
    for site, physical in ((real, True), (decoy, False)):
        yaw = np.arctan2(site[1], site[0])
        body.d.qpos[:2] = 0.
        body.d.qpos[3:7] = np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)
        assert (body.echo() < 1.) == (physical and mode == "ordinary")
        axis = room.disc[0] - site
        room.body.pos[0] = site - .9 * axis
        room.body.heading[0] = np.arctan2(axis[1], axis[0])
        room.sector_view(0)
        seen, *_ = forage2d.camera(room.body, room.disc[:, None], np.zeros((1, 1, 2)), np.zeros((1, 1), bool),
                                   view_persistence.Visible)
        assert seen[0] == (not physical)


def test_false_post_follows_the_same_floor_point_from_two_views_not_the_camera():
    class Exact:
        @staticmethod
        def read(distance, points, rng):
            return distance

    room = trial.scene(("view-mid-silent", "left-false", trial.PILOT[0]))
    room.camera = Exact
    point = room.sector_posts[0, 1]
    for t, xy in ((0, (-.3, .15)), (63, (-.1, -.45))):
        room.body.pos[0] = xy
        delta = point - xy
        room.body.heading[0] = np.arctan2(delta[1], delta[0])
        hit = room.sector_view(t)[0]
        assert hit[3] < 1.2 and hit.argmin() == 3
        room.body.heading[0] += np.pi
        assert room.sector_view(t).min() > 1.3


def test_only_delivered_ranges_and_images_through_the_contact_tick_can_disambiguate_the_rooms():
    a = dict(signal=np.zeros((11, 6)), action=np.zeros((50, 4)), touch=np.zeros(1000),
             q=np.zeros((51, 27)), decision=np.zeros((2, 18)))
    a["decision"][:, 0] = 25, 50
    b = {k: v.copy() for k, v in a.items()}
    a["touch"][500] = 1
    b["signal"][1, 4] = .3
    b["signal"][6, 3] = .4
    b["decision"][1, 1] = 1
    event = decoy_audit.twins(a, b)
    assert event["same_reports"] and event["first_signal"] == 30 and event["first_view"] == 50
    b["action"][25, 0] = .1
    with pytest.raises(ValueError, match="identical"):
        decoy_audit.twins(a, b)
    b["decision"][0, 1] = 1
    assert not decoy_audit.twins(a, b)["same_reports"]


def test_a_split_needs_one_fixed_route_in_both_worlds_not_a_different_one_per_world():
    hit = dict(goal="0", bend="0.0", clean="1", touch="0")
    crash = dict(hit, clean="0", touch="1")
    paths = ("straight", "wide+60")
    a = {"spinhold": hit, "straight": hit, "wide+60": crash}
    b = {"spinhold": crash, "straight": crash, "wide+60": hit}
    pair = decoy_report.compare(a, b, paths, True)
    assert pair["split"] and pair["disjoint"] and not pair["shared"]
    a["wide+60"] = hit
    pair = decoy_report.compare(a, b, paths, True)
    assert pair["wide_only"] and pair["common"] == "wide+60"
    no_choice = dict(spinhold=dict(hit, bend=""))
    pair = decoy_report.compare(a, no_choice, paths, False)
    assert not pair["both"] and not pair["shared"] and not pair["disjoint"]


def test_fixed_route_keeps_a_non_departure_but_cannot_fill_in_a_missing_walk():
    stop = dict(bend="", stop="timeout", seed="1")
    rest = dict(bend="0.0", stop="rest", seed="2")
    groups = {("silent", "left-twin", 1): dict(region=stop, spinhold=stop),
              ("silent", "left-twin", 2): dict(region=rest, spinhold=rest)}
    with pytest.raises(ValueError, match="missing path"):
        decoy_report.fixed_routes(groups, ["straight"])
    groups["silent", "left-twin", 2]["straight"] = rest
    first, second = decoy_report.fixed_routes(groups, ["straight"])["silent", "twin"]
    assert first["straight"] == first["spinhold"]
    assert first["straight"]["timeout"] and not second["straight"]["timeout"]
