import numpy as np
import pytest

from robot import floor_post as post, leg_reach as reach, margin_audit, margin_report, margin_trial as trial
from robot import motion_margin as margin
from spider import model


def test_rotation_can_add_to_or_cancel_sideways_slip():
    slip = np.array([0., .02, .10])
    m = np.outer(slip, slip)
    _, xy, away = margin.scales(m, 0., 1., -.2, 0.)
    _, _, towards = margin.scales(m, 0., 1., .2, 0.)
    assert away == pytest.approx(margin.FLOOR)
    assert xy == pytest.approx(np.hypot(.02, margin.FLOOR))
    assert towards == pytest.approx(np.hypot(.04, margin.FLOOR))
    assert margin.scales(m, 1., 0., .2, 0.)[2] == pytest.approx(margin.FLOOR)


def test_minimise_across_links_after_projecting_and_warn_at_tangency():
    # Along y the foot has more clearance but the motion can carry it much further.
    lengths = np.array([.010, .020]) + .01 + reach.RADIUS
    segments = np.repeat(np.diag(lengths)[:, None], 2, axis=1)[None]
    sites = np.array([[0., 0.], [.010, 0.], [lengths[0], 0.]])
    m = np.diag([0., .05**2, 0.])[None]
    s = margin.scores(segments, np.full(2, .01), np.zeros((1, 2)), m, sites)[0]
    assert s[0, 0] == pytest.approx(10.)
    assert s[0, 3] == pytest.approx(.020 / np.hypot(.05, margin.FLOOR))
    np.testing.assert_array_equal(s[1:], 0.)


def test_wrap_yaw_without_removing_bias_or_giving_a_long_walk_more_weight():
    a = np.array([[.03, 0., np.pi - .02]])
    b = np.array([[.01, 0., -np.pi + .01]])
    e = margin.error(a, b)
    other = np.array([[[0., .01, 0.]]])
    m, = margin.moment([np.repeat(e[None], 8, axis=0), other])
    np.testing.assert_allclose(m, [[.0002, 0., -.0003], [0., .00005, 0.], [-.0003, 0., .00045]])


def test_equal_walk_cut_uses_both_classes_and_warns_on_ties():
    def sample(name, truth, values):
        return trial.Sample(name, 0, True, np.arange(len(truth)), np.array(truth), np.array(values)[:, None])

    pos = trial.positives([sample("long", [0.] * 99 + [1.], [1.] * 100),
                           sample("short", [0., 0., 0., 0., 0., 1.], [2., 3., 3., 3., 7., 0.]),
                           sample("clear", [1.], [9.]), sample("only", [0.], [9.])])
    assert set(pos) == {"short", "long"}
    cut, = margin.thresholds(list(pos.values()), .10)
    assert cut == 3.
    assert np.mean([(s > cut).mean() for s in pos.values()]) == .1
    with pytest.raises(ValueError):
        trial.split({"group": "reset", "walk": "b1"})


def test_off_centre_rotating_footprint_against_rigid_perturbations():
    angles = np.tile(np.ravel(model.stand_pose()), (3, 1))
    path = np.array([[0., 0., 0.], [.02, -.04, -.3], [.11, .02, .41]])
    errors = np.array([[0., 0., 0.], [.01, .02, -.13], [-.03, .01, .1]])
    m = margin.moment([errors[None]])
    forecast = margin.forecast(angles, path, m)
    margin_audit.perturb(angles, path, m, forecast)
    np.testing.assert_allclose(forecast[..., 0], np.maximum(0., post.gaps(reach.links(angles), path)) * 1000,
                               atol=1e-10)


def test_hindsight_cut_does_not_change_frozen_choice_or_count_an_unobserved_class():
    scores = np.repeat(np.array([[.3], [.6]]), 4, axis=1)
    batch = [trial.Sample(str(i), 0, True, np.arange(2), np.array([0., .1]), scores) for i in range(8)]
    batch.append(trial.Sample("empty", 0, True, np.arange(2), np.ones(2), scores))
    _, summary = margin_report.summarize({margin_report.PRIMARY: batch}, {"none": np.full(4, .2)})
    rows = {r["policy"]: r for r in summary if r["sample"] == "all" and r["method"] == "normal"}
    assert rows["frozen"]["miss_pct"] == 100. and rows["matched10"]["miss_pct"] == 0.
    assert rows["matched10"]["clear"] == 10 and rows["matched10"]["false"] == 1
    assert rows["matched10"]["complete"] == 8 and rows["matched10"]["false_pct"] == 0.
