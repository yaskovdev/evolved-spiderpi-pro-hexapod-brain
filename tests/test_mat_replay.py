import numpy as np

from robot import mat_replay as replay


def test_replay_does_not_confirm_a_held_frame_or_use_the_drivers_map_or_charge():
    row = dict(pos=[0., 0.], heading=0., lying=False, frame_age=0.1, mats=[[0., 1., 0.9]], which=3,
               charging=True, believed=[1., 1.], map={"3": [3, [1., 1.]]})
    log = [dict(row, time=1., lie=True), dict(row, time=2., lying=True, getting_up=1.),
           dict(row, time=3.), dict(row, time=4., frame_age=0.6)]
    inputs = replay.measurements(log)
    assert [o["which"][0] for o in inputs] == [0, -1, -1, -1]
    for arm in replay.ARMS:
        sample = replay.estimate(inputs, arm)[-1]
        assert not sample.known.any() and np.allclose(sample.pos, 0.)


def test_replay_keeps_a_repeated_range_only_when_the_body_read_it_again():
    row = dict(pos=[0., 0.], heading=0., lying=False, frame_age=0.1, mats=[[0., 1., 0.9]], reading=1.2)
    log = [dict(row, time=1.), dict(row, time=2.), dict(row, time=3., sonar_fresh=True, frame_fresh=False),
           dict(row, time=4., reading=0.9, sonar_fresh=False, frame_fresh=True)]
    inputs = replay.measurements(log, sonar=True)
    assert [o.get("reading") for o in inputs] == [[1.2], None, [1.2], None]
    assert [o["which"][0] for o in inputs] == [0, 0, -1, 0]


def test_estimator_cannot_use_the_cause_of_a_slip_or_the_worlds_mat_numbers():
    slip, a, mat = replay.histories("return", range(3))
    moved, b, other = replay.histories("twin", range(3))
    assert not np.allclose(a, b)
    np.testing.assert_allclose(mat - a, other - b)
    for i, (x, y) in enumerate(zip(slip, moved, strict=True)):
        for key in x:
            np.testing.assert_array_equal(x[key], y[key])
        y["which"] = np.where(y["which"] >= 0, (i % 3) + 1, -1)
    for arm in replay.ARMS:
        for x, y in zip(replay.estimate(slip, arm), replay.estimate(moved, arm), strict=True):
            for u, v in zip(x, y):
                np.testing.assert_array_equal(u, v)
