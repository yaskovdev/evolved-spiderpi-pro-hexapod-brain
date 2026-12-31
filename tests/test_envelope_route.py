import numpy as np

from robot import envelope_audit, envelope_route


def test_turn_projects_the_echo_between_the_feet_not_through_them():
    boxes = np.array([[[.1, .08], [.26, .2]], [[.1, -.2], [.26, -.08]]])
    pose = np.array([[1., -.2, np.pi / 2]])
    distances = envelope_route.gaps(np.array([[1., 0.]]), pose, boxes)
    np.testing.assert_allclose(distances, [-.08, -.06, .08])


def test_reflection_reverses_the_shifted_endpoint_and_the_turn():
    a = envelope_route.pursuit([1.2, 0.], 3, .24)
    b = envelope_route.pursuit([1.2, 0.], 7, -.24)
    np.testing.assert_allclose(a, b * [1., -1., -1.], atol=1e-12)
    assert np.linalg.norm(a[-1, :2] - [1.2, .12]) <= .05
    assert a[:, 1].max() > .2 and a[-1, 2] < 0.


def test_scan_moves_with_the_robot_and_a_missing_echo_does_not_clear_a_site():
    boxes = np.array([[[-.2, -.1], [.3, .1]]])
    samples = np.array([[1., 2., 0., .55], [1.03, 2.06, .2, 4.]])
    paths, scores = envelope_route.forecast(samples, [1., .25], 0, .18, boxes)
    for path, gaps in zip(paths, scores, strict=True):
        np.testing.assert_allclose(gaps, envelope_audit.distances(samples, path, boxes), atol=1e-12)
    rotated = np.column_stack((2. - samples[:, 1], samples[:, 0], samples[:, 2] + np.pi / 2, samples[:, 3]))
    _, again = envelope_route.forecast(rotated, [1., .25], 0, .18, boxes)
    np.testing.assert_allclose(again, scores, atol=1e-12)
    samples[0, 3] = np.nan
    _, absent = envelope_route.forecast(samples, [1., .25], 0, .18, boxes)
    assert np.isposinf(absent).all() and not any(envelope_route.choices(absent).values())


def test_clear_requires_the_reflection_to_remove_a_warning():
    scores = np.array([[0., -.12, -.01], [1e-13, -.08, 0.]])
    assert envelope_route.choices(scores) == dict(circle=False, box=True, parts=True, clear=False)
    scores[1, 2] = .01
    assert envelope_route.choices(scores)["clear"]
    scores[0, 2] = .005
    assert not envelope_route.choices(scores)["clear"]
