import numpy as np

from robot import edge_evidence, height_evidence as height


def test_floor_scale_recovers_forward_distance_but_rejects_inconsistent_sides():
    x, _, down = height.project(np.ones(height.U.shape), height.PITCH)
    z = height.HEIGHT / np.maximum(down, .1)
    z[height.CENTRE] = 1.015 / x[height.CENTRE]
    raw, scaled = height.views(1.6 * z, height.PITCH)
    np.testing.assert_allclose([raw[0]["centre"], scaled[0]["centre"]], [1.624, 1.015])
    assert scaled[0]["usable"] and not (scaled[1][1] < .9).any()
    z[height.ANCHORS[0]] *= .75
    raw, scaled = height.views(z, height.PITCH)
    assert raw[0]["usable"] and not scaled[0]["usable"]
    assert np.isnan(scaled[0]["centre"]) and not np.isfinite(scaled[1][1]).any()


def test_the_whole_block_must_be_above_floor_and_clear_of_the_claw():
    x = np.full(height.U.shape, .53)
    y = np.zeros_like(x)
    down = np.full_like(x, height.HEIGHT)
    down[62:65, 79:82] -= .12
    x[62, 79] = .72
    down[83:86, 79:82] -= .12  # straddles the claw mask
    measured = height.measure(x, y, down, 1.)
    hit = measured[2][3]
    assert (hit["u"], hit["v"], hit["distance"]) == (322, 254, .72)
    assert height.patch(("leg", 320, 338, 271), *measured)["winners"] == "3"
    assert not height.patch(("leg", 320, 338, 330), *measured)["near"]
    down[62, 79] = height.HEIGHT
    assert not np.isfinite(height.measure(x, y, down, 1.)[1]).any()


def test_an_object_at_half_a_metre_is_not_a_censored_floor_edge():
    r = dict(time=1., frame="a", frame_fresh=True, lie=False, sonar_fresh=False, frame_age=0., pos=[0., 0.],
             heading=0., command=[0., 1., 0.], view=[2.] * 3 + [.52] + [2.] * 3)
    log = [r, dict(r, time=2., frame="b", view=[np.inf] * 7, pos=[.16, 0.])]
    direct, remembered = edge_evidence.replay("w", log, "view", 0, "sent", direct=True, trace=True)
    old = next(edge_evidence.replay("w", log, "view", 0, "sent", trace=True))
    assert direct["sources"][1., "ray3"] < old["sources"][1., "bound3"]
    assert remembered["sources"][1., "ray3"] == remembered["camera_count"] > direct["camera_count"]


def test_a_warning_in_another_sector_does_not_make_a_marked_leg_a_warning():
    r = dict(time=1., frame="a", frame_fresh=True, lie=False, sonar_fresh=False, frame_age=0., pos=[0., 0.],
             heading=0., command=[0., 1., 0.], view=[2., .85, 2., .27, 2., 2., 2.])
    step = next(edge_evidence.replay("w", [r], "view", 0, "sent", direct=True, trace=True))
    assert step["camera"] and step["camera_source"] == "ray3"
    assert step["sources"][1., "ray1"] < 52 <= step["sources"][1., "ray3"]
