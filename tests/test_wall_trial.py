import numpy as np
import pytest

from robot import return_body, wall_report, wall_trial as trial


def test_faults_do_not_remove_a_physical_post_or_change_the_mark_detector():
    start = dict(dx=.95, dy=0., heading=0.)
    for layout, seed in (("splay", 326000), ("stagger", 326048)):
        a = trial.scene(start, seed, "drag-ordinary-shown-plain", layout)
        b = trial.scene(start, seed, "drag-silent-hidden-ghost", layout)
        m = b.physics()
        posts = np.array([m.geom(f"arena_leg{k}").pos[:2] for k in range(2)])
        np.testing.assert_array_equal(posts, a.centres[0, :-1])
        assert (posts[:, 1].prod() > 0.) == (layout == "splay")
        assert not a.hidden.any() and b.hidden.all() and not a.ghost.any() and b.ghost.all()
        assert not a.silent and b.silent
        for t in range(4):
            x, y = a.sight(t), b.sight(t)
            np.testing.assert_array_equal(x[1:], y[1:])
            np.testing.assert_array_equal(b.body.radii, a.radii)


def test_surface_changes_only_the_support_of_the_same_disc():
    start = dict(dx=.8, dy=.6, heading=28.)
    a, b = [trial.scene(start, 326060, f"{floor}-ordinary-shown-ghost", "stagger") for floor in trial.FLOORS]
    np.testing.assert_allclose(a.initial_disc, [1.3, 0.])
    np.testing.assert_array_equal(a.centres, b.centres)
    np.testing.assert_allclose(a.initial, np.radians(28.) - np.arctan2(.6, .8))
    assert b.physics().nq == a.physics().nq + 1
    assert return_body.Body(a).groups.tolist() == return_body.Body(b).groups.tolist()


def test_the_switch_must_change_a_reading_before_it_changes_an_action():
    a = dict(action=np.zeros((26, 4)), q=np.zeros((27, 27)), signal=np.zeros((6, 6)), decision=np.zeros((1, 18)))
    a["decision"][0, 0] = 25
    b = {k: v.copy() for k, v in a.items()}
    b["action"][25, 0] = 1.
    with pytest.raises(ValueError, match="without a changed report"):
        wall_report.prefix(a, b, False)
    b["decision"][0, 4] = .68
    b["q"][26, 0] = .05
    assert wall_report.prefix(a, b, False) == dict(first_read=25, first_action=25)
    b["decision"][0, 3] = .95
    with pytest.raises(AssertionError):
        wall_report.prefix(a, b, False)


def test_an_echo_can_stop_the_walk_before_the_last_camera_frame():
    a = dict(action=np.zeros((26, 4)), q=np.zeros((27, 27)), signal=np.zeros((6, 6)), decision=np.zeros((1, 18)))
    a["decision"][0, 0] = 25
    b = dict(a, decision=a["decision"][:0], signal=a["signal"].copy(), action=a["action"][:25])
    b["signal"][5, 3] = .23
    assert wall_report.prefix(a, b, True) == dict(first_read=25, first_action=25)
