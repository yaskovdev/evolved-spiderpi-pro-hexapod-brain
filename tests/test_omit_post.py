import numpy as np
import pytest

from robot import omit_audit, omit_trial, return_body, weak_post


def test_omission_does_not_remove_physical_post_or_restore_its_neighbour():
    room = return_body.Room(dict(dx=1., dy=0., heading=0.), 3460000, "probe", "ordinary",
                            posts=[(.5, 0.), (.85, 0.), (.6, .5), (.7, -.35)])
    room.missed_posts = np.array([[False, False, False, True]])
    body = weak_post.Body(room, 1)
    body.d.qpos[:7] = [0., 0., .1, 1., 0., 0., 0.]
    assert np.isclose(body.echo(), .36)
    omit_trial.omit(room, body, 0)
    assert np.isclose(body.echo(), .71)
    np.testing.assert_array_equal(room.missed_posts, [[True, False, False, True]])
    body.d.qpos[0] = .23
    body.advance(body.stand)
    assert body.touch[0] and body.obstacle == "leg0"


def test_range_difference_at_a_stop_can_preempt_the_camera_decision():
    a = dict(initial=np.zeros(2), q=np.zeros((26, 3)), signal=np.zeros((6, 6)), decision=np.empty((0, 18)),
             action=np.zeros((25, 4)), touch=np.zeros(500), belly=np.zeros(500))
    b = dict(a, signal=a["signal"].copy(), decision=np.zeros((1, 18)))
    b["decision"][0, 0] = 25
    old, new = dict(stop="near"), dict(stop="rest")
    with pytest.raises(ValueError, match="before changed report"):
        omit_audit.prefix(old, new, a, b)
    b["signal"][5, 3] = 3.
    assert omit_audit.prefix(old, new, a, b) == dict(first_sonar=25, first_wall=None, first_read=25, first_action=25,
                                                    first_shorter=25, first_longer=None)
    a["signal"][0, 3] = 2.
    changes = omit_audit.prefix(old, new, a, b)
    assert changes["first_longer"] == changes["first_read"] == 0
    assert changes["first_shorter"] == 25
