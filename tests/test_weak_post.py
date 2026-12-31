import math

import numpy as np

from robot import return_body, weak_post


def sensor(mode, posts, distance=1.):
    room = return_body.Room(dict(dx=distance, dy=0., heading=0.), 3460000, "probe", mode, posts=posts)
    body = weak_post.Body(room, 1)
    body.d.qpos[:7] = 0., 0., .1, 1., 0., 0., 0.
    return body


def test_rejected_post_blocks_its_ray_but_not_the_two_other_rays():
    posts = [(.55, 0.)]
    assert math.isclose(sensor("ordinary", posts).echo(), .41)
    assert math.isclose(sensor("silent", posts).echo(), 1.385)
    for mode in ("shadow", "late", "both"):
        assert math.isclose(sensor(mode, posts).echo(), 1.385 / math.cos(math.radians(8)))


def test_close_post_at_grazing_incidence_can_reflect_on_another_bearing():
    b = sensor("angle", [(.5, .02)])
    assert b.echo() > 1.
    a = math.atan2(.02, .50)
    b.d.qpos[3:7] = [math.cos(a / 2), 0., 0., math.sin(a / 2)]
    assert math.isclose(b.echo(), math.hypot(.5, .02) - .115 - .025)


def test_burst_preserves_closer_range_and_advances_even_while_masked():
    b = sensor("burst", [(.5, 0.)], .8)
    assert math.isclose(b.echo(), .36)
    b.d.qpos[1] = .4
    np.testing.assert_allclose([b.echo() for _ in range(4)], [.520, .500, .453, .435])
    b.d.qpos[1] = .15
    assert b.echo() > .60
