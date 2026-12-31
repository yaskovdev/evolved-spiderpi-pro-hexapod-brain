from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from robot import return_body, stance_audit, stance_bench, stance_body
from spider import model


@pytest.mark.parametrize("inset", [.02, .04])
def test_all_six_neutral_tips_move_laterally_without_changing_height(inset):
    m = mujoco.MjModel.from_xml_string(model.build_xml())
    d = mujoco.MjData(m)
    d.qpos[7:] = stance_body.neutral(inset)
    mujoco.mj_forward(m, d)
    for name, _, (x, y) in model.LEGS:
        leg = d.body(name + "_tibia")
        tip = leg.xpos + leg.xmat.reshape(3, 3)[:, 0] * model.TIBIA - d.body("body").xpos
        # The MJCF rounds the hip mounting angle to four decimal degrees.
        np.testing.assert_allclose(tip, [x, y - np.sign(y) * inset, -model.STAND_HEIGHT], atol=2e-7)


def test_unmodified_gait_through_scan_then_ramp_on_a_straight_departure():
    scan = SimpleNamespace(offset=np.array([np.nan]))
    room = return_body.Room(dict(dx=3., dy=0., heading=0.), 3520000, "clear", "ordinary")
    ref = return_body.Body(room, 4)
    body = stance_body.Body(room, 4, inset=.04, scan=scan)
    for _ in range(25):
        assert body.walk((.5, 0., 0.)) == ref.walk((.5, 0., 0.))
    np.testing.assert_array_equal(body.frames, ref.frames)
    assert body.begin is None
    scan.offset[0] = 0.
    delta = stance_body.neutral(.04) - ref.stand
    for j in range(1, 23):
        body.walk((0., .5, 0.))
        np.testing.assert_allclose(body.stand, ref.stand + min(j / 20, 1.) * delta, atol=1e-15)
    assert body.begin == 25


def test_command_response_uses_pre_step_heading_across_yaw_wrap():
    theta = np.radians([178., 180., 182.])
    q = np.zeros((3, 7))
    q[:, 3] = np.cos(theta / 2)
    q[:, 6] = np.sin(theta / 2)
    xy = np.cumsum((.004 - .002j) * np.exp(1j * theta[:-1]))
    q[1:, 0] = xy.real
    q[1:, 1] = xy.imag
    np.testing.assert_allclose(stance_bench.velocity(q), [100., -50., 50.], atol=1e-10)


def test_foot_centres_do_not_bound_the_moving_robot():
    room = return_body.Room(dict(dx=3., dy=0., heading=0.), 3520000, "clear", "ordinary")
    m = room.physics()
    q = m.qpos0.copy()
    q[7:25] = stance_body.neutral(.04)
    reach = stance_bench.reach(m, [q])
    assert reach["part"].endswith("_femur")
    assert reach["reach_mm"] == reach["other_mm"] > reach["feet_mm"]


def test_audit_preserves_departure_command_and_all_of_an_unfinished_walk():
    actions = np.zeros((50, 4))
    actions[:25, 3] = 1.
    ref = dict(action=actions, q=np.zeros((151, 27)))
    new = {k: v.copy() for k, v in ref.items()}
    row = dict(bend="0.0", change="25")
    new["q"][26, 0] = .001
    assert stance_audit.prefix(row, ref, new) == 25
    new["action"][25, 1] = .5
    with pytest.raises(AssertionError):
        stance_audit.prefix(row, ref, new)
    new["action"][25, 1] = new["q"][26, 0] = 0.
    new["q"][-1, 0] = .001
    with pytest.raises(AssertionError):
        stance_audit.prefix(dict(bend="", change=""), ref, new)
