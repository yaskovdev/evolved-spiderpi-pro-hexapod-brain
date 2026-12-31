from xml.etree import ElementTree

import mujoco
import numpy as np

from robot import air_response as air, air_walk
from robot.return_body import pulses
from spider import model


def test_air_sequences_exclude_loaded_motion_and_hold_out_other_joints():
    segments = air.recording(1)
    assert {s.leg for s in segments} == set(range(6))
    assert all(s.read_tick[0] >= 250 and s.read_tick[-1] < 2550 for s in segments)
    assert sum(len(s.angle) for s in segments) == 16909


def test_exact_tick_not_deferred_when_log_contains_large_wall_clock_stamps():
    base = 1796818727.0
    commands = [(base + k * .04, .04, [k * .001] * 3 + [0.] * 15) for k in range(80)]
    commands.append((base + 3.2, .2, [0.] * 18))
    reads = [(base + .501 + .002 * i, i, .05) for i in range(3)]
    s, = air.segments(dict(commands=commands, reads=reads, servos=air.SERVOS))
    np.testing.assert_array_equal(s.sent_tick, np.arange(80) * 20)
    np.testing.assert_array_equal(s.read_tick, [250, 252, 252])


def test_batched_leg_matches_stepping_the_whole_fixed_robot():
    samples = air.recording(1)[::13]
    xml = ElementTree.fromstring(model.build_xml())
    body = xml.find("worldbody/body")
    body.remove(body.find("freejoint"))
    m = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding="unicode"))
    params = 9, 2.8, .023
    for s, angles in zip(samples, air.Bench(samples).replay(params), strict=True):
        d = mujoco.MjData(m)
        d.qpos[:] = d.ctrl[:] = np.ravel(model.stand_pose())
        leg = slice(3 * s.leg, 3 * s.leg + 3)
        d.qpos[leg] = d.ctrl[leg] = s.target[0]
        times = np.arange(len(angles)) - params[0]
        ix = np.maximum(0, np.searchsorted(s.sent_tick, times, side="right") - 1)
        path = []
        for target in s.target[ix]:
            change = (target - d.ctrl[leg]) * (m.opt.timestep / params[2])
            limit = m.opt.timestep * params[1]
            d.ctrl[leg] += np.clip(change, -limit, limit)
            mujoco.mj_step(m, d)
            assert not d.ncon
            path.append(d.qpos[leg].copy())
        np.testing.assert_allclose(angles, path, rtol=0., atol=1.e-10)


def test_compare_at_read_completion_not_at_send_or_next_tick():
    s = air.Segment(0, 0, None, None, np.array([251, 252]), np.array([2, 1]), np.array([2., 3.]))
    path = np.zeros((254, 3))
    path[250, 2], path[251, 1] = 2., 3.
    assert air.mse(s, path, 0) == 0.
    assert air.mse(s, path, 1) == air.mse(s, path, -1) == 6.5


def test_old_half_of_the_feedback_is_not_a_second_observation():
    angles = np.tile(np.ravel(model.stand_pose()), (3, 1))
    read = pulses(angles)
    read[0::2, 1::2] += 8
    read[1::2, 0::2] -= 19
    assert air_walk.error(read, angles) == 0.
    read[2, 0] += 5
    assert air_walk.error(read, angles) > 0.
