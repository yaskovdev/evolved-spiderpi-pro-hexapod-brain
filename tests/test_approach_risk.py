import math

import numpy as np

from robot import approach_risk as risk, edge_evidence as edge
from spider import forage2d, world2d


def frame(t, **changes):
    r = dict(time=t, frame=str(t), frame_fresh=True, sonar_fresh=True, reading=4., pos=[0., 0.], heading=0.,
             frame_age=0., walls=[2.] * 7, command=[0., 1., 0.], lie=False, stalled=False)
    r.update(changes)
    return dict(r, filled=r.get("filled", r["walls"]))


def test_clipped_outer_sector_spans_the_leg_rim_to_the_bound_from_the_lens():
    bound = forage2d.WALL_NEAR[0]
    r = frame(1., walls=[round(bound, 3)] + [2.] * 6, heading=math.pi / 2)
    hit, = risk.readings(r, 0., "walls")
    xy = risk.relative(hit, r, 0.)[:, :2]
    distances = np.linalg.norm(xy, axis=1)
    assert world2d.RADIUS <= min(distances) < world2d.RADIUS + .005
    lens = xy - [forage2d.CAMERA_X, 0.]
    assert bound - .005 < max(np.linalg.norm(lens, axis=1)) <= bound
    angles = np.arctan2(lens[:, 1], lens[:, 0])
    assert np.all((-forage2d.FIELD <= angles) & (angles < -forage2d.FIELD + risk.HALF))
    old = risk.relative(hit, r, .5)
    assert not np.allclose(old[:, :2], xy)


def test_one_return_cannot_vote_twice_and_a_turn_can_move_it_behind():
    r = frame(1., walls=[2.] * 3 + [.63] + [2.] * 3)
    hit, = risk.readings(r, 0., "walls")
    command = np.asarray(r["command"])
    once = risk.sweep([hit], r, 0., np.zeros(3), command)
    assert 0 < once[0] < len(risk.SAMPLES)
    assert risk.sweep([hit, hit], r, 0., np.zeros(3), command) == once
    assert risk.sweep([hit], frame(2., heading=math.pi), 0., np.zeros(3), command)[0] == 0
    assert risk.sweep([hit], r, 0., command, np.zeros(3))[0] == 0


def test_held_echo_expires_and_zero_translation_does_not_refresh_it():
    log = [frame(1., reading=.2, command=[0., 0., 0.]),
           frame(2., reading=.2, sonar_fresh=False), frame(4., reading=.2, sonar_fresh=False)]
    still, moving, expired = risk.replay("w", log)
    assert not any(still[key] for key in risk.METHODS)
    assert moving["sweep"] and moving["sweep_when"] == 1.
    assert expired["sonar"] and not expired["sweep"]


def test_horizon_uses_the_current_command_not_the_next_observation_or_action():
    now = frame(1., reading=.45)
    future = frame(2., reading=.15, command=[1., -.5, 0.], heading=math.pi)
    short, = edge.replay("w", [now], "walls", 0, "sent")
    long, = edge.replay("w", [now], "walls", 0, "sent", quarters=8)
    assert not short["echo"] and long["echo"]
    assert next(edge.replay("w", [now, future], "walls", 0, "sent", quarters=8)) == long


def test_warning_must_precede_the_gap_not_the_push_and_clock_error_can_change_the_verdict():
    event = dict(gap_video=11., end_video=13., lag=1., evidence="push")
    rows = [dict(action="sent", time=t, forward=1., left=0., sweep_count=60, sweep_green_count=60,
                 **{k: 1 for k in risk.METHODS})
            for t in (7., 9.5, 11.)]
    rows.append(dict(rows[0], time=8., forward=0., sweep_count=255))
    early, nominal, late = [w for w in risk.windows("w", rows, event) if w["method"] == "sweep"]
    assert early["first"] == nominal["first"] == 7.
    assert nominal["lead"] == 3. and nominal["late"] == 11. and nominal["peak"] == 60
    assert late["first"] == 9.5
    assert not any(w["flag"] for w in risk.windows("w", rows[2:], event))
