from types import SimpleNamespace

import numpy as np
import pytest

from robot import client_step, search_trial
from spider import forage2d, mat_slam, world2d


def search(mode="step", *, sight=None, echoes=None, headings=None, clipped=False):
    scan = client_step.Scan(mode, (.188, .16, .088))
    memory = SimpleNamespace(pos=np.zeros((1, 2)), heading=np.zeros(1), now=0., mat_slam=mat_slam.MatSlam(1, 1))
    teacher = SimpleNamespace(memory=memory)
    orders = [np.zeros(3)]
    for i, yaw in enumerate(np.radians(headings or [0., 90., 90., 180., 270., 359., 360., 360., 365., 730.])):
        walls = np.full((1, 7), forage2d.WALL_REACH)
        if clipped and i == 2:
            walls[0, 3] = forage2d.WALL_NEAR[3]
        o = dict(alive=np.ones(1, bool), pos=memory.pos, heading=np.array([yaw]), walls=walls,
                 sonar_fresh=[True], reading=[(echoes or {}).get(i, 1.)], seen=[i == sight])
        command, _ = scan.decide(o, teacher, orders[-1][None], np.array([[.1, .3, 0., 0.]]))
        orders.append(command[0])
    return scan, np.array(orders[1:])


def test_step_and_wait_use_the_same_first_opportunity_for_only_two_decisions():
    wait, a = search("wait")
    step, b = search()
    assert wait.checks == step.checks and step.choice == wait.choice == 6
    np.testing.assert_array_equal(a[:6], b[:6])
    np.testing.assert_array_equal(a[6:8], 0.)
    np.testing.assert_array_equal(b[6:8], [[0., 0., .5]] * 2)
    assert (a[8:, 0] > 0.).all() and (b[8:, 0] > 0.).all()
    assert not b[8:, 2].any()


def test_one_report_permanently_releases_the_step_and_a_failed_recheck_aborts_it(monkeypatch):
    assert not search(sight=1)[0].checks
    scan, commands = search(sight=7)
    assert scan.lateral == {6: .5} and not commands[7].any() and commands[8, 0] > 0.
    original = client_step.step_guard.clearance

    def block_second(*args):
        return original(*args) if len(args) == 6 else -np.inf

    monkeypatch.setattr(client_step.step_guard, "clearance", block_second)
    scan, commands = search()
    assert scan.lateral == {6: .5} and commands[7, 0] > 0. and not commands[7:, 2].any()


@pytest.mark.parametrize("extra,checks", [([379., 450., 470.], 3), ([361.] * 7, 6)])
def test_veto_stops_at_quarter_turn_or_fifth_retry(extra, checks):
    yaw = [0., 90., 90., 360., *extra]
    scan, commands = search(headings=yaw, echoes=dict.fromkeys(range(len(yaw)), world2d.SONAR_MAX))
    assert len(scan.checks) == checks and scan.choice is None and not commands[:, 1:].any()


def test_two_distant_echoes_do_not_overrule_a_clipped_camera_sector_or_near_echo():
    assert search(clipped=True)[0].checks[0][1] == {}
    scan, _ = search(headings=[0., 90., 90., 70., 360.], echoes={3: .39})
    assert scan.choice is None


def test_first_permitted_retry_is_shared_and_no_third_order_is_issued():
    yaw = [0., 120., 120., 220., 360., 390., 390., 405.]
    step, commands = search(headings=yaw)
    wait, _ = search("wait", headings=yaw)
    assert step.checks == wait.checks and step.checks[0] == (4, {})
    assert step.choice == wait.choice == 5
    np.testing.assert_array_equal(commands[:, 2], [0., 0., 0., 0., 0., .5, .5, 0.])


def test_step_is_applied_at_delivery_not_request_and_can_miss_the_deadline():
    d = np.zeros((3, 18))
    d[:, 0], d[:, 11] = [25, 50, 75], np.inf
    track = dict(action=np.zeros((75, 4)), decision=d, touch=np.zeros(1500))
    queue = [(25, 27), (50, 70), (75, 77)]
    assert not search_trial.events(track, 0, lateral={2: .5}, queue=queue)["moved_before"]
    track["action"][27:70, 2] = -.5
    assert search_trial.events(track, 0, lateral={0: -.5}, queue=queue)["moved_before"]
    track["action"][50:70, 2] = 0.
    with pytest.raises(ValueError, match="unplanned"):
        search_trial.events(track, 0, lateral={0: -.5}, queue=queue)
