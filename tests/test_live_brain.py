"""robot/live_brain.py's dry plates, pose and camera walls: python -m pytest tests/test_live_brain.py (seconds)."""
import json
import math
import runpy
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "robot"))
import live_brain  # noqa: E402
import session  # noqa: E402
from spider import forage2d  # noqa: E402


def test_bounded_walk_refuses_missing_or_hot_servo_even_when_pack_is_full():
    ids = [*range(1, 19), *range(21, 26)]
    health = dict(battery=12., temp=dict.fromkeys(ids, 40), vin=dict.fromkeys(ids, 11900))
    assert session.ready(health)
    assert not session.ready(dict(health, vin={**health["vin"], 22: None}))
    assert not session.ready(dict(health, temp={**health["temp"], 5: 72}))
    assert not session.ready(dict(health, battery=11.1))


def test_single_walk_terminates_on_loss_of_power_data_or_control(monkeypatch):
    clock = 100.
    monkeypatch.setattr(session.time, "monotonic", lambda: clock)
    limit = session.ReturnLimit(25)
    assert limit.check(12000, 0., 1., 0.90, False) is None
    assert limit.check(None, 0.5, 1., 0.90, False) is None
    clock += 2.1
    assert limit.check(None, 0., 1., 0.90, False) == "no voltage"
    assert limit.check(12000, 2., 1., 0.90, False) == "link"
    assert limit.check(11100, 0., 1., 0.90, False) == "battery"
    assert limit.check(12000, 0., 1., 0.24, False) == "near echo"
    assert limit.check(12000, 0., -1., 0.24, False) is None
    clock += 23.
    assert limit.check(12000, 0., 1., 0.90, False) == "time"


def test_local_stop_cannot_be_cleared_by_a_message_during_lie_down(monkeypatch):
    monkeypatch.setitem(sys.modules, "common.ros_robot_controller_sdk", types.SimpleNamespace(Board=None))
    monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=None))
    for module in ("sonar_probe", "walk_brain"):
        monkeypatch.setitem(sys.modules, module, types.ModuleType(module))
    server = runpy.run_path(str(Path(live_brain.__file__).with_name("body_server.py")))["Body"]({})
    server.stop, server.end = "stall", True
    client = live_brain.Body.__new__(live_brain.Body)
    messages = []
    client.stream = types.SimpleNamespace(write=messages.append, flush=lambda: None,
                                          readline=lambda: json.dumps(server.told(json.loads(messages.pop()), None)))
    with pytest.raises(live_brain.ApproachStopped, match="stall"):
        client.tell([0., 1., 0.], lie=False, frame=True)
    assert server.end and server.lie and server.command == [0., 0., 0.]


def test_delayed_decision_logs_the_pose_it_saw_and_keeps_the_intervening_walk(tmp_path, monkeypatch):
    now, observed = 0., []

    def wait(seconds):
        nonlocal now
        now += seconds

    def tell(command, lie, **kwargs):
        return dict(heading=now / 10, time=now, tags=[], reading=1., lying=False)

    def brain(o):
        observed.append(o)
        if len(observed) == 3:
            wait(3.5)
        return np.array([[0., 1., 0., -1.]])

    brain.memory = types.SimpleNamespace(mat_slam=None)
    monkeypatch.setattr(live_brain, "time", types.SimpleNamespace(time=lambda: now, sleep=wait))
    monkeypatch.setattr(live_brain, "Body", lambda *_: types.SimpleNamespace(tell=tell))
    monkeypatch.setattr(live_brain, "world_of", lambda *_: dict(model="", life=600., pad=0.15, charge=120.))
    monkeypatch.setattr(live_brain.planner2d, "Model", lambda _: None)
    monkeypatch.setattr(live_brain.planner2d, "reflex_of", lambda *args, **kwargs: brain)
    monkeypatch.setattr(forage2d, "MATS", False)
    monkeypatch.setattr(live_brain.mat_slam, "SLAM", None)
    path = tmp_path / "walk.jsonl"
    np.savez(tmp_path / "test.npz", params=np.zeros(1))
    monkeypatch.setattr(sys, "argv", ["live_brain", str(tmp_path / "test.npz"), "--out", str(path), "--seconds", "7"])
    live_brain.main()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    delayed = rows[2]
    assert delayed["time"] == 3. and delayed["sent_time"] == 6.5
    assert delayed["pos"] == pytest.approx(observed[2]["pos"][0], abs=0.00051)
    assert delayed["heading"] == pytest.approx(observed[2]["heading"][0])
    assert delayed["sent_heading"] == 0.65
    assert rows[3]["pos"][0] > delayed["sent_pos"][0] > delayed["pos"][0] + 0.4


def test_a_plate_gives_what_it_holds_then_stays_dark_until_it_holds_reappear_of_its_reserve():
    plates = live_brain.Plates(0.5, (1200.0, 2400.0), np.random.default_rng(0))
    plates.meet(7, 0.0)
    held = plates.stock[7]
    assert forage2d.STOCKED[0] * 0.5 <= held <= forage2d.STOCKED[1] * 0.5
    assert sum(plates.take(7, 1 / 120) for _ in range(120)) == pytest.approx(held)
    assert 7 in plates.dark
    dark_for = forage2d.REAPPEAR * 0.5 / plates.fill[7]
    assert 600.0 <= dark_for <= 1200.0
    plates.refilled(0.99 * dark_for)
    assert 7 in plates.dark
    plates.refilled(0.02 * dark_for)
    assert 7 not in plates.dark


def test_a_plate_met_late_has_refilled_since_the_start():
    plates = live_brain.Plates(0.5, (1200.0, 2400.0), np.random.default_rng(0))
    plates.meet(7, 3000.0)
    assert plates.stock[7] == 0.5


def test_a_dark_plates_tag_puts_the_pose_right_but_is_not_seen():
    pose = live_brain.Pose()
    tag = (7, 0.0, 1.0, math.pi)
    assert pose.saw([tag])[0]
    pose.pos += [0.2, 0.0]
    seen, *_ = pose.saw([tag], hidden={7})
    assert not seen
    assert pose.pos[0] == pytest.approx(0.2 - live_brain.TRUST * 0.2)


def test_the_cameras_rays_read_as_the_flat_worlds_and_one_without_floor_only_says_near():
    reach, near = forage2d.WALL_REACH, forage2d.WALL_NEAR
    # eyes_video.rays: (angle, column, row, distance, no floor in sight, nothing within reach), right ray first.
    rays = [(0, 0, 0, reach, False, True), (0, 0, 0, 1.2, False, False),
            (0, 0, 0, 0.655, True, False),  # behind the claws the robot's own limit is beyond WALL_NEAR's
            (0, 0, 0, 0.3, False, False), (0, 0, 0, 1.5, False, True),  # the horizon nearer than the reach
            (0, 0, 0, reach, False, True), (0, 0, 0, reach, False, True)]
    walls = live_brain.walls_of(rays, near=True)
    assert walls.tolist() == [reach, 1.2, near[2], near[3], reach, reach, reach]
    assert forage2d.wall_bound(walls, True).tolist() == [False, False, True, True, False, False, False]
    assert live_brain.walls_of(rays, near=False).tolist() == [reach, 1.2, 0.655, 0.3, reach, reach, reach]


def test_a_mat_seen_again_within_merge_puts_the_pose_right_one_farther_is_new_and_a_dark_one_is_told_apart():
    pose = live_brain.Pose(confirm=1)
    (seen, bearing, distance, which, normal), dark, keys = pose.saw_mats([(0.0, 1.0)])
    assert seen and which == 0 and keys == [0] and not dark[0]
    assert pose.tags[0][1] == pytest.approx([forage2d.CAMERA_X + 1.0, 0.0])
    assert normal == pytest.approx([-1.0, 0.0])  # the line of sight, mat to eye
    pose.pos += [0.2, 0.0]
    *_, keys = pose.saw_mats([(0.0, 1.0)])
    assert keys == [0] and len(pose.tags) == 1
    assert pose.pos[0] == pytest.approx(0.2 - live_brain.TRUST * 0.2)
    lit, dark, keys = pose.saw_mats([(math.radians(30), 1.5)], hidden={0})
    assert keys == [1] and lit[0] and lit[3] == 1 and not dark[0]
    lit, dark, _ = pose.saw_mats([(0.0, 1.0), (math.radians(30), 1.5)], hidden={0})
    assert lit[3] == 1 and dark[0] and dark[3] == 0
    lit, dark, keys = pose.saw_mats([(0.0, 0.45)])  # under the claws, as the tagless world: mapped, not seen
    assert keys == [0] and not lit[0]


def test_a_new_mat_is_mapped_once_seen_in_confirm_decisions_and_a_lone_sighting_expires():
    pose = live_brain.Pose(merge=0.75, confirm=2, expire=5.0)
    lit, _, keys = pose.saw_mats([(0.0, 1.0)], now=0.0)
    assert not lit[0] and keys == [] and pose.tags == {} and len(pose.candidates) == 1
    lit, _, keys = pose.saw_mats([(0.0, 1.0)], now=1.0, new=False)  # held while lying: confirms nothing
    assert keys == [] and pose.tags == {}
    lit, _, keys = pose.saw_mats([(0.0, 1.2)], now=2.0)
    assert lit[0] and keys == [0] and pose.candidates == []
    assert pose.tags[0][1] == pytest.approx([forage2d.CAMERA_X + 1.1, 0.0])  # the sightings' mean
    pose.saw_mats([(math.radians(30), 1.5)], now=3.0)
    _, _, keys = pose.saw_mats([(math.radians(30), 1.5)], now=9.0)  # 6 s later: the first one forgotten
    assert keys == [] and len(pose.tags) == 1 and len(pose.candidates) == 1


def test_mat_merge_radius_is_the_poses():
    pose = live_brain.Pose(merge=1.0, confirm=1)
    pose.saw_mats([(0.0, 1.0)])
    _, _, keys = pose.saw_mats([(0.0, 1.9)])
    assert keys == [0] and len(pose.tags) == 1


def test_with_the_mat_filter_mats_are_placed_and_matched_from_its_pose_and_marks_and_pos_stays_dead_reckoned():
    from spider import mat_slam
    pose = live_brain.Pose(confirm=1)
    *_, keys = pose.saw_mats([(0.0, 1.0)])
    slam = mat_slam.MatSlam(1, 4)
    slam.known[0, 1] = True
    slam.mean[0, mat_slam.BASE + 2:mat_slam.BASE + 4] = [1.3, 0.1]
    memory = types.SimpleNamespace(pos=np.array([[0.5, 0.0]]), heading=np.array([0.1]))
    # The world's mat is the filter's mark 1 once the filter took this decision's sighting for it; till then (a mat
    # the filter has not mapped) no charge is counted on it.
    slam.which = {"which": np.array([-1])}
    pose.link(keys, slam)
    pose.believe(slam, memory)
    assert pose.charged_by() == [] and pose.tags[0][1] == pytest.approx([forage2d.CAMERA_X + 1.0, 0.0])
    slam.which = {"which": np.array([1])}
    pose.link(keys, slam)
    pose.believe(slam, memory)
    assert pose.charged_by() == [0] and pose.tags[0][1] == pytest.approx([1.3, 0.1])
    assert pose.where()[0] == pytest.approx([0.5, 0.0]) and pose.where()[1] == pytest.approx(0.1)
    *_, keys = pose.saw_mats([(0.0, 0.6)])
    assert keys == [0] and pose.pos == pytest.approx([0.0, 0.0])
    record = live_brain.slam_record(slam, pose)
    assert record["believed"] == [0.5, 0.0] and record["refused"] == 0
