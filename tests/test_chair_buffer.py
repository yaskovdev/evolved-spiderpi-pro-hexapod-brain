import json

import numpy as np
import pytest

from robot import chair_buffer, chair_buffer_report, chair_buffer_trial, return_scan
from spider import world2d


@pytest.mark.parametrize("mode", chair_buffer.EXTRA)
def test_route_packets_exclude_the_current_poll_and_keep_the_camera_poses(mode):
    scan = chair_buffer.Scan(mode, None)
    observe = chair_buffer.sender(mode, scan.packets.append)
    samples = np.zeros((36, 4))
    samples[:, 2] = np.arange(len(samples)) * .02
    samples[:, 3] = 1. + samples[:, 2]
    samples[[10, 19, 35], 3] = [.32, .40, .12]
    for sample in samples:
        observe(sample)
    scan.buffer = samples[11:].copy()
    scan.buffer[4::5, 3] = samples[14:35:5, 3]
    original = scan.buffer.copy()
    scan.distance[0] = 1.4
    scan.route_points(0, 0., 0.)
    expected = chair_buffer_trial.delivered(dict(signal=samples), 175, mode)
    np.testing.assert_array_equal(scan.sweep, expected)
    np.testing.assert_array_equal(scan.buffer, original)
    assert .12 not in scan.sweep[:, 3]
    assert (.32 in scan.sweep[:, 3]) == (mode != "stamp")
    assert .40 in scan.sweep[:, 3]
    assert scan.sweep[scan.sweep[:, 3] == .40, 2].item() == samples[20 if mode == "batch" else 19, 2]


def test_nearest_keeps_the_first_minimum_and_does_not_invent_a_return():
    empty = [(0., 0., 0., world2d.SONAR_MAX)] * return_scan.RATE
    packet = empty.copy()
    packet[1] = (0., 0., .2, .46)
    packet[2] = (0., 0., .3, .46)
    packet[3] = (0., 0., .4, 0.)
    seen = np.asarray(chair_buffer.packet(packet, "nearest"))
    np.testing.assert_array_equal(seen[seen[:, 3] < world2d.SONAR_MAX], [packet[1]])
    assert np.all(np.asarray(chair_buffer.packet(empty, "nearest"))[:, 3] == world2d.SONAR_MAX)


def test_missed_short_evidence_is_a_property_of_the_whole_sweep():
    samples = np.zeros((return_scan.BLOCK, 4))
    samples[:, 3] = world2d.SONAR_MAX

    def missed():
        return chair_buffer_report.missed(dict(packets=json.dumps(samples.tolist())))

    samples[0, 3] = 0.
    samples[1, 3] = .60
    assert not missed()
    samples[1, 3] = .59
    assert missed()
    samples[-1, 3] = .55
    assert not missed()


def test_changing_how_many_readings_were_used_cannot_by_itself_change_the_order():
    r = dict(trigger_tick="50", mark_tick="75", depart="200", bend=".24", goal="0", used="5")
    other = dict(r, used="23")
    with pytest.raises(ValueError, match="different route"):
        chair_buffer_trial.fork(r, other, "200")
    other["goal"] = "3"
    chair_buffer_trial.fork(r, other, "200")
    with pytest.raises(ValueError, match="different route"):
        chair_buffer_trial.fork(r, other, "175")
