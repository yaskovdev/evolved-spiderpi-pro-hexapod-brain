import numpy as np
import pytest

from robot import mat_replay, tentative_rest as rest, tentative_trial


def test_expiry_is_inclusive_and_each_memory_keeps_its_first_call():
    early = dict(age=10., chance=.5, sheet=.4)
    late = dict(age=11., chance=.75, sheet=.7)
    assert rest.calls([early, late]) == dict(once=early, ten=early, sheet=late)
    assert rest.calls([late]) == dict(once=late, ten=None, sheet=late)


@pytest.mark.parametrize("busy,second", [(True, False), (False, True)])
def test_second_sighting_or_existing_request_closes_the_opportunity(busy, second):
    obs = [mat_replay.reading(1., [0., 0.], 0., distance=.8),
           mat_replay.reading(5., [.5, 0.], 0., distance=.7 if second else 0.),
           mat_replay.reading(9., [.9, 0.], 0.)]
    assert [r["index"] for r in rest.opportunities(obs, [False, busy, False])] == [0]


def test_provisional_stop_reads_only_decision_pose_and_never_changes_the_steering_input():
    d = np.zeros((3, 18))
    d[:, 0] = [25, 50, 75]
    d[:, 11] = np.inf
    d[0, 1:4] = 1., 0., .6
    d[2, 1:4] = 1., 0., .7
    q = np.zeros((3, 6))
    q[:, 0] = d[:, 0]
    s = np.zeros((16, 6))
    s[10, 0] = .7
    before = d.copy()
    result = rest.calls(rest.replay(d, s, q))
    assert result["once"]["time"] == 2.
    assert result["sheet"] is None
    assert rest.calls(rest.replay(d[:2], s[:11], q[:2])) == result
    np.testing.assert_array_equal(d, before)


def test_touch_may_change_during_lowering_but_not_between_request_and_delivery():
    base = dict(queue=np.array([[25, 28, 0, 1, 0, 0]]), action=np.zeros((40, 4)), q=np.zeros((50, 3)),
                touch=np.zeros(980), belly=np.zeros(980), decision=np.zeros((1, 18)), initial=np.zeros(2),
                signal=np.zeros((9, 6)), yaw=np.zeros(40), feedback=np.array([[29, 29]]),
                detection=np.zeros((1, 9)), error=np.zeros((1, 2)))
    alt = dict(base, queue=np.array([[25, 28, 0, 0, 0, 1]]), action=base["action"][:28],
               signal=base["signal"][:6], yaw=base["yaw"][:28], touch=base["touch"].copy())
    alt["touch"][28 * 20] = 1
    tentative_trial.prefix(base, alt, 0)
    alt["touch"][28 * 20 - 1] = 1
    with pytest.raises(AssertionError):
        tentative_trial.prefix(base, alt, 0)
