import numpy as np

from robot import view_route_trial as trial


def test_check_sees_the_current_reading_but_not_the_next_action_or_hidden_echo():
    from robot import echo_clock, return_body

    tick = return_body.HZ
    poll = tick // echo_clock.EVERY
    track = dict(signal=np.zeros((poll + 2, 6)), action=np.zeros((tick + 1, 4)), decision=np.zeros((2, 18)))
    track["decision"][:, 11:13] = np.nan

    def stamp():
        return trial.fingerprint(trial.delivered(track, tick))

    original = stamp()
    track["signal"][poll, 4:] = .2, 1.
    track["signal"][poll + 1, 3] = .5
    track["action"][tick, 2] = -.5
    track["decision"][0, -1] = 1.
    track["decision"][1, 1] = 1.
    assert stamp() == original
    track["signal"][poll, 3] = .2
    assert stamp() != original
    track["signal"][poll, 3] = -0.
    assert stamp() == original
    track["decision"][0, 4] = .35
    assert stamp() != original
