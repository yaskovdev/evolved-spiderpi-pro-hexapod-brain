"""Exp455. What the client could know at an acknowledgement, distinct from the gait's log."""
import math

import numpy as np

from robot import motion_replay
from robot.return_body import HZ

METHODS = ("still", "zero", "prior", "intent", "copy", "gait")


def orders(walk, body, decisions, clock, proposals):
    guarded = walk.startswith("b")
    if len(proposals) != (len(decisions) if guarded else 0):
        raise ValueError(f"missing or extra proposals on {walk}")
    previous = np.zeros(3)
    for i, (decision, row) in enumerate(zip(decisions, clock, strict=True)):
        request = decision["robot_clock"] - body["began"]
        lag = decision["sent_time"] - decision["time"]
        ack = math.ceil((request + lag) * HZ)
        if (int(row["decision"]) != i + 1 or float(row["request"]) != request or
                float(row["ack_s"]) != lag or int(row["ack"]) != ack):
            raise ValueError(f"wrong clock at {walk} {i + 1}")
        sent = np.array(decision["command"])
        np.testing.assert_array_equal(sent, [float(row[k]) for k in ("turn", "forward", "side")])
        status = "rest" if decision["lie"] else "same" if np.array_equal(previous, sent) else "switch"
        if row["status"] != status or bool(row["tick"]) != (status == "switch"):
            raise ValueError(f"unmatched gait change at {walk} {i + 1}")
        proposal = sent.copy()
        if guarded:
            step = proposals[i]
            if (float(step["time"]) != decision["time"] or float(step["max_error"]) >= .01
                    or not int(step["matched_ticks"])):
                raise ValueError(f"unmatched proposal at {walk} {i + 1}")
            np.testing.assert_array_equal(sent[1:], [float(step["sent_f"]), float(step["sent_s"])])
            if int(step["changed"]):
                proposal[1:] = np.round([float(step["forward"]), float(step["side"])], 3)
        yield dict(walk=walk, decision=i + 1, ack=ack, status=status,
                   tick=int(row["tick"]) if row["tick"] else None, turn=sent[0],
                   forward=sent[1], side=sent[2], proposed_f=proposal[1], proposed_s=proposal[2],
                   changed=int(not np.array_equal(sent, proposal)))
        previous = sent


def copies(rows, ticks):
    """Credit a decision even if the sent order repeats and there is no observable gait switch."""
    streams = {k: np.zeros((ticks, 3)) for k in ("zero", "prior", "intent", "copy")}
    zero = previous = np.zeros(3)
    last = -1
    for r in rows:
        ack = r["ack"]
        if ack <= last:
            raise ValueError("unordered acknowledgements")
        last = ack
        sent = np.array([r["turn"], r["forward"], r["side"]])
        proposal = np.array([r["turn"], r["proposed_f"], r["proposed_s"]])
        for name, action in (("prior", previous), ("intent", proposal), ("copy", sent)):
            streams[name][ack:] = zero if r["status"] == "rest" else action
        previous = sent
    return streams


def paths(rows, values):
    gait, yaw = values["command"], values["yaw_rate"]
    n = len(yaw)
    replay = np.zeros_like(gait)
    for r in rows:
        if r["tick"] is not None:
            replay[r["tick"]:] = r["turn"], r["forward"], r["side"]
    np.testing.assert_array_equal(replay, gait)
    tape = copies(rows, n)
    trace = {k: motion_replay.odometry(v, yaw, True) for k, v in tape.items()}
    trace["still"] = np.zeros_like(trace["zero"])
    trace["gait"] = motion_replay.odometry(gait, yaw, True)
    if trace["zero"][:, :2].any():
        raise ValueError("gyro alone caused travel")
    for name in tape:
        np.testing.assert_array_equal(trace[name][:, 2], trace["gait"][:, 2])
    for i, r in enumerate(rows):
        cut = min(r["ack"], n)
        for name, actions in copies(rows[:i], cut).items():
            np.testing.assert_array_equal(actions, tape[name][:cut])
            np.testing.assert_array_equal(motion_replay.odometry(actions, yaw[:cut], True),
                                          trace[name][:cut + 1])
    changed = np.any(tape["copy"] != tape["intent"], axis=1)
    first = np.flatnonzero(changed)[0] if changed.any() else n
    np.testing.assert_array_equal(trace["copy"][:first + 1], trace["intent"][:first + 1])
    return trace, changed
