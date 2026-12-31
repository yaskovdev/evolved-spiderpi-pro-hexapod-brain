"""Exp392. Replay a cursor-based sonar stream on the Pi clock. No live driver imports."""
import json
import math
from collections import deque
from itertools import product

from robot import command_clock, echo_clock


class History:
    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("empty history")
        self.polls = deque(maxlen=capacity)
        self.seq = 0

    def append(self, stamp, yaw, raw):
        self.seq += 1
        self.polls.append([self.seq, stamp, yaw, raw])

    def reply(self, after):
        if not 0 <= after <= self.seq:
            raise ValueError("invalid cursor")
        rows = [r for r in self.polls if r[0] > after]
        return json.dumps(dict(seq=self.seq, missing=self.seq - after - len(rows), polls=rows), allow_nan=False)


def receive(packet, cursor):
    message = json.loads(packet)
    last = message["seq"]
    if last <= cursor:
        return cursor, 0, []
    missing, rows = message["missing"], message["polls"]
    if missing < 0 or not rows or [r[0] for r in rows] != list(range(cursor + missing + 1, last + 1)):
        raise ValueError("undeclared gap or repeated poll")
    return last, missing, rows


def samples(body, slack_ms):
    log = body["log"]
    polls = command_clock.polls(log, slack_ms / 1000.)
    yaw = 0.
    for k, tick in enumerate(log):
        if not k % echo_clock.EVERY:
            r = polls[k // echo_clock.EVERY]
            r["yaw"] = yaw
        if tick[3] is not None:
            yaw += math.radians((tick[3][5] - body["gyro_bias"][2]) / echo_clock.SCALE) / echo_clock.HZ
    return polls


def schedules(replies):
    # The source of a clipped maximum is not necessarily unique.
    choices = [[k // echo_clock.EVERY + 1 for k in r["ticks"]] for r in replies]
    for sources in product(*choices):
        if all(a < b for a, b in zip(sources, sources[1:])):
            yield sources


def packets(reads, replies, sources, capacity, omit=None):
    history = History(capacity)
    cursor = 0
    for r, last in zip(replies, sources, strict=True):
        for p in reads[history.seq:last]:
            # Old files only bracket the board read. Do not manufacture a precise timestamp.
            history.append([p["lo"], p["hi"]], p["yaw"], p["raw"])
        if r["decision"] == omit:
            continue
        packet = history.reply(cursor)
        end, missing, rows = receive(packet, cursor)
        if end != last or missing != max(0, last - cursor - capacity):
            raise ValueError("unreported packet loss")
        if receive(packet, end) != (end, 0, []) or receive(history.reply(end), end) != (end, 0, []):
            raise ValueError("duplicate delivery")
        expected = [[i + 1, [p["lo"], p["hi"]], p["yaw"], p["raw"]]
                    for i, p in enumerate(reads[cursor + missing:last], cursor + missing)]
        if rows != expected or rows[-1][1][0] > r["request"]:
            raise ValueError("corrupt or future observation")
        yield dict(decision=r["decision"], request=r["request"], source=end, missing=missing, rows=rows)
        cursor = end


def arrivals(batch):
    for packet in batch:
        for seq, (lo, hi), yaw, raw in packet["rows"]:
            yield dict(decision=packet["decision"], request=packet["request"], seq=seq,
                       tick=(seq - 1) * echo_clock.EVERY, lo=lo, hi=hi, raw=raw, yaw=yaw,
                       turn_deg=math.degrees(packet["rows"][-1][2] - yaw),
                       min_ms=max(0., packet["request"] - hi) * 1000, max_ms=(packet["request"] - lo) * 1000)


def arrivals_by_run(bursts, delivered):
    for b in bursts:
        if not b["complete"]:
            continue
        group = [r for r in delivered if b["first"] <= r["tick"] <= b["last"]]
        row = dict(**b, received=len(group), decision=None, tick=None, first_min_ms=None, first_max_ms=None,
                   min_ms=None, max_ms=None)
        if group:
            first = group[0]
            last = next(r for r in reversed(group) if r["decision"] == first["decision"])
            row.update(decision=first["decision"], tick=last["tick"], first_min_ms=first["min_ms"],
                       first_max_ms=first["max_ms"], min_ms=last["min_ms"], max_ms=last["max_ms"])
        yield row


def short(value):
    return value is not None and 0. < value < .6


def windows(batch, reads):
    history = deque(maxlen=5)
    for packet in batch:
        if packet["missing"]:
            history.clear()
        history.extend(r[-1] for r in packet["rows"])
        end = packet["source"]
        future = reads[end:end + 2]
        if len(history) < 5 or len(future) < 2 or None in history or any(p["raw"] is None for p in future):
            continue
        latest = int(short(history[-1]))
        earlier = any(short(v) for v in list(history)[:-1])
        yield dict(decision=packet["decision"], source=end, last=latest, history=latest or 2 * earlier,
                   target=int(any(short(p["raw"]) for p in future)))
