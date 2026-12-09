#!/usr/bin/env python3
"""
Runs on the SpiderPi Pro: measures the ultrasonic range finder, to fit the sonar of the flat world
(spider/world2d.py) to it. The protocol is on the wiki page "Measuring the sonar".

    python3 sonar_probe.py rate [seconds]
    python3 sonar_probe.py still DISTANCE ANGLE TARGET [seconds]

rate reads as fast as it can: how long a read takes and how often the value changes (the module may measure slower than
it is read). still reads 20 times a second, enough to see the noise and the dropouts, with the robot standing
DISTANCE metres from TARGET (a free-form label, e.g. wall, box, leg, ball), turned ANGLE degrees from facing it
squarely. Each prints a summary and appends its readings to sonar_probe.json.

The sensor (the Hiwonder I2C ultrasonic module with two RGB lights, the one in its SDK's Sonar.py) sits at 0x77 on I2C
bus 1: write register 0, read two bytes, the distance in millimetres. The SDK clips it to 5000; here it is kept raw. A
failed read is recorded as null. Needs no Hiwonder service stopped: it does not touch the servos.
"""
import json
import statistics
import sys
import time

from smbus2 import SMBus, i2c_msg

ADDRESS = 0x77
BUS = 1
LOG = "sonar_probe.json"


def read(bus):
    try:
        bus.i2c_rdwr(i2c_msg.write(ADDRESS, [0]))
        message = i2c_msg.read(ADDRESS, 2)
        bus.i2c_rdwr(message)
        return int.from_bytes(bytes(list(message)), "little")
    except OSError:
        return None


def metres(bus):
    """The range in metres, or None when the read failed."""
    value = read(bus)
    return None if value is None else value / 1000


def record(bus, seconds, period):
    readings = []
    start = time.monotonic()
    while (now := time.monotonic()) - start < seconds:
        value = read(bus)
        readings.append([round(now - start, 4), round(time.monotonic() - now, 5), value])
        if period:
            time.sleep(max(0.0, start + len(readings) * period - time.monotonic()))
    return readings


def summary(readings):
    values = [v for _, _, v in readings]
    good = [v for v in values if v is not None]
    reads = [r for _, r, _ in readings]
    changes = sum(a != b for a, b in zip(values, values[1:]))
    lines = [f"{len(values)} reads in {readings[-1][0]:.1f} s, a read takes {1000 * statistics.median(reads):.2f} ms "
             f"(max {1000 * max(reads):.2f}), the value changes {changes / readings[-1][0]:.1f} times a second",
             f"failed {values.count(None)}"]
    if good:
        lines.append(f"mm: median {statistics.median(good)}, mean {statistics.mean(good):.1f}, "
                     f"sd {statistics.pstdev(good):.1f}, min {min(good)}, max {max(good)}")
        counts = {}
        for v in good:
            counts[v] = counts.get(v, 0) + 1
        common = sorted(counts.items(), key=lambda c: -c[1])[:8]
        lines.append("most common: " + ", ".join(f"{v} ({c})" for v, c in common))
    return "\n".join(lines)


def save(entry):
    try:
        with open(LOG) as f:
            log = json.load(f)
    except FileNotFoundError:
        log = []
    log.append(entry)
    with open(LOG, "w") as f:
        json.dump(log, f)


def main():
    args = sys.argv[1:]
    if not args or args[0] not in ("rate", "still"):
        sys.exit(__doc__)
    entry = {"mode": args[0], "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args[0] == "rate":
        seconds, period = float(args[1]) if len(args) > 1 else 5.0, 0.0
    else:
        entry.update(distance=float(args[1]), angle=float(args[2]), target=args[3])
        seconds, period = float(args[4]) if len(args) > 4 else 10.0, 0.05
    with SMBus(BUS) as bus:
        entry["readings"] = record(bus, seconds, period)
    print(summary(entry["readings"]))
    save(entry)


if __name__ == "__main__":
    main()
