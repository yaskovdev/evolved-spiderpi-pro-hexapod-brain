"""Exp382. Place the same sonar readings at the poll or the decision, without changing the fast stop."""
import json

import numpy as np

from robot import echo_clock, return_scan
from spider import world2d

CELLS = ("all", "batch", "last", "prior", "snapshot")


def deliver(samples, cell):
    """Keep the fifth pose for the camera, even if its sonar reading is withheld."""
    if cell not in CELLS:
        raise ValueError(cell)
    data = np.array(samples, dtype=float, copy=True).reshape(-1, return_scan.RATE, 4)
    if cell == "batch":
        data[:, :, :3] = data[:, -1:, :3]
    elif cell != "all":
        source = -1 if cell == "last" else -2
        target = -2 if cell == "prior" else -1
        ranges = data[:, source, 3].copy()
        data[:, :, 3] = world2d.SONAR_MAX
        data[:, target, 3] = ranges
    return data.reshape(-1, 4)


class Buffer(list):
    def __init__(self, cell):
        super().__init__()
        self.cell = cell
        self.pending = []

    def append(self, sample):
        self.pending.append(sample)
        if len(self.pending) == return_scan.RATE:
            self.extend(deliver(self.pending, self.cell))
            self.pending.clear()


def turns():
    """Errors relative to the gyro at the board read. Do not compress away missing polls."""
    rate = return_scan.RATE
    for path in echo_clock.TURNS:
        with np.load(path) as z:
            data, _, direction = echo_clock.samples(json.loads(str(z["meta"]))["log"])
        end = (len(data["tick"]) - 1) // rate * rate
        for i in range(1, end + 1):
            last = ((i - 1) // rate + 1) * rate
            angle = data["angle"][last] - data["angle"][i]
            yield dict(turn=path.stem, direction=direction, tick=data["tick"][i], phase=i - last + rate,
                       received=data["tick"][last], usable=int(data["usable"][i]), echo=data["echo"][i],
                       error_deg=angle, outside=int(abs(angle) > 8.))
