"""
The stock gaits of the real robot, from the Hiwonder SDK, replayed in the simulation:

- "sdk": ik.go_forward(ik.initial_pos, 2, 50, 80, 1), the walking of the joystick, the remote control of the app and
  the demos: 10 servo commands per step cycle, 80 ms each, 50 mm steps. Its library is compiled, so the commands were
  recorded on the robot (robot/capture_sdk_gait.py, robot/captures/sdk_gait_capture.json).
- "app-low", "app-middle": the action groups go_forward_low and go_forward_middle (action_groups/*.d6a in the SDK),
  played by the forward buttons of the app: 4 keyframes per cycle, without inverse kinematics.

A servo moves to its position at an even speed in the time it is given. The positions (0-1000) are turned into the
joint angles of the model by a linear fit to what the inverse kinematics of the SDK commands for 27 positions of each
foot around its stand (robot/calibrate_sdk_ik.py, robot/captures/sdk_ik_calibration.json), within 3 positions, 0.7
degrees: the SDK takes the tibia 136.5 mm long, the model 137.7.
"""
import numpy as np

from spider.model import stand_pose

# For each leg of model.LEGS: the servos of its coxa, femur and tibia, and for each servo position = k * angle + b.
CALIBRATION = [
    ((7, 8, 9), (238.4, -237.7, 241.2), (546.2, 503.7, 717.0)),
    ((4, 5, 6), (237.7, -235.8, 239.2), (499.7, 502.7, 712.8)),
    ((1, 2, 3), (238.4, -237.7, 241.2), (452.8, 503.7, 717.0)),
    ((10, 11, 12), (238.4, 237.7, -241.2), (546.2, 495.3, 282.0)),
    ((13, 14, 15), (237.7, 235.8, -239.2), (499.7, 496.3, 286.2)),
    ((16, 17, 18), (238.4, 237.7, -241.2), (452.8, 495.3, 282.0)),
]

# Servo positions of servos 1-18 in each keyframe, and the seconds each keyframe takes.
SDK = [
    (463, 395, 293, 469, 346, 208, 557, 389, 272, 569, 643, 757, 484, 620, 769, 473, 628, 716),
    (470, 399, 301, 469, 380, 232, 566, 387, 266, 569, 613, 735, 473, 619, 768, 473, 599, 695),
    (477, 402, 311, 480, 380, 231, 575, 385, 260, 560, 611, 729, 462, 619, 766, 466, 603, 704),
    (463, 358, 266, 492, 379, 230, 557, 350, 245, 552, 609, 722, 484, 663, 799, 458, 605, 712),
    (447, 334, 238, 503, 379, 230, 541, 339, 249, 543, 606, 714, 507, 683, 812, 450, 608, 719),
    (430, 356, 242, 515, 379, 230, 526, 371, 283, 536, 604, 706, 530, 653, 791, 442, 610, 727),
    (430, 386, 264, 526, 380, 231, 526, 400, 304, 529, 600, 698, 530, 619, 767, 433, 612, 733),
    (439, 388, 270, 537, 380, 233, 533, 396, 295, 522, 597, 688, 519, 619, 768, 424, 614, 739),
    (447, 390, 277, 515, 336, 200, 541, 394, 287, 536, 641, 733, 507, 620, 769, 442, 649, 754),
    (456, 393, 285, 492, 316, 187, 549, 391, 280, 552, 665, 761, 496, 620, 769, 458, 660, 750),
]
APP_LOW = [
    (525, 312, 200, 475, 238, 200, 525, 312, 200, 525, 762, 800, 475, 688, 800, 525, 762, 800),
    (525, 312, 200, 475, 312, 200, 525, 312, 200, 525, 688, 800, 475, 688, 800, 525, 688, 800),
    (475, 238, 200, 525, 312, 200, 475, 238, 200, 475, 688, 800, 525, 762, 800, 475, 688, 800),
    (475, 312, 200, 525, 312, 200, 475, 312, 200, 475, 688, 800, 525, 688, 800, 475, 688, 800),
]
APP_MIDDLE = [
    (575, 500, 312, 425, 425, 312, 575, 500, 312, 575, 575, 688, 425, 500, 688, 575, 575, 688),
    (575, 500, 312, 425, 500, 312, 575, 500, 312, 575, 500, 688, 425, 500, 688, 575, 500, 688),
    (425, 425, 312, 575, 500, 312, 425, 425, 312, 425, 500, 688, 575, 575, 688, 425, 500, 688),
    (425, 500, 312, 575, 500, 312, 425, 500, 312, 425, 500, 688, 575, 500, 688, 425, 500, 688),
]
GAITS = {
    "sdk": (SDK, [0.08] * 10),
    "app-low": (APP_LOW, [0.1] * 4),
    "app-middle": (APP_MIDDLE, [0.15, 0.1, 0.15, 0.1]),
}
START = 0.28


def angles(positions):
    """Joint angles of the model (model.LEGS order: coxa, femur, tibia) for the positions of servos 1-18."""
    return np.array([(positions[s - 1] - b) / k for servos, ks, bs in CALIBRATION for s, k, b in zip(servos, ks, bs)])


class Gait:
    """Keyframes played in a loop after moving from the stand to the first one in START seconds."""

    def __init__(self, name):
        frames, seconds = GAITS[name]
        self.frames = [angles(f) for f in frames]
        # Segment i moves from keyframe i to the next one, in the time of the next one.
        self.ends = np.cumsum(np.roll(seconds, -1))
        self.stand = np.array(stand_pose()).ravel()

    def __call__(self, t):
        """Commanded joint angles t seconds after the start."""
        if t < START:
            return self.stand + (self.frames[0] - self.stand) * t / START
        t = (t - START) % self.ends[-1]
        i = min(int(np.searchsorted(self.ends, t, side="right")), len(self.frames) - 1)
        begin = self.ends[i - 1] if i else 0.0
        share = (t - begin) / (self.ends[i] - begin)
        current, following = self.frames[i], self.frames[(i + 1) % len(self.frames)]
        return current + (following - current) * share
