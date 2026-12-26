"""
Runs on the SpiderPi Pro: whether the robot sits on a charging mat, from a GPIO pin. The mat's two rings carry a small
voltage; the robot's two belly contacts feed it through a diode bridge (either way round) and a resistor to an
optocoupler's LED, whose transistor pulls the pin low: low means contact. Both contacts on one ring give no voltage, so
no contact, as a real charger would give no charge there.

The contacts bounce as the robot settles and walks, so the pin is read RATE times a second and debounced: charging
starts after the contact has held for ON s, and ends after it has been gone for OFF s. Each reading also tells the
share of the time in contact and the contact's flickers since the last one.

    python3 charge_sense.py 17 [seconds=60]   # prints the pin's state each second (BCM numbering)
"""
import sys
import threading
import time

RATE = 100.0
ON = 0.3
OFF = 0.3


class Debounce:
    """The contact's raw levels in, charging out: on after ON s of contact, off after OFF s without it."""

    def __init__(self, on=ON, off=OFF):
        self.on, self.off = on, off
        self.charging = False
        self.level, self.since = None, None
        self.flickers, self.contact_time, self.total_time, self.last = 0, 0.0, 0.0, None

    def update(self, level, now):
        level = bool(level)
        if self.last is not None:
            period = now - self.last
            self.total_time += period
            if self.level:
                self.contact_time += period
        self.last = now
        if level != self.level:
            if self.level is not None:
                self.flickers += 1
            self.level, self.since = level, now
        held = now - self.since
        if level and not self.charging and held >= self.on:
            self.charging = True
        elif not level and self.charging and held >= self.off:
            self.charging = False
        return self.charging

    def reading(self):
        """charging, the share of the time in contact and the flickers since the last reading."""
        share = self.contact_time / self.total_time if self.total_time > 0 else float(bool(self.level))
        answer = {"charging": self.charging, "contact": round(share, 3), "flickers": self.flickers}
        self.flickers, self.contact_time, self.total_time = 0, 0.0, 0.0
        return answer


class ChargeSense:
    """The pin (BCM) read RATE times a second in a thread of its own; reading() as Debounce's."""

    def __init__(self, pin, on=ON, off=OFF):
        from gpiozero import DigitalInputDevice  # only on the robot
        # Pulled up: the optocoupler's transistor pulls it low on contact, which gpiozero then calls active.
        self.pin = DigitalInputDevice(pin, pull_up=True)
        self.debounce = Debounce(on, off)
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            level = self.pin.is_active
            with self.lock:
                self.debounce.update(level, time.monotonic())
            time.sleep(1 / RATE)

    def reading(self):
        with self.lock:
            return self.debounce.reading()

    def close(self):
        self.running = False
        self.pin.close()


if __name__ == "__main__":
    sense = ChargeSense(int(sys.argv[1]))
    seconds = float(dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a).get("seconds", 60))
    try:
        for _ in range(int(seconds)):
            time.sleep(1)
            print(sense.reading(), flush=True)
    finally:
        sense.close()
