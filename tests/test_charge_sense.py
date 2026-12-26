"""robot/charge_sense.py's debounce: python -m pytest tests/test_charge_sense.py (instant)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "robot"))
import charge_sense  # noqa: E402


def feed(debounce, levels, step=0.01, start=0.0):
    return [debounce.update(level, start + i * step) for i, level in enumerate(levels)]


def test_charging_starts_only_after_the_contact_holds_and_ends_only_after_it_is_gone_long_enough():
    d = charge_sense.Debounce(on=0.3, off=0.3)
    states = feed(d, [True] * 40)
    assert not any(states[:30]) and all(states[31:])
    # A gap shorter than OFF keeps it charging; a long one ends it.
    states = feed(d, [False] * 20 + [True] * 5 + [False] * 40, start=0.4)
    assert all(states[:50]) and not states[-1]


def test_bouncing_contact_never_charges_and_its_flickers_and_share_are_told():
    d = charge_sense.Debounce(on=0.3, off=0.3)
    assert not any(feed(d, [True, True, False] * 50))
    reading = d.reading()
    assert reading["charging"] is False
    assert reading["flickers"] == 99
    assert abs(reading["contact"] - 2 / 3) < 0.02
    assert d.reading()["flickers"] == 0
