"""Exp424. Audit danger at decision time and intervention at matched frequency."""
from collections import defaultdict

import numpy as np

from robot import default_alarm, gain_sweep

METRICS = (*gain_sweep.METRICS, "saved_touch", "new_touch", "gained_clean", "lost_clean")


def changes(actual, original):
    dt, dc = (actual - original)[:, (0, 2)].T
    return np.column_stack((actual, dt < 0, dt > 0, dc > 0, dc < 0))


def matched(weights, step, offered, taken, original, proposal):
    """Expectation over subsets, re-matching the number of changes in each bootstrap sample."""
    if np.any(taken & ~offered):
        raise ValueError("changed without a proposal")
    result = (weights @ original).astype(float)
    for group in np.unique(step):
        eligible = offered & (step == group)
        number = weights @ eligible
        selected = weights @ (eligible & taken)
        fraction = np.divide(selected, number, out=np.zeros_like(number, dtype=float), where=number > 0)
        result += fraction[:, None] * (weights[:, eligible] @ (proposal - original)[eligible])
    return result


def interventions(group, batch, weights):
    step, offered, taken = (np.array([bool(r[k]) for r in batch]) for k in ("step", "offer", "alarm"))
    original = np.array([[*(r[k] & 1 for k in gain_sweep.METRICS[:-1]), int(r["contact_ms"].split(",")[0])]
                         for r in batch])
    base, offer, alarm = (changes(x, original) for x in
                          (original, gain_sweep.results(batch, "offer"), gain_sweep.results(batch, "alarm")))
    np.testing.assert_array_equal(alarm, np.where(taken[:, None], offer, base))
    expected = matched(weights, step, offered, taken, base, offer)
    actual = weights @ alarm
    delta = actual - expected
    low, high = np.percentile(delta[1:], [2.5, 97.5], axis=0)
    for j, metric in enumerate(METRICS):
        yield dict(group, offers=offered.sum(), taken=taken.sum(), metric=metric, original=base[:, j].sum(),
                   offer=offer[:, j].sum(), alarm=actual[0, j], matched=expected[0, j], net=delta[0, j],
                   low=low[j], high=high[j])


def bounds(batch):
    from robot import rank_routes

    limits = defaultdict(int)
    for row in batch:
        full = (1 << len(rank_routes.MENU)) - 1 if row["departure"] else 1
        menus = dict(original=1, free_switch=1 | (1 << row["offer"]),
                     free_route=full if row["warn_alarm"] else 1, any_route=full)
        for name, menu in menus.items():
            limits[name + "_min_touch"] += int(row["touch"] & menu == menu)
            limits[name + "_max_clean"] += int(bool(row["clean"] & menu))
        limits["no_departure_touch"] += int(not row["departure"]) * (row["touch"] & 1)
    return dict(limits)


def warnings(group, batch, weights, rate):
    lead = np.array([r["lead_s"] if r["departure"] else np.nan for r in batch])
    valid = lead >= 0.
    event = np.isfinite(lead[valid])
    weights = weights[:, valid]
    count = weights.sum(axis=1)
    if not count.all():
        raise ValueError("empty risk set")
    for name in (*default_alarm.WARNINGS, "rate"):
        scores = np.array([rate if name == "rate" else r["risk_" + name] for r in batch], float)[valid]
        error = weights @ ((scores - event)**2) / count
        if name == "alarm":
            primary = error
        low, high = np.percentile((primary - error)[1:], [2.5, 97.5])
        stats = dict(group, method=name, earlier=(lead < 0.).sum(), at_risk=len(event), strikes=event.sum(),
                     brier=error[0], alarm_minus=primary[0] - error[0], low=low, high=high,
                     warned=None, true_alarm=None, false_alarm=None, median_lead_s=None, below_one_s=None)
        if name != "rate":
            warn = np.array([bool(r["warn_" + name]) for r in batch])[valid]
            times = lead[valid][warn & event]
            stats.update(warned=warn.sum(), true_alarm=len(times), false_alarm=(warn & ~event).sum(),
                         median_lead_s=np.median(times) if len(times) else None, below_one_s=(times < 1.).sum())
        yield stats


def tables(rows, rate):
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"], r["room"], r["search"]].append(r)
    rng = np.random.default_rng(424)
    alerts, changes_at_rate, limits = [], [], []
    for (condition, room, search), batch in groups.items():
        seeds, index = np.unique([r["seed"] for r in batch], return_inverse=True)
        n = len(seeds)
        if len(batch) != 256 or n != (256 if room == "old" else 128):
            raise ValueError("incomplete draw set")
        samples = rng.multinomial(n, np.full(n, 1 / n), size=10000)
        weights = np.vstack((np.ones(n), samples))[:, index]
        group = dict(condition=condition, room=room, search=search, starts=len(batch), draws=n)
        alerts.extend(warnings(group, batch, weights, rate))
        changes_at_rate.extend(interventions(group, batch, weights))
        limits.append(dict(group, **bounds(batch)))
    return alerts, changes_at_rate, limits
