"""Exp417. Locate the first decision stage with no clean landing left in the menu."""
from collections import Counter, defaultdict

import numpy as np

from robot import priority_choices, swept_report

STAGES = ("no_departure", "clean_without_departure", "no_clean", "checks", "band", "ranking", "clean")


def stage(clean, choice):
    if choice is None:
        return "clean_without_departure" if clean[0] else "no_departure"
    if not clean.any():
        return "no_clean"
    if not clean[choice.admitted].any():
        return "checks"
    if not clean[choice.retained].any():
        return "band"
    return "clean" if clean[choice.index] else "ranking"


def menus(rooms, originals, sets, transfer):
    from robot import early_routes, region_report

    for source, key, row, paths in swept_report.menus(sets, originals):
        yield source, key, row, paths, rooms[row["room"]][key]
    for (condition, layout), batch in transfer.items():
        if layout != "all":
            continue
        for g in batch:
            key = region_report.key(g["spinhold"])
            active = bool(g["spinhold"]["bend"])
            row = dict(condition=condition, room="old", search="spinhold", layout=key[1], seed=key[2],
                       step=0, departure=int(active))
            yield "old", key, row, [g[a] for a in early_routes.PATHS] if active else [], g


def records(runs, rooms, originals, sets, transfer):
    from robot import rank_routes

    for source, key, row, paths, g in menus(rooms, originals, sets, transfer):
        scores = runs[source][2].get(key)
        if (scores is not None) != bool(paths):
            raise ValueError("unmatched departure")
        options = [g[row["search"]], *paths]
        if paths and [p["arm"] for p in paths] != list(rank_routes.MENU[1:]):
            raise ValueError("incorrect menu order")
        clean = np.array([int(p["clean"]) for p in options], bool)
        floor = min(int(p["touch"]) for p in options)
        decisions = priority_choices.decisions(scores) if paths else dict.fromkeys(priority_choices.RULES)
        for name, choice in decisions.items():
            selected = g["reveal-" + name if row["search"] == "reveal" else name]
            picked = options[choice.index if choice else 0]
            if any(selected[k] != picked[k] for k in ("arm", "touch", "clean", "hit", "contact_s")):
                raise ValueError("mismatched selected walk")
            yield dict(row, method=name, arm=picked["arm"], stage=stage(clean, choice), floor=floor,
                       available=clean.sum() if paths else 0, passed=clean[choice.admitted].sum() if choice else 0,
                       left=clean[choice.retained].sum() if choice else 0, touch=int(picked["touch"]),
                       hit=int(picked["hit"]), clean=int(picked["clean"]), any_load=selected["any_load"],
                       contact_s=picked["contact_s"], stop=picked["stop"])


def totals(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"], r["room"], r["search"], r["method"]].append(r)
    for (condition, room, search, method), batch in groups.items():
        counts = Counter(r["stage"] for r in batch)
        contacts = Counter(r["stage"] for r in batch if r["touch"])
        if (len({(r["seed"], r["layout"]) for r in batch}) != 256 or len(batch) != 256
                or counts.keys() - set(STAGES) or sum(r["clean"] for r in batch) !=
                counts["clean"] + counts["clean_without_departure"]):
            raise ValueError("incomplete accounting")
        yield dict(condition=condition, room=room, search=search, method=method, n=len(batch),
                   floor=sum(r["floor"] for r in batch), touch=sum(contacts.values()),
                   **{s: counts[s] for s in STAGES}, **{"touch_" + s: contacts[s] for s in STAGES})
