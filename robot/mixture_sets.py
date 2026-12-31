"""Exp419. Compare the two proposals, attainable winners and every simulated path."""
from collections import defaultdict

from robot import mat_shadow, post_pair_report, priority_stages, rank_routes, route_mixture

SETS = ("two", "checked", "unchecked", "full")


def records(runs, rooms, originals, sets, transfer):
    for source, key, row, paths, group in priority_stages.menus(rooms, originals, sets, transfer):
        decision = runs[source][1].get(key)
        options = [group[row["search"]], *paths]
        if bool(paths) != bool(decision) or (paths and [p["arm"] for p in paths] != list(rank_routes.MENU[1:])):
            raise ValueError("different menu from the locked choice")
        prefix = "reveal-" if row["search"] == "reveal" else ""
        indices = {}
        for method in route_mixture.METHODS:
            i = rank_routes.MENU.index(decision[method]) if decision else 0
            indices[method] = i
            actual = group[prefix + method]
            if any(actual[k] != options[i][k] for k in ("arm", "hit", "clean", "touch", "any_load", "contact_s")):
                raise ValueError("outcome does not match selected path")
        lane, loose = (indices[m] for m in mat_shadow.EXPERTS)
        two = (1 << lane) | (1 << loose)
        checked, unchecked = (decision[m] if decision else 1 for m in ("checked", "unchecked"))
        full = (1 << len(options)) - 1
        if two & ~checked or (checked | unchecked) & ~full:
            raise ValueError("unmatched reachable set")
        clean, touch = (sum(int(r[m]) << i for i, r in enumerate(options)) for m in ("clean", "touch"))
        # A blank change_tick comes from a full trajectory match to the original, not equal scores.
        same_default = 1
        for i, option in enumerate(options[1:], 1):
            if not option["audit"]["change_tick"]:
                if any(option[k] != options[0][k] for k in ("touch", "hit", "clean", "any_load", "contact_s")):
                    raise ValueError("different outcome on identical motion")
                same_default |= 1 << i
        matched = sum(int(options[i]["touch"]) for i in (lane, loose))
        yield dict(row, source=source, two=two, checked=checked, unchecked=unchecked, full=full, clean=clean,
                   touch=touch, same_default=same_default, expert_contacts=matched, **indices)


def bounds(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["room"], row["search"]].append(row)
        if row["room"] != "old":
            groups[row["condition"], "pooled", row["search"]].append(row)
    for (condition, room, search), group in groups.items():
        for tag in ("all", 0, 1, 2):
            batch = [r for r in group if tag == "all" or r["expert_contacts"] == tag]
            counts = {}
            for name in SETS:
                counts[name + "_floor"] = sum((r[name] & ~r["touch"]) == 0 for r in batch)
                counts[name + "_ceiling"] = sum(bool(r[name] & r["clean"]) for r in batch)
            for method in route_mixture.METHODS:
                for field in ("touch", "clean"):
                    counts[method + "_" + field] = sum((r[field] >> r[method]) & 1 for r in batch)
            yield dict(condition=condition, room=room, search=search, contacts=tag, n=len(batch),
                       departures=sum(r["departure"] for r in batch),
                       third=sum(((1 << r["blend"]) & r["two"]) == 0 for r in batch), **counts)


def pairs(rows, runs):
    groups = defaultdict(list)
    for r in rows:
        if r["room"] != "old":
            groups[r["condition"], r["room"], r["search"], r["seed"]].append(r)
    for (condition, room, search, seed), pair in groups.items():
        a, b = sorted(pair, key=lambda r: r["layout"])
        echo, stream = condition.split("-")
        if [a["layout"], b["layout"]] != ["left-" + stream, "right-" + stream]:
            raise ValueError("unmatched flanks")
        inputs = [runs[r["source"]][0]["view-mid-" + echo, r["layout"], seed] for r in pair if r["departure"]]
        same = len(inputs) == 2 and post_pair_report.same_inputs(*inputs)
        if same and any(a[k] != b[k] for k in (*SETS, *route_mixture.METHODS)):
            raise ValueError("different menus or choices on identical reports")
        clean = a["clean"] & b["clean"] if same else 0
        counts = {m: (clean & a[m]).bit_count() for m in SETS}
        counts.update({m: (clean >> a[m]) & 1 for m in route_mixture.METHODS})
        yield dict(condition=condition, room=room, search=search, seed=seed, departures=len(inputs),
                   same=int(same), common=clean, **counts)
