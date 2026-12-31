"""Exp428. Compare shared search actions, never treating an unavailable step as a shared step."""
from collections import defaultdict

from robot import blank_turn_report

BOUNDS = ("now", "first", "full", "wait")
POLICIES = (*blank_turn_report.BASES, "turn", "reveal-gain", "hold-gain", "retry-gain", "fixed")


def clean_options(case):
    from robot import search_menu

    first = None
    clean = {name: set() for name in BOUNDS}
    for arm, row in case["motions"].items():
        delay, side = search_menu.SCHEDULES[arm]
        if side:
            first = delay if first is None else min(delay, first)
        if not int(row["clean"]):
            continue
        if arm == "turn":
            for group in clean.values():
                group.add(arm)
        elif side == 0:
            clean["wait"].add(arm)
        else:
            clean["full"].add(arm)
            if delay == 0:
                clean["now"].add(arm)
    clean["first"].update(a for a in clean["full"] if search_menu.SCHEDULES[a][0] == first)
    return first, clean


def same_history(pair, *, first=False):
    from robot import post_pair_report, search_menu_prefix

    if any(g["history"] is None for g in pair):
        return None
    a, b = (search_menu_prefix.prefix(g["history"], g["offers"][0]["tick"]) if first else g["history"]
            for g in pair)
    return int(post_pair_report.same_inputs(a, b))


def compare(pair):
    from robot import search_menu

    (a, left), (b, right) = map(clean_options, pair)
    shared = {m: left[m] & right[m] for m in BOUNDS}
    late = [s for s in shared["full"] if s != "turn" and search_menu.SCHEDULES[s][0] > max(a, b)]
    same = same_history(pair)
    if same and pair[0]["motions"].keys() != pair[1]["motions"].keys():
        raise ValueError("different offers on identical inputs")
    result = dict(blank=int(same is not None), same=same, same_first=same_history(pair, first=True),
                  first_left=a, first_right=b)
    for name, choices in shared.items():
        missing = int(not left[name]) + int(not right[name])
        result.update({name: int(bool(choices)), name + "_actions": ",".join(sorted(choices)),
                       name + "_one_missing": int(missing == 1), name + "_both_missing": int(missing == 2),
                       name + "_conflict": int(not missing and not choices)})
    for name in POLICIES:
        result[name] = int(all(int(g[name]["clean"]) for g in pair))
    retry_touch = any(int(g["retry-gain"]["touch"]) for g in pair)
    steps = sum(g["search"]["retry"] != "turn" for g in pair)
    result.update(left=",".join(sorted(left["full"])), right=",".join(sorted(right["full"])),
                  retry_steps=steps, retry_touch=int(retry_touch), later=",".join(sorted(late)),
                  later_rescue=int(retry_touch and bool(late)),
                  gain_after_step=int(steps == 2 and not result["retry-gain"] and result["full"]),
                  gain_by_step=int(not result["retry-gain"] and bool(shared["full"] - {"turn"})))
    return result


def report(sets):
    from robot import search_menu_fixed

    details, groups = [], defaultdict(list)
    for mode, room, seed, pair in search_menu_fixed.pairs(sets):
        result = compare(pair)
        details.append(dict(condition=mode, room=room, seed=seed, **result))
        groups[mode, room].append({a: dict(seed=seed, shared=result[a]) for a in (*BOUNDS, *POLICIES)})
    return details, groups


def totals(details):
    by_room = defaultdict(list)
    for d in details:
        by_room[d["condition"], d["room"]].append(d)
    for (mode, room), batch in by_room.items():
        flags = ["blank", "same_first", "same", "retry_touch", "later_rescue", "gain_after_step", "gain_by_step"]
        for name in BOUNDS:
            flags.extend(name + suffix for suffix in ("_conflict", "_one_missing", "_both_missing"))
        record = dict(condition=mode, room=room, pairs=len(batch),
                      **{k: sum(d[k] or 0 for d in batch) for k in flags})
        for name in (*BOUNDS, *POLICIES):
            added = [d for d in batch if d["full"] and not d[name]]
            lost = [d for d in batch if d[name] and not d["full"]]
            record[name] = sum(d[name] for d in batch)
            record["over_" + name] = len(added)
            record["under_" + name] = len(lost)
            record["over_same_" + name] = sum(bool(d["same"]) for d in added)
        yield record
