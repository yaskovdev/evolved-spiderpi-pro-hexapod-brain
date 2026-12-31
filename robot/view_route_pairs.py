"""Exp429. Bound the benefit of changing a view and a route, then of identifying the layout."""
from robot import blank_turn_report

POLICIES = (*blank_turn_report.BASES, "turn", "reveal", "hold", "retry", "constant")
BOUNDS = ("view", "first", "common", "either", "split", "separate")


def options(g):
    from robot import search_menu

    clean, view, ticks = {}, set(), {}
    rows = []
    for name, menu in g["menus"].items():
        if name not in search_menu.FIXED:
            continue
        ref = menu["spinhold"]
        ticks[name] = int(ref["tick"]) if ref["tick"] else None
        clean[name] = {arm for arm, r in menu.items() if int(r["clean"])}
        if (ref["gain"] or "spinhold") in clean[name]:
            view.add(name)
        rows.extend(menu.values())
    if any(clean.values()):
        best = "clean"
    elif any(int(r["hit"]) for r in rows):
        best = "contact"
    elif any(r["bend"] for r in rows):
        best = "miss"
    else:
        best = "no_departure"
    first = min((t for t in ticks.values() if t is not None), default=None)
    return clean, view, ticks, first, best


def compare(pair):
    (a, va, ta, first_a, left), (b, vb, tb, first_b, right) = map(options, pair)
    shared = {s for s in a.keys() & b.keys() if ta[s] == tb[s]}
    view = va & vb & shared
    common = {(s, r) for s in shared for r in a[s] & b[s] if r != "spinhold"}
    first = {(s, r) for s, r in common if s == "turn" or ta[s] == first_a == first_b}
    original = {s for s in shared if "spinhold" in a[s] & b[s]}
    split = {s for s in shared if a[s] and b[s]}
    separate = left == right == "clean"
    either = bool(common or view)
    if (either or original) and not split or split and not separate:
        raise ValueError("inconsistent nested bounds")
    c, d = (g["offers"] for g in pair)
    blank = bool(c and d)
    same = blank and c[0]["prefix"] == d[0]["prefix"]
    identical = set()
    for s in shared:
        x, y = (g["menus"][s]["spinhold"] for g in pair)
        if x["inputs"] and x["inputs"] == y["inputs"]:
            if x["gain"] != y["gain"]:
                raise ValueError("different choices on identical departures")
            identical.add(s)
    touch = any(int(g["retry"]["touch"]) for g in pair)
    return dict(blank=int(blank), same_first=int(same), retry_touch=int(touch), left=left, right=right,
                view=int(bool(view)), first=int(bool(first)), common=int(bool(common)), either=int(either),
                split=int(bool(split)), separate=int(separate), gain=int(bool(common) and not view),
                loss=int(bool(view) and not common), rescued=int(touch and bool(common) and not view),
                timing=int(bool(common) and not first), extra_original=int(bool(original) and not either),
                same_common=int(any(s in identical for s, _ in common)),
                same_split=int(bool(identical & split) and not either),
                common_actions=",".join(f"{s}:{r}" for s, r in sorted(common)),
                view_actions=",".join(sorted(view)), split_actions=",".join(sorted(split)),
                identical=",".join(sorted(identical)),
                **{p: int(all(int(g[p]["clean"]) for g in pair)) for p in POLICIES})


def totals(batch):
    fields = (*POLICIES, *BOUNDS, "same_first", "retry_touch", "gain", "loss", "rescued", "timing",
              "extra_original", "same_common", "same_split")
    failures = [r[side] for r in batch if not r["separate"] for side in ("left", "right")]
    return dict(pairs=len(batch), **{k: sum(d[k] for d in batch) for k in fields},
                **{f"failed_{k}": failures.count(k) for k in ("no_departure", "miss", "contact", "clean")})
