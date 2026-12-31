"""Exp414. Match both the input matrix and the full motion in closed loop."""
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import blank_turn_trial, clutter_film, family_report, flank_trial as gate, frozen_sweep_trial
from robot import leg_trial, mirror_trial, post_visibility, shared_trial, transport_trial


def verified_motion(directory, room, key, move, g, prefix, model, method, *, scan=None):
    from robot import post_pair_report, rank_routes, return_walk, route_support

    step = move and bool(g["choice"]["reveal"])
    selected = g["reveal-" + method if move else method]
    if scan is None:
        scan = route_support.Scan(return_walk.SPEEDS, move, model, method)
    scene = partial(gate.scene, directory=directory, sample=post_visibility.ROOMS[room])
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), key[2], "mid", seconds=gate.SECONDS)
    row, trace = frozen_sweep_trial.motion(leg_trial.controller(directory), key, delays, "spinhold", None,
                                          make_scene=scene, seconds=gate.SECONDS, search_move=scan)
    if bool(scan.lateral) != step or not post_pair_report.same_inputs(prefix, post_pair_report.history(trace)):
        raise ValueError("different search or departure history")
    replay = rank_routes.replay(prefix)
    x = route_support.inputs(replay, prefix[0], prefix[1][:, 4:11], scan.support_method)
    np.testing.assert_array_equal(scan.inputs, x)
    arm = "reveal" if step and scan.choice == "spinhold" else scan.choice
    if any(selected[k] != v for k, v in blank_turn_trial.strings(dict(row, arm=arm)).items()):
        raise ValueError("different online choice or outcome")
    digest = blank_turn_trial.digest(trace)
    if step:
        if digest != selected["audit"]["digest"]:
            raise ValueError("different post-step motion")
    else:
        with TemporaryDirectory() as tmp:
            walk = partial(shared_trial.walk, draw=post_visibility.ROOMS[room])
            clutter_film.restore(directory, Path(tmp), key, g["menu_sha256"], walk=walk)
            with np.load(Path(tmp) / mirror_trial.filename(key)) as z:
                for field, value in trace.items():
                    np.testing.assert_array_equal(z[f"{arm}_{field}"], value, err_msg=field)
    return trace, digest


def exercise(directory, groups, runs, model):
    used = set()
    for move, source in ((False, "centre"), (True, "centre-step")):
        histories, decisions = runs[source]
        available = {k: r for k, r in decisions.items() if k[2] not in used}
        for key in family_report.repeat_keys(available, "history"):
            used.add(key[2])
            g = groups[key]
            _, digest = verified_motion(directory, "centre", key, move, g, histories[key], model, "history")
            chosen = g["reveal-history" if move else "history"]
            print(source, *key, chosen["arm"], flush=True)
            changed = chosen["arm"] not in ("spinhold", "reveal") and bool(chosen["audit"]["change_tick"])
            yield dict(search="reveal" if move else "spinhold", condition=key[0], layout=key[1], seed=key[2],
                       arm=chosen["arm"], changed=int(changed), digest=digest)
