"""Exp414-424. Compare route choices after an identical search."""
import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot import after_shift_trial, blank_turn_trial, clutter_film, leg_trial, mirror_trial, post_visibility
from robot import rank_trial, route_support_choices, route_support_fit as fit, route_support_report, shared_trial


def recover(directory, room, key, case, job, rows):
    if job is not None:
        labels = tuple(dict.fromkeys(r["arm"] for r in rows if r["arm"] != "reveal"))
        _, _, _, _, tracks = after_shift_trial.walk(job, labels)
        if any(blank_turn_trial.digest(tracks[r["arm"]]) != r["audit"]["digest"] for r in rows):
            raise ValueError("different post-step walk")
        return {f"{a}_{k}": v for a, t in tracks.items() for k, v in t.items()}
    with TemporaryDirectory() as tmp:
        walk = partial(shared_trial.walk, draw=post_visibility.ROOMS[room])
        clutter_film.restore(directory, Path(tmp), key, case["menu_sha256"], walk=walk)
        with np.load(Path(tmp) / mirror_trial.filename(key)) as z:
            return {k: z[k] for k in z.files if k.split("_", 1)[0] in {r["arm"] for r in rows}}


def footer(draw, left, top, row, tick):
    from robot.local_film import BLUE, INK, FONT

    if tick < row["choice_tick"]:
        draw.text((left + 6, top), "Same search and scan", fill=BLUE, font=FONT)
    else:
        first, second = row["waypoints"]
        draw.text((left + 6, top), f"Bends: {first * 100:+.0f}, {second * 100:+.0f} cm  (+ left)", fill=INK, font=FONT)
        if "clearances" in row:
            observed, surveyed = row["clearances"]
            text = f"Parts (cm): seen {100 * observed:+.1f}, posts {100 * surveyed:+.1f}"
            draw.text((left + 6, top + 22), text, fill=BLUE, font=FONT)
        if "forecast" in row:
            touch, clean, gap = row["forecast"]
            draw.text((left + 6, top + 22), f"Bands: contact {touch:.0%}, clean {clean:.0%}", fill=BLUE, font=FONT)
            draw.text((left + 6, top + 44), f"Bands: positive gap {gap:.0%}", fill=BLUE, font=FONT)
        if "priority" in row:
            passed, kept, touch, clean = row["priority"]
            draw.text((left + 6, top + 22), f"Admitted {passed} of 22, kept {kept}", fill=INK, font=FONT)
            draw.text((left + 6, top + 44), f"Bands: contact {touch:.1%}, clean {clean:.1%}", fill=BLUE, font=FONT)
        if "shadow" in row:
            cue, expert = row["shadow"]
            draw.text((left + 6, top + 22), f"Facing mat: {cue['missed']}/{cue['facing']} missed", fill=INK, font=FONT)
            draw.text((left + 6, top + 44), f"Log ratio {cue['grouped']:+.2f} | {expert}", fill=BLUE, font=FONT)
        if "mixture" in row:
            weight, count = row["mixture"]
            draw.text((left + 6, top + 22), f"Blend weight on LoosePair: {weight:.1%}", fill=INK, font=FONT)
            draw.text((left + 6, top + 44), f"At any weight: {count} of 22 routes", fill=BLUE, font=FONT)
        if "practice" in row:
            draw.text((left + 6, top + 22), row["practice"], fill=BLUE, font=FONT)
        if "bank" in row:
            contact, clean, count = row["bank"]
            text = f"Forecast: contact {contact:.0%}, clean {clean:.0%}"
            draw.text((left + 6, top + 22), text, fill=BLUE, font=FONT)
            if count is not None:
                draw.text((left + 6, top + 44), f"Effective tables: {count:.1f}", fill=BLUE, font=FONT)
        if "switch" in row:
            contact, clean, selected = row["switch"]
            text = f"Ratio: contact {contact:.1%}, clean {clean:.1%}"
            draw.text((left + 6, top + 22), text, fill=BLUE, font=FONT)
            if selected:
                draw.text((left + 6, top + 44), "Chosen by " + selected, fill=INK, font=FONT)
        if "loss" in row:
            strike, _, clean, _, extra = row["loss"]
            text = f"Pair: new strike {strike:.0%}, lost clean {clean:.0%}"
            draw.text((left + 6, top + 22), text, fill=BLUE, font=FONT)
            times = row["exposure"]
            text = f"Pred. added {extra:.1f} s | Contact {times[min(tick, len(times) - 1)]:.2f} s"
            draw.text((left + 6, top + 44), text, fill=INK, font=FONT)
        if "alarm" in row:
            risk, cut, action = row["alarm"]
            text = f"Default risk {risk:.1%} | Cut {cut:.1%}"
            draw.text((left + 6, top + 22), text, fill=BLUE, font=FONT)
            times = row["exposure"]
            text = f"{action} | Contact {times[min(tick, len(times) - 1)]:.2f} s"
            draw.text((left + 6, top + 44), text, fill=INK, font=FONT)


def film(directory, out, room, key, case, job, *, clearances=None, forecasts=None, priorities=None, shadow=None,
         mixture=None, reference=None, practice=False, bank=None, switch=None, losses=None, alarm=None):
    from robot import early_routes, leg_film, staged_film

    step = bool(case["choice"]["reveal"])
    baseline = "reveal" if step else "spinhold"
    if step != (job is not None) or not case[baseline]["bend"]:
        raise ValueError("expected a scored departure")
    if alarm is not None:
        study, methods, height = "424", (baseline, "offer", "alarm"), 66
    elif losses is not None:
        study, methods, height = "423", (baseline, *losses), 66
    elif switch is not None:
        study, methods, height = "422", tuple(switch), 66
    elif bank is not None:
        study, methods, height = "421", tuple(bank), 66
    elif practice:
        from robot import practice_fit

        study, methods, height = "420", practice_fit.FITS, 44
    elif mixture is not None:
        from robot import mat_shadow

        study, methods, height = "419", (*mat_shadow.EXPERTS, "short", "blend"), 66
    elif shadow is not None:
        from robot import mat_shadow

        study, methods, height = "418", (*mat_shadow.EXPERTS, "aperture", "distinct"), 66
    elif priorities is not None:
        study, methods, height = "417", ("bands", "risk5", "near5", "open-risk5"), 66
    elif forecasts is not None:
        study, methods, height = "416", ("history", "outcome", "shuffle", "bands"), 66
    elif clearances is not None:
        study, methods, height = "415", ("history", "line", "follow", "parts"), 44
    else:
        study, methods, height = "414", (baseline, *fit.FITS), 22
    rows = [case["reveal-" + m if step and m != baseline else m] for m in methods]
    if reference is not None:
        rows[2] = reference
    data = recover(directory, room, key, case, job, rows)
    model = rank_trial.scene(key, sample=post_visibility.ROOMS[room]).physics()
    parts = []
    for method, r in zip(methods, rows, strict=True):
        part = staged_film.panel(model, data, r)
        row = part[0]
        bend = float(row["bend"])
        name = "SpinHold" if method == "spinhold" else method.title()
        row.update(label=name, choice_tick=int(r["audit"]["departure"]),
                   waypoints=early_routes.PATHS.get(r["arm"], (bend, bend / 2)))
        if clearances is not None and r["arm"] in early_routes.PATHS:
            row["clearances"] = clearances[r["arm"]]
        if forecasts is not None:
            row["forecast"] = forecasts["spinhold" if r["arm"] == "reveal" else r["arm"]]
        if priorities is not None:
            row["label"] = {"bands": "Clean", "open-risk5": "Open Risk5"}.get(method, method.title())
            row["priority"] = priorities[method]
        if mixture is not None:
            hard = mat_shadow.switches(mixture)["distinct"]
            row["label"] = {"lanepair": "LanePair", "loosepair": "LoosePair"}.get(method, name)
            if method == hard:
                row["label"] += " (Distinct)"
            if method == "short" and reference is not None:
                row["label"] = "Hindsight example only"
            row["mixture"] = mixture["weight"], mixture["checked"].bit_count()
        if shadow is not None:
            names = dict(lanepair="LanePair", loosepair="LoosePair")
            row["label"] = names.get(method, name)
            row["shadow"] = shadow, names[mat_shadow.switches(shadow).get(method, method)]
        if practice:
            row["practice"] = dict(repeat="Training: original pairs", shade="Training: posts near line",
                                   near="Training: adjacent, no step", practice="Training: after a step")[method]
        if bank is not None:
            row["bank"] = bank[method]
        if switch is not None:
            row["switch"] = switch[method]
        if losses is not None or alarm is not None:
            from robot import return_body

            if method == baseline:
                row["label"] = "Original after search"
            if losses is not None:
                row["loss"] = losses.get(method, np.zeros(5))
            if alarm is not None:
                risk, cut, offered = alarm
                selected = "Warn, change" if offered else "Warn, no offer"
                action = {baseline: "Original", "offer": "Detour" if offered else "No detour",
                          "alarm": selected if risk > cut else "No warning"}
                row["alarm"] = risk, cut, action[method]
            dt = model.opt.timestep
            steps = round(1 / return_body.HZ / dt)
            contacts = data[r["arm"] + "_touch"] != 0
            row["exposure"] = np.r_[0, contacts.cumsum()[steps - 1::steps]] * dt
            np.testing.assert_allclose(row["exposure"][-1], float(r["contact_s"]), atol=1e-10, rtol=0.)
        if step:
            tick = int(case["choice"]["tick"])
            side = "left" if int(case["choice"]["reveal"]) > 0 else "right"
            row["delay"] = tick, tick + int(r["audit"]["override"]), "Step " + side
        parts.append(part)
    mode, layout, seed = key[0].split("-")[-1], key[1], key[2]
    target = out / f"exp{study}-{room}-{mode}-{layout}-{seed}.gif"
    title = f"{room.title()} / {mode.title()} / {layout.title()}"
    leg_film.render(model, parts, target, study, title, str(seed), footer=footer, extra_height=height)
    print(target, flush=True)


def main(directory, out, walks, *, swept=False, bands=False, priority=False, shadow=False, mixture=False,
         reference=None, practice=False, bank=False, gain=False, protect=None, alarm=False):
    leg_trial.controller(directory)
    root = directory.parent
    if alarm:
        from robot import alarm_choices, alarm_report

        runs, model, _, _ = alarm_choices.replay(root, out, verify=True)
        rooms, *_ = alarm_report.collect(directory, runs)
    elif protect:
        from robot import protect_choices, protect_report, rank_routes

        runs, risks, _ = protect_choices.replay(root, out, verify=True)
        rooms, *_ = protect_report.collect(directory, runs)
    elif gain:
        from robot import bank_choices, gain_choices, gain_report, rank_routes

        runs = gain_choices.replay(root, out, verify=True)
        rooms, *_ = gain_report.collect(directory, runs)
    elif bank:
        from robot import bank_choices, bank_report, rank_routes

        runs = bank_choices.replay(root, out, verify=True)
        rooms, *_ = bank_report.collect(directory, runs)
    elif practice:
        from robot import practice_choices, practice_report

        runs = practice_choices.replay(root, out, verify=True)
        rooms, *_ = practice_report.collect(directory, runs)
    elif mixture:
        from robot import mixture_choices, mixture_report

        runs = mixture_choices.replay(root, out, verify=True)
        rooms, originals, *_ = mixture_report.collect(directory, runs)
    elif shadow:
        from robot import shadow_choices, shadow_report

        runs = shadow_choices.replay(root, out, verify=True)
        rooms, *_ = shadow_report.collect(directory, runs)
    elif priority:
        from robot import clearance_fit, priority_choices, priority_report

        runs = priority_choices.replay(root, out, verify=True)
        rooms, *_ = priority_report.collect(directory, runs)
    elif bands:
        from robot import clearance_choices, clearance_fit, clearance_report, rank_routes

        runs = clearance_choices.replay(root, out, verify=True)
        rooms, *_ = clearance_report.collect(directory, runs)
    elif swept:
        from robot import early_routes, swept_choices, swept_clearance, swept_pairs, swept_report

        runs = {name: (h, d, g) for name, h, d, g in swept_choices.replay(root, out)}
        rooms, *_ = swept_report.collect(directory, runs)
        survey = {n: swept_pairs.surveyed(out, n, r[0]) for n, r in runs.items() if n != "old"}
    else:
        runs = route_support_choices.replay(root, out, fit.predictors(root, out), verify=True)
        rooms, *_ = route_support_report.collect(directory, runs)
    jobs = {(j[1], j[2]): j for j in after_shift_trial.jobs(directory)}
    for room, mode, layout, seed in walks:
        key = "view-mid-" + mode, layout, int(seed)
        job = jobs.get((room, key))
        clearances = forecasts = priorities = None
        example = None
        if reference is not None:
            from robot import early_routes

            if not mixture or reference not in early_routes.PATHS:
                raise ValueError("expected an exp419 fixed route as a reference")
            example = (rooms if job else originals)[room][key][reference]
            if example["arm"] != reference:
                raise ValueError("missing example path")
        name = room + "-step" if job else room
        comparison = switch = losses = warning = None
        if alarm:
            choice = runs[name][1][key]
            warning = choice["risk_alarm"], model["cuts"][0], choice["offer"] != "spinhold"
        elif protect:
            choice = runs[name][1][key]
            losses = {m: risks[name][key][1, rank_routes.MENU.index(choice[m])] for m in (protect, "protect")}
        elif gain:
            _, decisions, scores, _ = runs[name]
            choice = decisions[key]
            switch = {}
            for method in ("practice", "ratio"):
                i = rank_routes.MENU.index(choice[method])
                clear, _, clean, _ = scores[key][bank_choices.FORECASTS.index("ratio"), i]
                selected = [m.title() for m in ("gain", "guard") if choice[m] == choice[method]]
                switch[method] = 1 - clear, clean, " and ".join(selected)
        elif bank:
            _, decisions, scores, counts = runs[name]
            comparison = {}
            for method in ("practice", "closest", "whole", "ratio"):
                i = rank_routes.MENU.index(decisions[key][method])
                clear, _, clean, _ = scores[key][bank_choices.FORECASTS.index(method), i]
                comparison[method] = 1 - clear, clean, counts[key][1] if method == "ratio" else None
        if priority:
            scores = runs[name][2][key]
            values = scores[clearance_fit.METHODS.index("bands")]
            priorities = {m: (c.admitted.sum(), c.retained.sum(), 1 - values[c.index, 0], values[c.index, 2])
                          for m, c in priority_choices.decisions(scores).items() if not m.startswith("outcome")}
        elif bands:
            scores = runs[name][2][key][clearance_fit.METHODS.index("bands")]
            gap = runs[name][3][key][0]
            forecasts = dict(zip(rank_routes.MENU, zip(1 - scores[:, 0], scores[:, 2], gap, strict=True), strict=True))
        elif swept:
            i = swept_clearance.METHODS.index("parts")
            values = zip(runs[name][2][key][i], survey[name][key][i], strict=True)
            clearances = dict(zip(early_routes.PATHS, values, strict=True))
        film(directory, out, room, key, rooms[room][key], job, clearances=clearances, forecasts=forecasts,
             priorities=priorities, shadow=runs[name][1][key] if shadow else None,
             mixture=runs[name][1][key] if mixture else None, reference=example, practice=practice, bank=comparison,
             switch=switch, losses=losses, alarm=warning)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--swept", action="store_true", help="show exp415 choices and both Parts estimates")
    group.add_argument("--bands", action="store_true", help="show exp416 choices and the Bands forecast for each")
    group.add_argument("--priority", action="store_true", help="show exp417 choices and surviving menu sizes")
    group.add_argument("--shadow", action="store_true", help="show exp418 missing observations and expert switches")
    group.add_argument("--mixture", action="store_true", help="show exp419 hard, restricted and full-menu choices")
    group.add_argument("--practice", action="store_true", help="show exp420 training substitutions")
    group.add_argument("--bank", action="store_true", help="show exp421 predictions for each selected route")
    group.add_argument("--gain", action="store_true", help="compare both exp422 proposals under one forecast")
    group.add_argument("--protect", choices=("apart", "average", "keep", "seconds", "ratio", "gain"),
                       help="compare original, named control and Protect with exp423 paired loss forecasts")
    group.add_argument("--alarm", action="store_true", help="show exp424 original, Offer and Alarm")
    parser.add_argument("--reference", help="replace Short with a labelled hindsight example in an exp419 film")
    parser.add_argument("--walk", required=True, action="append", nargs=4, metavar=("ROOM", "ECHO", "LAYOUT", "SEED"))
    args = parser.parse_args()
    main(args.directory, args.out, args.walk, swept=args.swept, bands=args.bands, priority=args.priority,
         shadow=args.shadow, mixture=args.mixture, reference=args.reference, practice=args.practice, bank=args.bank,
         gain=args.gain, protect=args.protect, alarm=args.alarm)
