"""Exp424. Compare first-contact warnings with complete MuJoCo interventions."""
import argparse
from pathlib import Path

from robot import alarm_choices, alarm_scores, clearance_report, default_alarm, family_report, leg_trial
from robot import practice_report, protect_report, route_loss, route_support_online, route_support_report

METHODS = (*protect_report.METHODS, *default_alarm.RULES)


def collect(directory, runs):
    return route_support_report.approaches(directory, runs, METHODS)


def records(root, runs, forecasts, uniform, rooms, originals, sets, transfer):
    from robot import guard_report, priority_stages, return_body

    old = guard_report.read(root / "exp423/menus.tsv")
    visits = protect_report.records(root, runs, forecasts, uniform, rooms, originals, sets, transfer, methods=METHODS)
    menus = priority_stages.menus(rooms, originals, sets, transfer)
    for row, previous, (source, key, _, paths, group) in zip(visits, old, menus, strict=True):
        if any(("" if row[k] is None else str(row[k])) != v for k, v in previous.items()):
            raise ValueError("changed exp423 motion or decision")
        histories, choices = runs[source][:2]
        choice = choices.get(key, {})
        seconds = lead = None
        if paths:
            seconds = len(histories[key][2]) / return_body.HZ
            original = group[row["search"]]
            lead = default_alarm.lead_time(original, seconds)
            for path in paths:
                other = default_alarm.lead_time(path, seconds)
                if min(lead, other) < 0 and lead != other:
                    raise ValueError("first contact changed before departure")
        alerts = {f"{prefix}_{name}": choice.get(f"{prefix}_{name}")
                  for prefix in ("risk", "warn") for name in default_alarm.WARNINGS}
        yield dict(row, decision_s=seconds, lead_s=lead, **alerts)


def exercise(directory, centre, runs, model, routes):
    from robot import return_walk, route_support

    class AlarmScan(route_support.Scan):
        def select(self, scores):
            risk = default_alarm.predict(model, self.inputs[0])
            proposals = route_loss.choices(scores, routes.rooms.uniform)
            self.decision = default_alarm.decide(risk, model["cuts"], proposals["protect"], proposals["average"])
            return self.decision["alarm"]

    sources = {k: "centre-step" if g["choice"]["reveal"] else "centre" for k, g in centre.items()}
    choices = {k: runs[n][1][k] for k, n in sources.items() if k in runs[n][1]}
    for key in family_report.repeat_keys(choices, "alarm", base="offer"):
        name = sources[key]
        scan = AlarmScan(return_walk.SPEEDS, True, routes, "paired")
        _, digest = route_support_online.verified_motion(directory, "centre", key, True, centre[key],
                                                         runs[name][0][key], routes, "alarm", scan=scan)
        if any(choices[key][k] != v for k, v in scan.decision.items()):
            raise ValueError("different online alarm, offer or choice")
        print(name, *key, scan.choice, flush=True)
        yield dict(condition=key[0], layout=key[1], seed=key[2], step=int(bool(scan.lateral)), arm=scan.choice,
                   offer=scan.decision["offer"], risk=scan.decision["risk_alarm"], digest=digest)


def report(directory, out, online):
    leg_trial.controller(directory)
    from robot.mat_replay import write

    root = directory.parent
    runs, model, routes, forecasts = alarm_choices.replay(root, out, verify=True)
    rooms, originals, sets, transfer = collect(directory, runs)
    rows = list(records(root, runs, forecasts, routes.rooms.uniform[1], rooms, originals, sets, transfer))
    if len(rows) != 5120:
        raise ValueError("incomplete evaluation")
    write(out / "menus.tsv", rows)
    warnings, matched, bounds = alarm_scores.tables(rows, float(model["rate"]))
    write(out / "warnings.tsv", warnings)
    write(out / "matched.tsv", matched)
    write(out / "bounds.tsv", bounds)
    pairs = [(prefix + m, base) for prefix, base in (("", "spinhold"), ("reveal-", "reveal"))
             for m in (*default_alarm.RULES, "protect", "average", "gain")]
    write(out / "replacements.tsv", list(clearance_report.changes(sets, pairs)))
    practice_report.summaries(out, rooms, sets, transfer, controls=protect_report.METHODS,
                              candidates=default_alarm.RULES, primary="alarm", seed=424, previous=root / "exp423")
    if online:
        write(out / "online.tsv", list(exercise(directory, rooms["centre"], runs, model, routes)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--online", action="store_true", help="repeat eight Alarm decisions on six legs")
    args = parser.parse_args()
    report(args.directory, args.out, args.online)
