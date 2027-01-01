"""Exp442. Read only search offers and delivered prefixes, not the table of alternative walks."""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import Path as ZipPath, ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from robot import leg_trial, post_ambiguity_report as prior, view_route_trial as trial


def approaches(archive, survey):
    from robot import guard_report, post_pair_report, search_menu_fixed

    if sha256(archive.read_bytes()).hexdigest() != prior.STUDY or sha256(survey.read_bytes()).hexdigest() != prior.SURVEY:
        raise ValueError("expected the published exp429 archives")
    offers = defaultdict(list)
    with ZipFile(survey) as z:
        for r in guard_report.read(ZipPath(z, "exp429/offers.tsv")):
            key = r["room"], r["layout"], int(r["seed"])
            offers[key].append(dict(delay=int(r["delay"]), reveal=int(r["reveal"]) if r["reveal"] else None))
    with ZipFile(archive) as z:
        histories = {room: post_pair_report.load(BytesIO(z.read(f"exp429/main/{room}.npz"))) for room in trial.ROOMS}
    for room, (_, layout, seed) in trial.starts(trial.SEEDS):
        key = room, layout, seed
        schedule = search_menu_fixed.controls(offers.pop(key, ()))["retry"]
        yield key, schedule, histories[room].get((schedule, layout, seed))
    if offers:
        raise ValueError("unexpected search")


def pack(fixed, scores):
    from robot import path_maps as model
    from robot.mat_replay import write

    data = BytesIO()
    with TemporaryDirectory() as tmp, ZipFile(data, "w") as z:
        path = Path(tmp) / "fixed.tsv"
        write(path, fixed)
        z.writestr(ZipInfo("exp442/fixed.tsv"), path.read_bytes(), compress_type=ZIP_DEFLATED)
        values = BytesIO()
        np.savez(values, keys=list(scores), routes=model.ROUTES, methods=model.METHODS, banks=("full", "half"),
                 scores=np.stack([r[0] for r in scores.values()]), effective=np.stack([r[1] for r in scores.values()]))
        z.writestr(ZipInfo("exp442/scores.npz"), values.getvalue(), compress_type=ZIP_DEFLATED)
    return data.getvalue()


def locked(archive, survey, path, *, verify=True):
    from robot import path_maps as model

    fixed, scores, seen = {}, {}, {}
    for key, schedule, prefix in approaches(archive, survey):
        room, layout, seed = key
        row = fixed[key] = dict(room=room, layout=layout, seed=seed, schedule=schedule, departure="", inputs="")
        decisions = [[""] * len(model.METHODS)] * 2
        if prefix is not None:
            stamp = trial.fingerprint(prefix)
            row.update(departure=len(prefix[-1]), inputs=stamp)
            values, decisions, effective = zip(*model.replay(prefix), strict=True)
            scores[key] = np.stack(values), np.stack(effective)
            if seen.setdefault(stamp, decisions) != decisions:
                raise ValueError("different routes on identical histories")
        for name, routes in zip(("", "half_"), decisions, strict=True):
            row.update({name + k: v for k, v in zip(model.METHODS, routes, strict=True)})
        if len(fixed) % 128 == 0:
            print(len(fixed), "starts,", len(scores), "departures", flush=True)
    if len(fixed) != 1024 or len(scores) != 882:
        raise ValueError("changed start or departure count")
    data = pack(list(fixed.values()), scores)
    if not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes() != data:
        raise ValueError("changed scores or choices")
    print(len(seen), "distinct inputs,", len(scores) * 2 * len(model.METHODS), "choices,", sha256(data).hexdigest())
    return fixed, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("survey", type=Path)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    leg_trial.controller(args.directory)
    locked(args.archive, args.survey, args.lock, verify=args.verify)
