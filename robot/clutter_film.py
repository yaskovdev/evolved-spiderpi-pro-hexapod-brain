"""Exp390. Recover only the illustrated motions, checking every array against the scored run."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from robot import clutter_gate as trial, leg_trial, mirror_trial


def restore(directory, out, key, digest, *, walk=trial.walk):
    path = out / mirror_trial.filename(key)
    if not path.exists():
        with TemporaryDirectory(dir=out) as tmp:
            walk(directory, Path(tmp), key)
            recovered = Path(tmp) / path.name
            if sha256(recovered.read_bytes()).hexdigest() != digest:
                raise ValueError(f"regenerated motion differs: {key}")
            recovered.rename(path)
    elif sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"wrong stored motion: {key}")


def film(directory, out, seed, mode, panels, *, study="390", experiment=trial, walk=trial.walk):
    leg_trial.controller(directory)
    from robot import flank_film, guard_report, region_report

    expected = {region_report.key(r): r["motion_sha256"] for r in guard_report.read(out / "audit.tsv")
                if r["arm"] == "spinhold"}
    for layout in dict.fromkeys(p.split(":")[0] for p in panels):
        key = f"view-mid-{mode}", layout, seed
        restore(directory, out, key, expected[key], walk=walk)
    flank_film.film(out, seed, mode, panels, study=study, experiment=experiment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=trial.gate.MODES)
    parser.add_argument("panels", nargs="+", choices=[f"{room}-{stream}:{arm}" for room, stream, arm in
                                                     product(trial.gate.ROOMS, trial.gate.STREAMS, trial.ARMS)])
    args = parser.parse_args()
    film(args.directory, args.out, args.seed, args.mode, args.panels)
