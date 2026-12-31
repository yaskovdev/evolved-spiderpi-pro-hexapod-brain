"""Exp397. Show the actual offsets, not a selector given credit for a hindsight route."""
import argparse
from pathlib import Path

from robot import clutter_film, shared_trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=shared_trial.gate.MODES)
    parser.add_argument("panels", nargs="+", help="layout:route, e.g. left-native:straight")
    args = parser.parse_args()
    clutter_film.film(args.directory, args.out, args.seed, args.mode, args.panels,
                      study="397", experiment=shared_trial.gate, walk=shared_trial.walk)
