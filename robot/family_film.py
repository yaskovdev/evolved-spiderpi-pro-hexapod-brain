"""Exp402-404. Show the selected motions, not the best choices in hindsight."""
import argparse
from pathlib import Path

from robot import family_fit, flank_trial, lane_fit, opposite_fit, twin_film


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=flank_trial.MODES)
    parser.add_argument("panels", nargs="+", help="layout:arm, e.g. left-block:all")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--opposite", action="store_true", help="exp403 opposite-flank teaching")
    study.add_argument("--lane", action="store_true", help="exp404 paired passages")
    args = parser.parse_args()
    if args.lane:
        number, fit = "404", lane_fit
    elif args.opposite:
        number, fit = "403", opposite_fit
    else:
        number, fit = "402", family_fit
    twin_film.film(args.directory, args.out, args.seed, args.mode, args.panels,
                   study=number, methods=fit.METHODS)
