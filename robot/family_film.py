"""Show the selected motions, not the best choices in hindsight."""
import argparse
from pathlib import Path

from robot import family_fit, flank_trial, lane_fit, opposite_fit, set_fit, sided_fit, twin_film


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
    study.add_argument("--sets", action="store_true", help="exp405 set-valued supervision")
    study.add_argument("--sides", action="store_true", help="exp407 left and right evidence")
    study.add_argument("--mask", action="store_true", help="exp408 masked camera obstacle evidence")
    study.add_argument("--priority", action="store_true", help="exp417 Gate before any search step")
    args = parser.parse_args()
    if args.priority:
        from robot import priority_choices
        number, methods = "417", tuple(priority_choices.RULES)
    elif args.mask:
        from robot import masked_fit
        number, methods = "408", masked_fit.METHODS
    elif args.sides:
        number, methods = "407", sided_fit.METHODS
    elif args.sets:
        number, methods = "405", set_fit.METHODS
    elif args.lane:
        number, methods = "404", lane_fit.METHODS
    elif args.opposite:
        number, methods = "403", opposite_fit.METHODS
    else:
        number, methods = "402", family_fit.METHODS
    twin_film.film(args.directory, args.out, args.seed, args.mode, args.panels,
                   study=number, methods=methods)
