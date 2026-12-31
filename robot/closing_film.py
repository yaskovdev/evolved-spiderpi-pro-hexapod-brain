"""Exp376. First warnings and changes of association, on the untouched Pi recordings."""
import argparse
from pathlib import Path

from robot import gap_film


def film(out):
    opts = dict(study="376", rules=("track", "keep", "twice", "approach"),
                labels=("Track", "Keep", "Twice", "Project"))
    gap_film.film(out, "box", [("wall-fold-3", "Box 3, broad face"), ("wall-fold-7", "Box 7, short gap"),
                               ("wall-fold-8", "Corner 8"), ("wall-fold-10", "Corner 10")], 4, **opts)
    gap_film.film(out, "controls", [("open-4", "Free 4"), ("open-3", "Free 3"),
                                    ("a1", "A1, likely clean landing"), ("a2", "A2, likely clean landing")],
                  6, **opts)
    gap_film.film(out, "chair", [("chair-1", "Chair 1"), ("chair-2", "Chair 2"),
                                 ("chair-3", "Chair 3"), ("open-2", "Open 2, caught on chair")], 6, **opts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    film(parser.parse_args().out)
