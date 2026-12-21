import glob
import hashlib
import os
import sys

# numba checks a cached function against its own file only, not the constants it reads from other modules (planner2d's
# EXTENT, set by SPIDER_EXTENT and SPIDER_FLAT, forage2d's REACH, ...): the cache is kept apart for every map size, tag
# reading (SPIDER_TAG_REACH, SPIDER_TAG_SLANT) and version of the package's sources, else a stale one silently reads
# the map with another size.
_here = os.path.dirname(__file__)
_key = hashlib.sha1()
for _name in sorted(glob.glob(os.path.join(_here, "*.py"))):
    with open(_name, "rb") as _f:
        _key.update(_f.read())
_extent = os.environ.get("SPIDER_EXTENT") or ("flat" if os.environ.get("SPIDER_FLAT") else "2.8")
for _mark, _variable in (("r", "SPIDER_TAG_REACH"), ("s", "SPIDER_TAG_SLANT")):
    if os.environ.get(_variable):
        _extent += f"-{_mark}{os.environ[_variable]}"
_dir = os.path.join(_here, "__pycache__", f"numba-{_extent}-{_key.hexdigest()[:12]}")
# A cache dir set by hand is kept; one inherited from a process that imported spider (a test starting runs in other
# map sizes) is not: it may be another size's. The mark is not named SPIDER_...: those are the world's settings, which
# spider/provenance.py writes into launches.txt.
if os.environ.get("NUMBA_CACHE_DIR", _dir) == os.environ.get("NUMBA_CACHE_DIR_SET_BY_SPIDER", _dir):
    os.environ["NUMBA_CACHE_DIR"] = os.environ["NUMBA_CACHE_DIR_SET_BY_SPIDER"] = _dir
    # numba reads the variable once, when it is first imported: a script that imported it before spider would
    # otherwise cache spider's functions beside their sources, for every map size alike.
    if "numba" in sys.modules:
        sys.modules["numba"].core.config.CACHE_DIR = _dir
