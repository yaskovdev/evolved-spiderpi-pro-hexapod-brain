import glob
import hashlib
import os

# numba checks a cached function against its own file only, not the constants it reads from other modules (planner2d's
# EXTENT, set by SPIDER_EXTENT and SPIDER_FLAT, forage2d's REACH, ...): the cache is kept apart for every map size and
# every version of the package's sources, else a stale one silently reads the map with another size.
_here = os.path.dirname(__file__)
_key = hashlib.sha1()
for _name in sorted(glob.glob(os.path.join(_here, "*.py"))):
    with open(_name, "rb") as _f:
        _key.update(_f.read())
_extent = os.environ.get("SPIDER_EXTENT") or ("flat" if os.environ.get("SPIDER_FLAT") else "2.8")
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(_here, "__pycache__", f"numba-{_extent}-{_key.hexdigest()[:12]}"))
