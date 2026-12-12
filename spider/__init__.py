import os

# numba caches compiled code by its source, not by the module constants it reads (planner2d's EXTENT): another map size
# gets its own cache.
if os.environ.get("SPIDER_EXTENT") or os.environ.get("SPIDER_FLAT"):
    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.dirname(__file__), "__pycache__", "numba-extent-" + (
        os.environ.get("SPIDER_EXTENT") or "flat")))
