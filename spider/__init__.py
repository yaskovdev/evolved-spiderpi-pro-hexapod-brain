import ast
import glob
import hashlib
import os
import re
import sys

_JIT = re.compile(rb"@(?:numba\.)?(?:n?jit|vectorize|guvectorize|stencil|cfunc|jitclass)\b|\bn?jit\(")


def _imported(source):
    """The spider modules a module's source imports anywhere (in functions too) or reads as spider.NAME."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[1] for a in node.names if a.name.startswith("spider."))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = node.module.split(".") if node.module else []
            elif node.module and node.module.split(".")[0] == "spider":
                parts = node.module.split(".")[1:]
            else:
                continue
            found.update(parts[:1] or [a.name for a in node.names])
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "spider":
            found.add(node.attr)
    return found


def numba_sources(sources):
    """The names of the modules ({name: source}) numba's functions can read: those that define them, every spider
    module these import, directly or not, and __init__."""
    read, todo = set(), ["__init__"] + [name for name, source in sources.items() if _JIT.search(source)]
    while todo:
        name = todo.pop()
        if name in read or name not in sources:
            continue
        read.add(name)
        todo.extend(_imported(sources[name]))
    return read


def numba_key(here):
    """A hash of the sources numba's functions can read. Finding them parses the modules (0.1 s), so the hash is kept
    under the hash of every source, in __pycache__/numba-keys."""
    sources, every = {}, hashlib.sha1()
    for path in sorted(glob.glob(os.path.join(here, "*.py"))):
        name = os.path.basename(path)[:-3]
        with open(path, "rb") as f:
            sources[name] = f.read()
        every.update(name.encode() + b"\0" + sources[name] + b"\0")
    memo = os.path.join(here, "__pycache__", "numba-keys", every.hexdigest())
    try:
        with open(memo) as f:
            return f.read()
    except OSError:
        pass
    key = hashlib.sha1()
    for name in sorted(numba_sources(sources)):
        key.update(name.encode() + b"\0" + sources[name] + b"\0")
    try:
        os.makedirs(os.path.dirname(memo), exist_ok=True)
        with open(f"{memo}.{os.getpid()}", "w") as f:
            f.write(key.hexdigest())
        os.replace(f"{memo}.{os.getpid()}", memo)
    except OSError:
        pass
    return key.hexdigest()


# numba checks a cached function against its own file only, not the constants it reads from other modules (planner2d's
# EXTENT, set by SPIDER_EXTENT and SPIDER_FLAT, forage2d's REACH, ...): the cache is kept apart for every map size, tag
# reading (SPIDER_TAG_REACH, SPIDER_TAG_SLANT, SPIDER_MATS) and version of the sources numba can read, else a stale one
# silently reads the map with another size. A change to any other module (deaths, distil, the tools) keeps the cache:
# compiling anew took 172 of a deaths run's 1360 s (runs/prof/deaths-f8, 2026-12-22).
_here = os.path.dirname(__file__)
_extent = os.environ.get("SPIDER_EXTENT") or ("flat" if os.environ.get("SPIDER_FLAT") else "2.8")
for _mark, _variable in (("r", "SPIDER_TAG_REACH"), ("s", "SPIDER_TAG_SLANT")):
    if os.environ.get(_variable):
        _extent += f"-{_mark}{os.environ[_variable]}"
if os.environ.get("SPIDER_MATS"):
    _extent += "-mats"
_dir = os.path.join(_here, "__pycache__", f"numba-{_extent}-{numba_key(_here)[:12]}")
# A cache dir set by hand is kept; one inherited from a process that imported spider (a test starting runs in other
# map sizes) is not: it may be another size's. The mark is not named SPIDER_...: those are the world's settings, which
# spider/provenance.py writes into launches.txt.
if os.environ.get("NUMBA_CACHE_DIR", _dir) == os.environ.get("NUMBA_CACHE_DIR_SET_BY_SPIDER", _dir):
    os.environ["NUMBA_CACHE_DIR"] = os.environ["NUMBA_CACHE_DIR_SET_BY_SPIDER"] = _dir
    # numba reads the variable once, when it is first imported: a script that imported it before spider would
    # otherwise cache spider's functions beside their sources, for every map size alike.
    if "numba" in sys.modules:
        sys.modules["numba"].core.config.CACHE_DIR = _dir
