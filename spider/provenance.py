"""Remembers how a run was launched, so that a good brain from it can be grown again."""
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


def commit():
    """The commit the code runs from; "-dirty" if the code has changes not committed yet."""
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    head = git("rev-parse", "--short", "HEAD") or "unknown"
    return head + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def record(run):
    """Appends the date, the commit and the command of this launch (a start or a resume) to launches.txt of the run."""
    # The world's settings that come from the environment (see spider/flat.py) go before the command.
    env = [f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("SPIDER_")]
    command = shlex.join([*env, Path(sys.executable).name, "-m", _main_module(), *sys.argv[1:]])
    Path(run).mkdir(parents=True, exist_ok=True)
    with open(Path(run) / "launches.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')} {commit()} {command}\n")


def _main_module():
    main = sys.modules["__main__"]
    spec = getattr(main, "__spec__", None)
    return spec.name if spec else sys.argv[0]
