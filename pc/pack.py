"""pc/fetch.sh's side on a PC: tars the repo's PATHs (globs; directories go whole) to spider-fetch.tgz in the Windows
home, for pc/fetch.sh to copy to the Mac, leaving out the files of the runs not ended yet (pueue's queued and running
tasks: their -o FILE, --each FILE, --png FILE and --run DIR), so a file half written is not taken for a finished one.
Prints what it took and what it left out.

    python3 pc/pack.py PATH...
"""
import glob
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path

NOT_ENDED = ("Running", "Queued", "Paused", "Stashed", "Locked")
WRITES = re.compile(r"(?:^|\s)(?:-o|--each|--png|--run)[ =](\S+)")


def being_written(tasks):
    """The paths that pueue's tasks not ended yet write (pueue status --json's tasks)."""
    paths = set()
    for task in tasks.values():
        if any(state in task["status"] for state in NOT_ENDED):
            paths.update(os.path.normpath(p) for p in WRITES.findall(task.get("command") or ""))
    return paths


def chosen(patterns, skip):
    """(files to take, files left out): the files the patterns match, those under a matched directory too, but not
    those in skip or under a directory in it."""
    take, left = [], []
    for pattern in patterns:
        for match in sorted(glob.glob(pattern)):
            files = [match] if os.path.isfile(match) else sorted(
                os.path.join(d, f) for d, _, names in os.walk(match) for f in names)
            for f in map(os.path.normpath, files):
                written = any(f == s or f.startswith(s + os.sep) for s in skip)
                (left if written else take).append(f)
    return list(dict.fromkeys(take)), list(dict.fromkeys(left))


def windows_home():
    """The Windows home, seen from WSL: where scp from the Mac puts files and takes them from."""
    home = subprocess.run(["cmd.exe", "/c", "echo %USERPROFILE%"], capture_output=True, text=True).stdout.strip()
    return Path(subprocess.run(["wslpath", home], capture_output=True, text=True).stdout.strip())


def main():
    os.chdir(Path(__file__).resolve().parent.parent)
    out = windows_home() / "spider-fetch.tgz"
    out.unlink(missing_ok=True)
    status = subprocess.run([str(Path.home() / ".local/bin/pueue"), "status", "--json"], capture_output=True, text=True)
    take, left = chosen(sys.argv[1:], being_written(json.loads(status.stdout)["tasks"]))
    if left:
        print(f"left out {len(left)} files of runs not ended: {' '.join(left)}")
    if not take:
        print("no files to take")
        return
    with tarfile.open(out, "w:gz") as tar:
        for f in take:
            tar.add(f)
    print(f"took {len(take)} files ({sum(os.path.getsize(f) for f in take) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
