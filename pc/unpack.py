"""pc/send.sh's side on a PC: unpacks spider-send.tgz from the Windows home into the repo (files of the same names are
overwritten), prints how many files it took, and deletes it, so that it is never unpacked twice.

    python3 pc/unpack.py
"""
import os
import tarfile
from pathlib import Path

from pack import windows_home


def unpacked(tgz, into):
    """Unpacks tgz into the directory into, refusing it whole if a name would land outside; the files it held."""
    with tarfile.open(tgz) as tar:
        members = tar.getmembers()
        for m in members:
            if os.path.isabs(m.name) or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                raise SystemExit(f"{tgz} holds {m.name}: only files and directories inside the repo are unpacked")
        tar.extractall(into, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    return [m.name for m in members if m.isfile()]


def main():
    tgz = windows_home() / "spider-send.tgz"
    if not tgz.exists():
        raise SystemExit(f"no {tgz}: pc/send.sh copies it there first")
    try:
        files = unpacked(tgz, Path(__file__).resolve().parent.parent)
    finally:
        tgz.unlink()
    print(f"took {len(files)} files")


if __name__ == "__main__":
    main()
