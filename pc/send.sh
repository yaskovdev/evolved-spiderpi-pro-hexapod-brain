#!/bin/bash
# Run on the Mac: copies files (not in git) from this repo into a PC's, e.g. a start brain, or a run that ended here or
# on another PC (pc/fetch.sh it first) to be scored there; pc/fetch.sh's other way:
#
#     pc/send.sh HOST PATH...    e.g. pc/send.sh pc2 runs/exp134-PWF8DKCRSMI-s2
#
# HOST is an ssh name of a PC (pc1, pc2); PATHs are from this repo (directories go whole). pc/unpack.py there unpacks
# them into its repo, overwriting files of the same names. Send only runs that have ended.
set -o pipefail
host=$1; shift
[[ -n "$host" && $# -gt 0 ]] || { sed -n 2,8p "$0" >&2; exit 1; }
cd "$(dirname "$0")/.." || exit 1
quiet() { grep -v "post-quantum\|store now\|openssh.com\|upgraded" || true; }
tgz=$(mktemp -t spider-send) || exit 1
trap 'rm -f "$tgz"' EXIT
COPYFILE_DISABLE=1 tar czf "$tgz" "$@" || exit 1
scp -q "$tgz" "$host:spider-send.tgz" 2>&1 | quiet || exit 1
ssh -o BatchMode=yes "$host" "wsl -d Ubuntu-22.04 --cd ~ -- python3 evolved-spiderpi-pro-hexapod-brain/pc/unpack.py" \
  2>&1 | quiet
