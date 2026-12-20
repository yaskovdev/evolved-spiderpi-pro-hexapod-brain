#!/bin/bash
# Run on the Mac: copies results (not in git) from a PC into this repo, leaving out the files of the runs not ended
# there (pc/pack.py: each queued or running task's -o FILE, --each FILE, --png FILE and --run DIR), so a file half
# written is not taken for a finished one:
#
#     pc/fetch.sh HOST PATH...    e.g. pc/fetch.sh pc2 runs/exp127 'runs/exp127-*/fitness.csv'
#
# HOST is an ssh name of a PC (pc1, pc2). PATHs are from the repo there; directories go whole, and globs (quoted, so
# that the PC expands them) match there. Files here of the same names are overwritten: each machine writes its own runs.
host=$1; shift
[[ -n "$host" && $# -gt 0 ]] || { sed -n 2,9p "$0" >&2; exit 1; }
cd "$(dirname "$0")/.." || exit 1
quiet() { grep -v "post-quantum\|store now\|openssh.com\|upgraded" || true; }
ssh -o BatchMode=yes "$host" "wsl -d Ubuntu-22.04 --cd ~ -- python3 evolved-spiderpi-pro-hexapod-brain/pc/pack.py \
  $(printf "'%s' " "$@")" 2>&1 | quiet
tgz=$(mktemp -t spider-fetch)
scp -q "$host:spider-fetch.tgz" "$tgz" 2>&1 | quiet
if [[ -s $tgz ]]; then tar xzf "$tgz"; fi
rm -f "$tgz"
