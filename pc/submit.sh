#!/bin/bash
# Run on the Mac: queues a run on a machine, without touching the runs already going there. The machine's pueue daemon
# starts it as soon as one of its slots (pueue parallel) is free.
#
#     pc/submit.sh HOST [SPIDER_FLAT=worlds/train-*.json] spider.planner2d evolve ... --run runs/<name>
#
# HOST is mac (this Mac) or an ssh name of a PC (pc1, pc2); the label is the run's name. Args must not need quoting
# (no spaces or shell characters). The machine's repo must be at the commit the run needs (git pull there first).
set -e
host=$1; shift
name=$(basename "$(echo "$*" | sed -n 's/.*--run \([^ ]*\).*/\1/p')")
[[ -n "$name" ]] || { echo "no --run in the args" >&2; exit 1; }
if [[ "$host" == mac ]]; then
  pueue add -l "$name" -- bash "$(cd "$(dirname "$0")" && pwd)/job.sh" "$@"
else
  ssh -o BatchMode=yes "$host" "wsl -d Ubuntu-22.04 --cd ~ -- .local/bin/pueue add -l $name -- bash evolved-spiderpi-pro-hexapod-brain/pc/job.sh $*" \
    2>&1 | grep -v "post-quantum\|store now\|openssh.com"
fi
