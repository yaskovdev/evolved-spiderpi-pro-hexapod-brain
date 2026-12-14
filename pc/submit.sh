#!/bin/bash
# Run on the Mac: queues a run on a machine, without touching the runs already going there. The machine's pueue daemon
# starts it as soon as one of its group's slots (pueue parallel) is free, and it waits there till its threads fit the
# machine (pc/gate.py), so queue all work, scores too, this way.
#
#     pc/submit.sh HOST [-g GROUP] [-l LABEL] [-o FILE] [-t THREADS] [KEY=VALUE...] spider.MODULE ... --run runs/<name>
#
# HOST is mac (this Mac) or an ssh name of a PC (pc1, pc2); GROUP the pueue group (default: default); LABEL the task's
# name (default: the run's; the parts of a score split into parts <job>-<number>, pc/watch.sh); FILE takes the run's
# output (from the repo; default: the log); THREADS are those it takes if its args do not say (pc/job.sh). It prints
# the threads the run takes. Args must not need quoting (no spaces or shell characters). The machine's repo must be at
# the commit the run needs (git pull there first).
set -e
host=$1; shift
group=default label= threads= job=()
while [[ "$1" == -[glot] ]]; do
  case $1 in
    -g) group=$2 ;;
    -l) label=$2 ;;
    -o) job+=(-o "$2") ;;
    -t) job+=(-t "$2"); threads=$2 ;;
  esac
  shift 2
done
[[ -n "$label" ]] || label=$(basename "$(echo "$*" | sed -n 's/.*--run \([^ ]*\).*/\1/p')")
[[ -n "$label" ]] || { echo "no --run in the args: give a label (-l)" >&2; exit 1; }
echo "$label: $(python3 "$(dirname "$0")/gate.py" need ${threads:+-t "$threads"} -- "$@")"
if [[ "$host" == mac ]]; then
  pueue add -g "$group" -l "$label" -- bash "$(cd "$(dirname "$0")" && pwd)/job.sh" "${job[@]}" "$@"
else
  queue="pueue add -g $group -l $label -- bash evolved-spiderpi-pro-hexapod-brain/pc/job.sh ${job[*]} $*"
  ssh -o BatchMode=yes "$host" "wsl -d Ubuntu-22.04 --cd ~ -- .local/bin/$queue" \
    2>&1 | grep -v "post-quantum\|store now\|openssh.com"
fi
