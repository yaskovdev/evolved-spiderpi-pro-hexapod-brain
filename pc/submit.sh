#!/bin/bash
# Run on the Mac: queues a run on a machine, without touching the runs already going there. The machine's pueue daemon
# starts it as soon as one of its group's slots (pueue parallel) is free, and it waits there till its threads and memory
# fit the machine (pc/gate.py), so queue all work, scores too, this way.
#
#     pc/submit.sh HOST [-g GROUP] [-l LABEL] [-o FILE] [-t THREADS] [-m GB] [-a ID] [-p PRIORITY] [-r REPO] \
#         [KEY=VALUE...] spider.MODULE ... --run runs/<name>
#
# HOST is mac (this Mac) or an ssh name of a PC (pc1, pc2); GROUP the pueue group (default: default); PRIORITY puts the
# task ahead of those of lower priority (default 0) waiting for the group's slots (pc/priority.sh) and then at the gate
# (pc/gate.py); LABEL the task's name (default: the run's; the parts of a score split into parts <job>-<number>,
# pc/watch.sh); FILE takes the run's output (from the repo; default: the log); THREADS are the threads it takes and GB
# the memory it holds at its peak if its args do not say (pc/job.sh). It prints the threads and memory the run takes,
# and then how busy the machine is (pc/busy.sh), to see one whose runs would wait. ID is a task there that must end well
# first (pueue's --after; to go on with a run that reaches its --generations, queue it again with more, after it). Args
# must not need quoting (no spaces or shell characters). The machine's repo must be at the commit the run needs (git
# pull there first). REPO is the repo's directory there (default: evolved-spiderpi-pro-hexapod-brain): a second clone
# at another commit (its .venv and runs linked to the first's) runs newer code while older runs go on in the first.
set -e
host=$1; shift
group=default label= threads= memory= after= priority= repo=evolved-spiderpi-pro-hexapod-brain job=()
while [[ "$1" == -[glotmapr] ]]; do
  case $1 in
    -g) group=$2 ;;
    -l) label=$2 ;;
    -o) job+=(-o "$2") ;;
    -t) job+=(-t "$2"); threads=$2 ;;
    -m) job+=(-m "$2"); memory=$2 ;;
    -a) after=$2 ;;
    -p) priority=$2 ;;
    -r) repo=$2 ;;
  esac
  shift 2
done
[[ -n "$label" ]] || label=$(basename "$(echo "$*" | sed -n 's/.*--run \([^ ]*\).*/\1/p')")
[[ -n "$label" ]] || { echo "no --run in the args: give a label (-l)" >&2; exit 1; }
echo "$label: $(python3 "$(dirname "$0")/gate.py" need ${threads:+-t "$threads"} ${memory:+-m "$memory"} -- "$@")"
add=(add -g "$group" -l "$label")
[[ -z "$after" ]] || add+=(--after "$after")
[[ -z "$priority" ]] || add+=(--priority "$priority")
if [[ "$host" == mac ]]; then
  pueue "${add[@]}" -- bash "$(cd "$(dirname "$0")" && pwd)/job.sh" "${job[@]}" "$@"
  bash "$(dirname "$0")/busy.sh" "$group" "$host" || true
else
  queue="pueue ${add[*]} -- bash $repo/pc/job.sh ${job[*]} $*"
  wsl="wsl -d Ubuntu-22.04 --cd ~ --"
  ssh -o BatchMode=yes "$host" "$wsl .local/bin/$queue && $wsl bash $repo/pc/busy.sh $group $host" \
    2>&1 | grep -v "post-quantum\|store now\|openssh.com"
fi
