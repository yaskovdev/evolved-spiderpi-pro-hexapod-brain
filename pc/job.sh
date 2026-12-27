#!/bin/bash
# One run, as a pueue task (pc/submit.sh queues it):
#
#     pc/job.sh [-o FILE] [-t THREADS] [-m GB] [KEY=VALUE...] ARGS
#
# ARGS starting with spider. are that module and its args, any other ARGS spider.evolve --gpu with those args; the
# leading KEY=VALUE args (SPIDER_FLAT=worlds/train-*.json) are the run's environment. It waits till the run's threads
# and memory (THREADS and GB at its peak if given, else what its args say) fit the machine (pc/gate.py), then runs it
# niced from the repo, so the machine stays usable, its output into FILE (from the repo) or into the log (pueue log
# <id>) with the libraries' noise filtered out. A run started again resumes from its last generation. pc/gate.py's guard
# watches it and kills it once it holds more than its cap (twice GB, else twice its module's peak or 3/4 of the
# machine's memory budget), saying so in its output.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
out= threads= memory=
while [[ "$1" == -[otm] ]]; do
  case "$1" in
    -o) out=$2 ;;
    -t) threads=$2 ;;
    -m) memory=$2 ;;
  esac
  shift 2
done
trap 'rm -f ~/.spider-gate/$$.*' EXIT
python3 pc/gate.py wait $$ ${threads:+-t "$threads"} ${memory:+-m "$memory"} -- "$@" || exit 1
while [[ "$1" == *=* ]]; do export "$1"; shift; done
if [[ "$1" == spider.* ]]; then command=("$@"); else command=(spider.evolve --gpu "$@"); fi
echo "=== $(date) $(hostname) $(git rev-parse --short HEAD): ${command[*]}"
noise="shared region|^Module|took .* ms|Rewriter|^Warp |CUDA Toolkit|Devices:|\"cpu\"|\"cuda:0\"|Kernel cache|/.cache/warp|z2\[k\] are larger|_warnings.warn|height field collision|number of hfield|warn_overflow|Warning"
if [[ -n "$out" ]]; then
  mkdir -p "$(dirname "$out")"
  PYTHONPATH=. nice -n 10 .venv/bin/python -u -m "${command[@]}" > "$out" 2>&1 &
else
  PYTHONPATH=. nice -n 10 .venv/bin/python -u -m "${command[@]}" > >(grep --line-buffered -v -E "$noise") 2>&1 &
fi
run=$!
python3 pc/gate.py guard "$run" ${memory:+-m "$memory"} -- "${command[@]}" >> "${out:-/dev/stdout}" &
guard=$!
wait "$run"
status=$?
{ kill "$guard"; wait "$guard"; } 2>/dev/null
exit "$status"
