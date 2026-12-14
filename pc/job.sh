#!/bin/bash
# One run, as a pueue task (pc/submit.sh queues it):
#
#     pc/job.sh [-o FILE] [-t THREADS] [KEY=VALUE...] ARGS
#
# ARGS starting with spider. are that module and its args, any other ARGS spider.evolve --gpu with those args; the
# leading KEY=VALUE args (SPIDER_FLAT=worlds/train-*.json) are the run's environment. It waits till the run's threads
# (THREADS if given, else what its args say) fit the machine (pc/gate.py), then runs it niced from the repo, so the
# machine stays usable, its output into FILE (from the repo) or into the log (pueue log <id>) with the libraries'
# noise filtered out. A run started again resumes from its last generation.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
out= threads=
while [[ "$1" == -[ot] ]]; do
  if [[ "$1" == -o ]]; then out=$2; else threads=$2; fi
  shift 2
done
trap 'rm -f ~/.spider-gate/$$.*' EXIT
python3 pc/gate.py wait $$ ${threads:+-t "$threads"} -- "$@" || exit 1
while [[ "$1" == *=* ]]; do export "$1"; shift; done
if [[ "$1" == spider.* ]]; then command=("$@"); else command=(spider.evolve --gpu "$@"); fi
echo "=== $(date) $(hostname) $(git rev-parse --short HEAD): ${command[*]}"
if [[ -n "$out" ]]; then
  mkdir -p "$(dirname "$out")"
  PYTHONPATH=. nice -n 10 .venv/bin/python -u -m "${command[@]}" > "$out" 2>&1
  exit
fi
PYTHONPATH=. nice -n 10 .venv/bin/python -u -m "${command[@]}" 2>&1 \
  | grep --line-buffered -v -E "shared region|^Module|took .* ms|Rewriter|^Warp |CUDA Toolkit|Devices:|\"cpu\"|\"cuda:0\"|Kernel cache|/.cache/warp|z2\[k\] are larger|_warnings.warn|height field collision|number of hfield|warn_overflow|Warning"
exit "${PIPESTATUS[0]}"
