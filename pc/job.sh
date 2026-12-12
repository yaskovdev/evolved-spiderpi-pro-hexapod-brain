#!/bin/bash
# One run, as a pueue task (pc/submit.sh queues it): args starting with spider. are that module and its args, any
# other args spider.evolve --gpu with those args. Runs niced from the repo, so the machine stays usable, with the
# libraries' noise filtered out of the log (pueue log <id>). A run started again resumes from its last generation.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
# Leading KEY=VALUE args (SPIDER_FLAT=worlds/train-*.json) are the run's environment.
while [[ "$1" == *=* ]]; do export "$1"; shift; done
if [[ "$1" == spider.* ]]; then command=("$@"); else command=(spider.evolve --gpu "$@"); fi
echo "=== $(date) $(hostname) $(git rev-parse --short HEAD): ${command[*]}"
PYTHONPATH=. nice -n 10 .venv/bin/python -u -m "${command[@]}" 2>&1 \
  | grep --line-buffered -v -E "shared region|^Module|took .* ms|Rewriter|^Warp |CUDA Toolkit|Devices:|\"cpu\"|\"cuda:0\"|Kernel cache|/.cache/warp|z2\[k\] are larger|_warnings.warn|height field collision|number of hfield|warn_overflow|Warning"
exit "${PIPESTATUS[0]}"
