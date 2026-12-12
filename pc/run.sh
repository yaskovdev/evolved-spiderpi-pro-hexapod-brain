#!/bin/bash
# Runs every line of args.txt (next to this script) at once: a line starting with spider. is that module and its args,
# any other line spider.evolve --gpu with those args; lines starting with # are skipped. Each run logs to
# logs/<run name>.log and a run started again resumes. The runs are niced, so the PC stays usable. Started by the
# spider-evolve task (start.cmd); stop.cmd stops them. With an argument it reads that file instead of args.txt: the
# spider-evolve-2 task runs args2.txt, for runs started while those of args.txt still run (start.cmd 2).
dir=$(dirname "$(readlink -f "$0")")
args=${1:-args.txt}
cd ~/evolved-spiderpi-pro-hexapod-brain
mkdir -p "$dir/logs"
# The process group of all the runs, for stop.cmd.
echo $$ > ~/spider-evolve${1:+-${args%.txt}}.pid
while read -r line; do
  line=$(echo "$line" | tr -d '\r')
  [[ -z "$line" || "$line" == \#* ]] && continue
  name=$(basename "$(echo "$line" | sed -n 's/.*--run \([^ ]*\).*/\1/p')")
  echo "=== $(date) start: $line" >> "$dir/logs/$name.log"
  if [[ "$line" == spider.* ]]; then command="$line"; else command="spider.evolve --gpu $line"; fi
  PYTHONPATH=. nice -n 10 .venv/bin/python -u -m $command 2>&1 \
    | grep --line-buffered -v -E "shared region|^Module|took .* ms|Rewriter|^Warp |CUDA Toolkit|Devices:|\"cpu\"|\"cuda:0\"|Kernel cache|/.cache/warp|z2\[k\] are larger|_warnings.warn|height field collision|number of hfield|warn_overflow|Warning" \
    >> "$dir/logs/$name.log" &
done < "$dir/$args"
wait
