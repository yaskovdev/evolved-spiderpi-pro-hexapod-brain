#!/bin/bash
# Prints how many runs are going and the last generation of each run in args.txt (next to this script).
dir=$(dirname "$(readlink -f "$0")")
echo "running: $(pgrep -fc 'python -u -m spider')"
tr -d '\r' < "$dir/args.txt" | grep -v '^#' | sed -n 's/.*--run \([^ ]*\).*/\1/p' | while read -r run; do
  name=$(basename "$run")
  echo "== $name"
  grep '^gen' "$dir/logs/$name.log" 2>/dev/null | tail -1
done
