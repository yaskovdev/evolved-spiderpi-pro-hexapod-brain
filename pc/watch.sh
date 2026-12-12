#!/bin/bash
# Run on the Mac: exits as soon as a queued run (pueue task) ends on any machine, done or failed, or a PC has not
# answered three polls in a row, so whoever waits on it (an agent's background command) learns at once that a machine
# needs attention: a run to fetch and score, a free slot to fill. Polls every 2 minutes. Hosts are mac and ssh names of
# the PCs (default mac pc1 pc2).
hosts=${@:-mac pc1 pc2}
ended() {
  if [[ $1 == mac ]]; then pueue status --json 2>/dev/null
  else ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'wsl -d Ubuntu-22.04 --cd ~ -- .local/bin/pueue status --json' 2>/dev/null
  fi | python3 -c '
import json, sys
tasks = json.load(sys.stdin)["tasks"]
print(" ".join(k + ":" + (t.get("label") or k) for k, t in tasks.items() if "Done" in t["status"]))' 2>/dev/null || echo "-"
}
hosts=($hosts)
start=(); silent=()
for i in "${!hosts[@]}"; do start[$i]=$(ended ${hosts[$i]}); done
echo "watching ${hosts[*]}"
while sleep 120; do
  for i in "${!hosts[@]}"; do
    h=${hosts[$i]}
    now=$(ended $h)
    if [[ $now == - ]]; then
      silent[$i]=$(( ${silent[$i]:-0} + 1 ))
      (( silent[i] >= 3 )) && { echo "$(date +%H:%M) $h: no answer"; exit 0; }
      continue
    fi
    silent[$i]=0
    [[ ${start[$i]} == - ]] && start[$i]=$now
    new=$(comm -13 <(tr ' ' '\n' <<< "${start[$i]}" | sort) <(tr ' ' '\n' <<< "$now" | sort) | tr '\n' ' ')
    [[ -n ${new// /} ]] && { echo "$(date +%H:%M) $h ended: $new"; exit 0; }
  done
done
