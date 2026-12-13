#!/bin/bash
# Run on the Mac: exits as soon as a queued run (pueue task) ends on any machine, done or failed, a machine has nothing
# running or queued (idle, checked from the start too), or a PC has not answered three polls in a row, so whoever waits
# on it (an agent's background command) learns at once that a machine needs attention: a run to fetch and score, a free
# machine to fill. Polls every 2 minutes. Hosts are mac and ssh names of the PCs (default mac pc1 pc2); leave out a
# machine that is meant to stay idle. Work run outside pueue is invisible to it, so queue everything (pc/submit.sh).
hosts=${@:-mac pc1 pc2}
ended() {
  if [[ $1 == mac ]]; then pueue status --json 2>/dev/null
  else ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'wsl -d Ubuntu-22.04 --cd ~ -- .local/bin/pueue status --json' 2>/dev/null
  fi | python3 -c '
import json, sys
tasks = json.load(sys.stdin)["tasks"]
busy = any(s in t["status"] for t in tasks.values() for s in ("Running", "Queued", "Paused", "Stashed", "Locked"))
print(" ".join([k + ":" + (t.get("label") or k) for k, t in tasks.items() if "Done" in t["status"]] + ([] if busy else ["idle"])))' 2>/dev/null || echo "-"
}
hosts=($hosts)
start=(); silent=()
for i in "${!hosts[@]}"; do start[$i]=$(ended ${hosts[$i]}); done
echo "watching ${hosts[*]}"
first=1
while (( first )) || sleep 120; do
  first=0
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
    [[ " $now " == *" idle "* ]] && { echo "$(date +%H:%M) $h idle"; exit 0; }
    new=$(comm -13 <(tr ' ' '\n' <<< "${start[$i]}" | sort) <(tr ' ' '\n' <<< "$now" | sort) | tr '\n' ' ')
    [[ -n ${new// /} ]] && { echo "$(date +%H:%M) $h ended: $new"; exit 0; }
  done
done
