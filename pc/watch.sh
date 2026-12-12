#!/bin/bash
# Run on the Mac: exits as soon as any machine runs fewer evolutions than the most it ran while watched (a run finished or died), or a
# PC has not answered three polls in a row, so whoever waits on it (an agent's background command) learns at once that
# a machine needs attention. Polls every 2 minutes. Hosts are ssh names of the PCs (default pc1 pc2); the Mac's own runs are counted too.
hosts=${@:-pc1 pc2}
count() {
  echo -n "$(pgrep -f "^[^ ]*python[^ ]* (-u )?-m spider\.(planner2d evolve|evolve)" | wc -l | tr -d ' ')"
  for h in $hosts; do
    n=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$h" 'wsl -d Ubuntu-22.04 -- bash ~/spider-status' 2>/dev/null \
      | sed -n 's/^running: //p')
    echo -n " ${n:--}"
  done
}
start=($(count)); echo "start: mac $hosts = ${start[*]}"
silent=()
while sleep 120; do
  now=($(count))
  for i in "${!start[@]}"; do
    if [[ ${now[$i]} == - ]]; then
      silent[$i]=$(( ${silent[$i]:-0} + 1 ))
      if (( silent[i] >= 3 )); then echo "$(date +%H:%M) no answer: ${start[*]} -> ${now[*]}"; exit 0; fi
      continue
    fi
    silent[$i]=0
    if (( now[i] < start[i] )); then echo "$(date +%H:%M) changed: ${start[*]} -> ${now[*]}"; exit 0; fi
    # Runs launched after the watch began count too: compare with the most seen, not with the count at the start.
    if (( now[i] > start[i] )); then echo "$(date +%H:%M) more: ${start[*]} -> ${now[*]}"; start[$i]=${now[$i]}; fi
  done
done
