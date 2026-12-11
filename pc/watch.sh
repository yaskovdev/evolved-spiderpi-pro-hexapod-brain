#!/bin/bash
# Run on the Mac: exits as soon as any machine runs fewer evolutions than when it started (a run finished or died), so
# whoever waits on it (an agent's background command) learns at once that a machine needs new work. Polls every 2
# minutes. Hosts are ssh names of the PCs (default pc1 pc2); the Mac's own runs are counted too.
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
while sleep 120; do
  now=($(count))
  for i in "${!start[@]}"; do
    [[ ${now[$i]} == - ]] && continue
    if (( now[i] < start[i] || now[i] == 0 )); then echo "$(date +%H:%M) changed: ${start[*]} -> ${now[*]}"; exit 0; fi
  done
done
