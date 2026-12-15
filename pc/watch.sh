#!/bin/bash
# Run on the Mac: exits as soon as a queued run (pueue task) ends on any machine, done or failed, a machine has nothing
# running or queued (idle, checked from the start too; with the runs that ended since the start), or a PC has not
# answered three polls in a row, so whoever waits on it (an agent's background command) learns at once that a machine
# needs attention: a run to fetch and score, a free machine to fill. Polls every 2 minutes. Hosts are mac and ssh names
# of the PCs (default mac pc1 pc2); leave out a machine that is meant to stay idle. Work run outside pueue is invisible
# to it, so queue everything (pc/submit.sh).
# Tasks labelled <job>-<number> are parts of one job (a score split into parts; so never end a run's name in a bare
# number): they end together, reported as <highest task id>:<job>-* once all have ended, but a failed part at once.
# So are the tasks whose labels start with a PREFIX given by -b (a batch of runs, such as an experiment's scores),
# reported as <highest task id>:PREFIX*.
#
#     pc/watch.sh [-b PREFIX]... [HOST...]
batches=()
while [[ "$1" == -b ]]; do batches+=("$2"); shift 2; done
hosts=${@:-mac pc1 pc2}
ended() {
  if [[ $1 == mac ]]; then pueue status --json 2>/dev/null
  else ssh -o BatchMode=yes -o ConnectTimeout=8 "$1" 'wsl -d Ubuntu-22.04 --cd ~ -- .local/bin/pueue status --json' 2>/dev/null
  fi | python3 -c '
import json, re, sys
tasks = json.load(sys.stdin)["tasks"]
busy = any(s in t["status"] for t in tasks.values() for s in ("Running", "Queued", "Paused", "Stashed", "Locked"))
ended, jobs = [], {}
for k, t in tasks.items():
    label, status = t.get("label") or k, t["status"]
    done = "Done" in status
    part = re.fullmatch(r"(.+)-[0-9]+", label)
    job = next((b + "*" for b in sys.argv[1:] if label.startswith(b)), part and part[1] + "-*")
    if job:
        jobs.setdefault(job, []).append((int(k), done))
    if done and (not job or (status["Done"] if isinstance(status, dict) else t).get("result") != "Success"):
        ended.append(k + ":" + label)
ended += [f"{max(parts)[0]}:{job}" for job, parts in jobs.items() if all(done for _, done in parts)]
print(" ".join(ended + ([] if busy else ["idle"])))' "${batches[@]}" 2>/dev/null || echo "-"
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
    new=$(comm -13 <(tr ' ' '\n' <<< "${start[$i]}" | sort) <(tr ' ' '\n' <<< "$now" | grep -vx idle | sort) |
      tr '\n' ' ')
    [[ -z ${new// /} ]] && new=
    [[ " $now " == *" idle "* ]] && { echo "$(date +%H:%M) $h idle${new:+, ended: $new}"; exit 0; }
    [[ -n $new ]] && { echo "$(date +%H:%M) $h ended: $new"; exit 0; }
  done
done
