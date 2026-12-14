#!/bin/bash
# Runs in WSL as the spider-pueue task (install.ps1), at every startup: the pueue daemon that runs the queued runs
# (pc/submit.sh). Before it starts, pueue's saved state tells which tasks were running: a reboot or a crash cut them off
# and pueue restores them as killed, so they are restarted in place and resume from their last generation (a task
# queued after one, pc/submit.sh -a, waits on it again). pueue also pauses every group that has queued tasks, so the
# groups that were going are started again. Tasks killed by hand stay killed (till 15.12 they were restarted too,
# unless a later task carried their label, and the paused groups stayed paused). To restart a run on new code, prefer
# pueue kill <id> && pueue restart --in-place <id>; to stop one, pueue kill <id> (pueue remove <id> drops it from the
# list). Keeps this wsl.exe session open while the daemon lives, so WSL does not stop under the runs.
read -r cut live < <(python3 -c '
import json, os
try:
    state = json.load(open(os.path.expanduser("~/.local/share/pueue/state.json")))
except (OSError, ValueError):
    state = {"tasks": {}, "groups": {}}
cut = [k for k, t in state["tasks"].items() if "Running" in t["status"] or "Paused" in t["status"]]
live = [g for g, group in state["groups"].items() if group["status"] == "Running"]
print(",".join(cut) or "-", ",".join(live) or "-")')
~/.local/bin/pueued &
daemon=$!
until ~/.local/bin/pueue status >/dev/null 2>&1; do sleep 1; done
[[ $cut == [0-9]* ]] && ~/.local/bin/pueue restart --in-place ${cut//,/ }
[[ $live != - && -n $live ]] && for group in ${live//,/ }; do ~/.local/bin/pueue start -g "$group"; done
wait $daemon
