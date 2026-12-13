#!/bin/bash
# Runs in WSL as the spider-pueue task (install.ps1), at every startup: the pueue daemon that runs the queued runs
# (pc/submit.sh). A run cut off by a reboot or a crash shows as killed; it is restarted in place, so it resumes from its
# last generation. A killed task whose label a later task carries is not restarted: it was resubmitted, and restarting
# it would run the same run twice into one directory. To restart a run on new code, prefer
# pueue kill <id> && pueue restart --in-place <id>; to stop one for good, pueue kill <id> && pueue remove <id>.
# Keeps this wsl.exe session open while the daemon lives, so WSL does not stop under the runs.
~/.local/bin/pueued &
daemon=$!
until ~/.local/bin/pueue status >/dev/null 2>&1; do sleep 1; done
killed=$(~/.local/bin/pueue status --json | python3 -c '
import json, sys
tasks = json.load(sys.stdin)["tasks"]
def later(k):
    return any(int(j) > int(k) and t.get("label") == tasks[k].get("label") for j, t in tasks.items())
print(" ".join(k for k, t in tasks.items()
               if t["status"].get("Done", {}).get("result") == "Killed" and not (t.get("label") and later(k))))')
[[ -n "$killed" ]] && ~/.local/bin/pueue restart --in-place $killed
wait $daemon
