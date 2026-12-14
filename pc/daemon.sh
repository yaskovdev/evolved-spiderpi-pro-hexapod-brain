#!/bin/bash
# Runs in WSL as the spider-pueue task (install.ps1), at every startup: the pueue daemon that runs the queued runs
# (pc/submit.sh). A run cut off by a reboot or a crash shows as killed; it is restarted in place, so it resumes from its
# last generation. A killed task whose label a later task carries is not restarted: it was resubmitted, and restarting
# it would run the same run twice into one directory; unless that task waits on it, itself or through others
# (pc/submit.sh -a): then it goes on with the run, and pueue failed it (DependencyFailed) when the killed one ended, so
# it is restarted too, still waiting.
# To restart a run on new code, prefer pueue kill <id> && pueue restart --in-place <id>; to stop one for good,
# pueue kill <id> && pueue remove <id>. Keeps this wsl.exe session open while the daemon lives, so WSL does not stop
# under the runs.
~/.local/bin/pueued &
daemon=$!
until ~/.local/bin/pueue status >/dev/null 2>&1; do sleep 1; done
sleep 3  # lets the daemon fail the tasks waiting on the killed ones first, so none is failed after its restart
killed=$(~/.local/bin/pueue status --json | python3 -c '
import json, sys
tasks = json.load(sys.stdin)["tasks"]
def result(k):
    return tasks[k]["status"].get("Done", {}).get("result") if k in tasks else None
def waits_on(j, k):
    return any(str(d) == k or str(d) in tasks and waits_on(str(d), k) for d in tasks[j]["dependencies"])
def resubmitted(k):
    return any(int(j) > int(k) and t.get("label") == tasks[k].get("label") and not waits_on(j, k)
               for j, t in tasks.items())
restart = [k for k in tasks if result(k) == "Killed" and not (tasks[k].get("label") and resubmitted(k))]
waiting = [k for k in tasks if result(k) == "DependencyFailed"]
while True:
    more = [k for k in waiting if k not in restart and any(str(d) in restart for d in tasks[k]["dependencies"])
            and all(str(d) in restart or result(str(d)) == "Success" for d in tasks[k]["dependencies"])]
    if not more:
        break
    restart += more
print(" ".join(sorted(restart, key=int)))')
[[ -n "$killed" ]] && ~/.local/bin/pueue restart --in-place $killed
wait $daemon
