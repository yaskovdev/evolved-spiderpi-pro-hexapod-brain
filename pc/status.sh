#!/bin/bash
# Prints the machine's busy threads (pc/gate.py), the queue's slots and each run in the queue: its pueue id, state
# (Waiting: started by the queue, waiting for threads at pc/gate.py), name and last generation (from its fitness.csv).
# ~/spider-status on the PCs; works on the Mac too.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"
pueue status --json 2>/dev/null | python3 -c '
import json, re, sys
from pathlib import Path
sys.path.insert(0, "pc")
import gate
threads, waiting = gate.status()
print(threads)
state = json.load(sys.stdin)
for name, group in state["groups"].items():
    slots, going = group["parallel_tasks"], group["status"].lower()
    print(f"slots: {slots} ({name}, {going})")
for key, task in sorted(state["tasks"].items(), key=lambda kv: int(kv[0])):
    status, = task["status"]
    if status == "Done":
        status = task["status"]["Done"]["result"]
        status = status if isinstance(status, str) else next(iter(status))
    command = task.get("original_command") or task.get("command", "")
    if status == "Running" and any(command.endswith(" " + w["args"]) for w in waiting):
        status = "Waiting"
    run = re.search(r"--run (\S+)", command)
    last = ""
    if run and (Path(run.group(1)) / "fitness.csv").exists():
        line = (Path(run.group(1)) / "fitness.csv").read_text().strip().splitlines()[-1].split(",")
        last = f"gen {line[0]}, best {line[1]}"
    label = task.get("label") or ""
    print(f"{key:>3} {status:<9} {label:<40} {last}")
' || echo "pueue is not running"
