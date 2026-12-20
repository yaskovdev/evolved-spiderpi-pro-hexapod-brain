#!/bin/bash
# The line pc/submit.sh prints after it queues a run, to see a machine whose runs would wait:
#
#     pc/busy.sh GROUP [NAME]
#
# NAME (pc/submit.sh's HOST), the threads busy and the runs waiting for theirs (pc/gate.py status), and the runs queued
# in the pueue group GROUP, not started yet (each waits for one of the group's slots, then at the gate).
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
PATH=~/.local/bin:$PATH
echo "${2:+$2: }$(python3 pc/gate.py status | head -1); $(pueue status -g "$1" | grep -c Queued) queued in $1"
