#!/bin/bash
# Run on the Mac: sets the priority of tasks queued on a machine (mac or a PC's ssh name). Of the tasks a group may
# start, pueue starts those of the highest priority first (default 0; pc/submit.sh -p), and pc/gate.py lets them in
# first, so a few runs queued behind a long batch need not wait for all of it. Only queued or stashed tasks can be
# changed (pueue edit, its "editor" a script that rewrites their priority); the others are left as they are (given to
# pueue edit, a task not there left those before it locked) and it exits non-zero. It prints each task's priority then:
#
#     pc/priority.sh HOST PRIORITY ID...
host=$1 priority=$2
shift 2 2>/dev/null
[[ $priority =~ ^-?[0-9]+$ && $# -gt 0 ]] || { echo "usage: pc/priority.sh HOST PRIORITY ID..." >&2; exit 1; }
set -o pipefail
run() {
  if [[ $host == mac ]]; then
    bash -s
  else
    ssh -o BatchMode=yes "$host" 'wsl -d Ubuntu-22.04 --cd ~ -- bash -s' 2>&1 | grep -v "post-quantum\|store now\|openssh.com"
  fi
}
run <<EOF
export PATH=\$HOME/.local/bin:\$PATH
tasks() {
  pueue status --json | python3 -c '
import json, sys
tasks = json.load(sys.stdin)["tasks"]
for i in "$*".split():
    t = tasks.get(i)
    s = t and (next(iter(t["status"])) if isinstance(t["status"], dict) else t["status"])
    if sys.argv[1] == "editable":
        print(i if s in ("Queued", "Stashed") else "")
    else:
        print(i, "no such task" if t is None else "priority %s %s %s" % (t["priority"], s, t["label"] or ""))' "\$1"
}
editable=\$(tasks editable)
status=0
[[ \$(echo \$editable | wc -w) -eq $# ]] || status=1
if [[ -n \$(echo \$editable) ]]; then
  editor=\$(mktemp)
  cat > \$editor <<'EOS'
#!/bin/bash
perl -pi -e 's/^priority = .*/priority = $priority/' "\$1"
EOS
  chmod +x \$editor
  EDITOR=\$editor pueue edit \$editable || status=1
  rm -f \$editor
fi
tasks show
exit \$status
EOF
