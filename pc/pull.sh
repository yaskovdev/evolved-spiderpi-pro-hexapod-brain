#!/bin/bash
# Run on the Mac: pulls the repo (fast-forward only) in WSL on each PC given (default pc1 pc2) and checks that each is
# then at this repo's HEAD, so that the runs queued next (pc/submit.sh) run the code just pushed. Exits non-zero if
# HEAD is not pushed or a PC is not at it:
#
#     pc/pull.sh [HOST...]
cd "$(dirname "$0")/.." || exit 1
hosts=("$@")
[[ ${#hosts[@]} -gt 0 ]] || hosts=(pc1 pc2)
want=$(git rev-parse HEAD)
[[ $want == "$(git rev-parse '@{u}' 2>/dev/null)" ]] || { echo "HEAD $(git rev-parse --short HEAD) is not pushed" >&2; exit 1; }
fail=0
for host in "${hosts[@]}"; do
  got=$(ssh -o BatchMode=yes "$host" 'wsl -d Ubuntu-22.04 --cd ~ -- bash -s' 2>/dev/null <<'EOF' | grep -E '^[0-9a-f]{40}$' | tail -1
cd ~/evolved-spiderpi-pro-hexapod-brain && git pull -q --ff-only >&2 && git rev-parse HEAD
EOF
  )
  if [[ $got == "$want" ]]; then
    echo "$host ${got:0:7}"
  else
    echo "$host: ${got:+at ${got:0:7}, }not at ${want:0:7}" >&2
    fail=1
  fi
done
exit $fail
