#!/bin/bash
# Whether a change keeps a run's bits, as a speed-up must (experiment 181's fused walls, the posts' grid): queues on
# the Mac (pc/submit.sh, priority P, default 1: ahead of the queue) spider.deaths of the hand-made teacher's ARM in
# FLAT over SECONDS, both worlds (default the teacher MIFOD5KG35B50L05Z60U4Pn in flat 7 for 1800 s, at THREADS
# threads, default 2), once by the code in OLD and once by the code in NEW (directories: this repo, a git worktree or
# a clone; .venv and runs get linked in from this repo where missing), waits for both, compares their deaths.tsv,
# plates.tsv and death maps (npz) and prints how long each ran. Into OUT (default /tmp/same-bits: OUT/old, OUT/new and
# their output OUT/old.txt, OUT/new.txt). Exits 1 if anything differs (but a death map's flags may grow: the options
# added since, off). Edit in a worktree, as the Mac's runs read this tree: git worktree add /tmp/wt-x -b x; (edit, test
# there); pc/same_bits.sh . /tmp/wt-x
# Usage: [OUT=..] [THREADS=..] [P=..] pc/same_bits.sh OLD NEW [ARM:FLAT [SECONDS]]
set -e
[[ $# -ge 2 && -d $1 && -d $2 ]] || { sed -n 2,10p "$0" >&2; exit 1; }
trees=("$(cd "$1" && pwd)" "$(cd "$2" && pwd)")
cd "$(dirname "$0")/.."
main=$(dirname "$(cd "$(git rev-parse --git-common-dir)" && pwd)")  # the main tree, with .venv and runs
source pc/teacher_flags.sh
IFS=: read -r arm flat <<< "${3:-MIFOD5KG35B50L05Z60U4Pn:7}"
seconds=${4:-1800} threads=${THREADS:-2} OUT=${OUT:-/tmp/same-bits}
world=worlds/train/$flat.json
[[ $flat == home ]] && world=worlds/flat.json
rm -rf "$OUT/old" "$OUT/new" "$OUT/old.txt" "$OUT/new.txt"
mkdir -p "$OUT"
ids=()
S=$(score_of "$arm")
for side in old new; do
  code=${trees[0]}
  [[ $side == new ]] && code=${trees[1]}
  for link in .venv runs; do [[ -e $code/$link ]] || ln -s "$main/$link" "$code/$link"; done
  ids+=($(bash "$code/pc/submit.sh" mac -l "same-bits-$side" -t "$threads" -p "${P:-1}" -o "$OUT/$side.txt" \
    SPIDER_FLAT=$world spider.deaths "$OUT/$side" runs/exp93-memory/champion.npz --teach $(teacher "$arm") \
    ${S/--threads 4/--threads $threads} --seconds "$seconds" --know-chargers 0 |
    sed -n 's/.*(id \([0-9]*\)).*/\1/p'))
done
[[ ${#ids[@]} == 2 ]] || { echo "not queued" >&2; exit 1; }
echo "queued ${ids[*]}: $arm in flat $flat over $seconds s"
pueue wait "${ids[@]}" > /dev/null
same=1
for f in deaths.tsv plates.tsv; do
  cmp -s "$OUT/old/$f" "$OUT/new/$f" && echo "$f the same" || { echo "$f DIFFERS"; same=0; }
done
# The death maps array by array, bit for bit; but flags may grow: an option added since appends its own, off.
.venv/bin/python - "$OUT/old" "$OUT/new" <<'PY' || same=0
import pathlib, sys
import numpy as np
old, new = map(pathlib.Path, sys.argv[1:3])
names = sorted(p.name for p in old.glob("*.npz"))
if names != sorted(p.name for p in new.glob("*.npz")):
    sys.exit(print(f"the death maps differ: {len(names)} old, {len(list(new.glob('*.npz')))} new") or 1)
bad, grown = 0, set()
for name in names:
    a, b = np.load(old / name), np.load(new / name)
    for k in sorted(set(a.files) | set(b.files)):
        if k not in a.files or k not in b.files:
            print(f"{name}: {k} only in the {'new' if k in b.files else 'old'} one")
            bad = 1
            continue
        x, y = a[k], b[k]
        if k == "flags" and x.ndim == y.ndim == 1 and x.dtype == y.dtype and len(y) > len(x) \
                and x.tobytes() == y[:len(x)].tobytes():
            grown.add((len(x), len(y)))
        elif x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            print(f"{name}: {k} DIFFERS")
            bad = 1
print(f"death maps: {len(names)}" + "".join(f"; flags grew from {m} to {n}, the old the same" for m, n in sorted(grown)))
sys.exit(bad)
PY
pueue status --json | python3 -c '
import json, os, sys
tasks = json.load(sys.stdin)["tasks"]
for side, i, out in zip(("old", "new"), sys.argv[1:3], sys.argv[3:]):
    s = os.stat(out)  # made when the run starts (past the gate), last written as it ends
    result = tasks[i]["status"]["Done"]["result"]
    print(f"{side}: task {i} {result}, ran {(s.st_mtime - s.st_birthtime) / 60:.1f} min")
' "${ids[@]}" "$OUT/old.txt" "$OUT/new.txt"
[[ $same == 1 ]] && echo "the same bits" || { echo "NOT the same bits"; exit 1; }
