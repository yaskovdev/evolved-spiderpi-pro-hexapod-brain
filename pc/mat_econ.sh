#!/bin/bash
# Run on the Mac: the mats' economy checked by the oracle (exp466; task-and-progress.md's "two mats are enough for a
# brain that knows where they are, one is not"): planner2d score's oracle-seen knowing every mat and wall from the start
# (--know-chargers 1, a resident), in the flat world of the judge (JUDGE, the judge's TAGS, SCORE but for the reflex's
# own flags), each arena a task of its own (a week's life is hours), both worlds, a TSV row an arena and world.
#
#     OUT=.. RESERVE=.. REFILL=.. [LEN=7200] [KEEP=] [ARENAS=8] [MEM=1.5] pc/mat_econ.sh HOST FLAT...
#
# FLAT as pc/teacher.sh's (home, 1 to 9, tN); KEEP=1 leaves only the mat nearest the start (SPIDER_MATS_KEEP), the
# one-mat check. Rows go to runs/OUT/oracle-<flat>-r<RESERVE>-t<REFILL>-s<LEN>[-keep<KEEP>]-a<arena>.tsv.
set -e
cd "$(dirname "$0")/.."
source pc/teacher_flags.sh
[[ $# -ge 2 && -n $OUT && -n $RESERVE && -n $REFILL ]] || { sed -n 2,11p "$0" >&2; exit 1; }
LEN=${LEN:-7200}
TAGS=mdg0.02f4h0.01w0.00001b0.02ln4_0.08k4u9i0.45p1_10t2.2_0_0.3S
world_tags $TAGS
[[ -n $KEEP ]] && tags+=(SPIDER_MATS_KEEP=$KEEP)
host=$1; shift
S=$(echo $SCORE | sed "s/--dark-after 4 //; s/--dark-when-emptied //; s/--way-margin 2 //; s/--wall-cost 200 //;
  s/--unknown-cost 3 //; s/--frontier-turn 1 //; s/--frontier-reach //; s/--threads 4/--threads 1/;
  s/--reserve [0-9.]*/--reserve $RESERVE/; s/--refill [0-9.]* [0-9.]*/--refill $REFILL $REFILL/")
[[ $SCORE =~ --first\ ([0-9]+) ]] && first=${BASH_REMATCH[1]}
for f in "$@"; do
  flat=worlds/train/$f.json
  [[ $f == home ]] && flat=worlds/flat.json
  [[ $f == t* ]] && flat=worlds/test/${f#t}.json
  [[ -f $flat ]] || { echo "no flat $f" >&2; exit 1; }
  for ((a = first; a < first + ${ARENAS:-8}; a++)); do
    n=oracle-$f-r$RESERVE-t$REFILL-s$LEN${KEEP:+-keep$KEEP}-a$a
    cmd=(SPIDER_FLAT=$flat "${tags[@]}" OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 spider.planner2d score oracle-seen
         ${S/--episodes 64 --first $first/--episodes 1 --first $a} --seconds $LEN --know-chargers 1
         --each runs/$OUT/$n.tsv)
    if [[ -n "$DRY" ]]; then echo "${cmd[*]}"; continue; fi
    bash pc/submit.sh $host ${P:+-p $P} -l $OUT-$n -t 1 -m ${MEM:-1.5} -o runs/$OUT/$n.txt "${cmd[@]}" 2>&1 |
      grep -q "New task" || { echo "$n not queued" >&2; exit 1; }
  done
done
