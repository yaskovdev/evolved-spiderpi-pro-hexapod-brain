#!/bin/bash
# Queue a brain's 20 cells (exp149's score with --each tables: home and flats 1 to 9, at k0 and k0.5, over LEN s,
# default 21600) on HOST from the Mac (pc/submit.sh), as exp163 and exp165 scored the grafted pupils, to
# runs/EXP/EXP-NAME-<flat>-k<k>-s<LEN>.{txt,tsv}. BRAIN/champion.npz must be there, or be made by task AFTER there.
# NAME defaults to BRAIN's name without its experiment (runs/exp169-PWF8...-s1: PWF8...-s1). FLATS and KS (default
# "0 05") narrow the cells; P sets the pueue priority; DRY=1 prints the commands. The teacher's cells: pc/teacher.sh.
# Usage: EXP=.. BRAIN=runs/.. [NAME=..] [AFTER=..] [P=..] [LEN=..] [FLATS=..] [KS=..] [DRY=1] pc/cells.sh HOST [GROUP]
# e.g. EXP=exp165 BRAIN=runs/exp160-PWF8DKCRSMIFOD5KG35B50L05UT-s1 P=1 pc/cells.sh pc2
set -e
cd "$(dirname "$0")/.."
source pc/teacher_flags.sh
host=$1 group=$2
[[ -n $EXP && -n $BRAIN && -n $host ]] || { sed -n 2,8p pc/cells.sh >&2; exit 1; }
LEN=${LEN:-21600}
name=${NAME:-$(basename "$BRAIN" | sed 's/^exp[0-9]*[a-z]*-//')}
for f in ${FLATS:-home 1 2 3 4 5 6 7 8 9}; do
  flat=worlds/train/$f.json
  [[ $f == home ]] && flat=worlds/flat.json
  for k in ${KS:-0 05}; do
    kc=0
    [[ $k == 05 ]] && kc=0.5
    n=$EXP-$name-$f-k$k-s$LEN
    cmd=($host ${group:+-g $group} ${P:+-p $P} -l $n ${AFTER:+-a $AFTER} -t 4 -o runs/$EXP/$n.txt SPIDER_FLAT=$flat
         spider.planner2d score $BRAIN/champion.npz $SCORE --seconds $LEN --know-chargers $kc --each runs/$EXP/$n.tsv)
    if [[ -n $DRY ]]; then echo "pc/submit.sh ${cmd[*]}"; continue; fi
    bash pc/submit.sh "${cmd[@]}" 2>&1 | grep "New task" || { echo "$n not queued" >&2; exit 1; }
  done
done
