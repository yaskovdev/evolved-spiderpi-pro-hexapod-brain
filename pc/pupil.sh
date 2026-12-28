#!/bin/bash
# Queue the pupil of the hand-made teacher's ARM (letters as in pc/teacher_flags.sh; it must start with M, the explorer
# fed) on HOST from the Mac (pc/submit.sh), as exp165 and exp169: distilled as exp144's over 21600 s from the pupils'
# start brain (gaits/pupil-start.npz: exp130's --init, runs/exp93-evolve-from-pupil-s1, lost on 22.12 and recovered to
# within 0.003 a weight) with seed S (default 1), its last round kept (--champion last, exp232), to runs/EXP-PWF8DKCRSM<letters><tag>-sS, for each tag in TAGS
# (default Ut: distil --skip-lying-motion and --skip-rising-sleep, exp191; U: the first only; Utc: Ut, sensing too
# whether it was charging at the last decision, --sense-charged 2, exp209; "-": without), with distil --robust
# ROBUST (default 0.5, distil's own: with U, exp179's R1 lost to it; unless 0.5, the name ends in R and its digits:
# R1, R75); each grafted with exp93-memory's forgetting (...T), then its distil_fit --events --dock in each world
# (--robust 1 and 0, 32 episodes each, to runs/fitNNN-...) and spider.deaths at k0 over 6 hours in FLATS (default
# "1 3 4 5") to runs/EXPd; CELLS=1 adds its 20 cells after the graft (pc/cells.sh, to runs/EXP). With TEACHER_HOST,
# the teacher's own spider.deaths there in TEACHER_FLATS (default FLATS) to runs/EXPd too. WORLD_TAGS: the world's letters
# (pc/teacher.sh's TAGS, e.g. mdg0.02f4h0.01w0.00001b0.02: the mats, the gyro, the walls' Kalman fix) for every task
# (the distil, the fits, the deaths, the teacher's), each name then ending in -WORLD_TAGS; not with CELLS.
# WALL: distil --wall-weight WALL (exp234; the name ends in w and its digits: w4).
# FUSED=1 trains with distil --fused-rnn --torch-threads 1 (issue 61): about 3 times as fast on pc2, its pupils dying
# as the loop's do over six seeds (exp208). P: the pueue priority (default 0). DRY=1 prints
# the pc/submit.sh commands (the tasks after the distil then wait on id 0). The pupil's films: pc/pupil_films.sh.
# Usage: EXP=.. [S=1] [TAGS=Ut] [ROBUST=0.5] [FLATS=..] [CELLS=1] [FUSED=1] [P=0] [TEACHER_HOST=..] [TEACHER_FLATS=..]
#        [WORLD_TAGS=..] [WALL=..] [DRY=1] pc/pupil.sh HOST GROUP ARM
# e.g. EXP=exp169 P=4 pc/pupil.sh pc2 "" MIFOD5KG35B50L05Z60
set -e
cd "$(dirname "$0")/.."
source pc/teacher_flags.sh
host=$1 group=$2 arm=$3
[[ -n $EXP && -n $arm ]] || { sed -n 2,21p pc/pupil.sh >&2; exit 1; }
[[ $arm == M* ]] || { echo "ARM must start with M (the explorer fed): $arm" >&2; exit 1; }
FIT=fit${EXP#exp}
PRIO=${P:-0}
FLATS=${FLATS:-1 3 4 5}
s=${S:-1}
ROBUST=${ROBUST:-0.5}
r=""
[[ $ROBUST == 0.5 ]] || { r=${ROBUST#0.}; r=R${r#.}; }
wall=""
[[ -n $WALL ]] && { r=${r}w$WALL; wall="--wall-weight $WALL"; }
fused=""
[[ -n $FUSED && $FUSED != 0 ]] && fused="--fused-rnn --torch-threads 1"
[[ -n $WORLD_TAGS && -n $CELLS ]] && { echo "WORLD_TAGS does not go with CELLS" >&2; exit 1; }
world_tags "$WORLD_TAGS"
ws=${WORLD_TAGS:+-$WORLD_TAGS}
submit() {  # pc/submit.sh's arguments: prints the task's id
  if [[ -n $DRY ]]; then echo "pc/submit.sh $*" >&2; echo 0; return; fi
  local out id
  out=$(bash pc/submit.sh "$@" 2>&1)
  id=$(echo "$out" | sed -n 's/.*(id \([0-9]*\)).*/\1/p' | head -1)
  [[ -n $id ]] || { echo "no task id: $out" >&2; return 1; }
  echo "$id"
}
for tag in ${TAGS-Ut}; do
  [[ $tag == - ]] && tag=""
  pupil=PWF8DKCRSM${arm#M}$tag$r
  skip=""
  [[ $tag == U ]] && skip=--skip-lying-motion
  [[ $tag == Ut || $tag == Utc ]] && skip="--skip-lying-motion --skip-rising-sleep"
  charged=--sense-charged
  [[ $tag == Utc ]] && charged="--sense-charged 2"
  run=runs/$EXP-$pupil-s$s$ws grafted=runs/$EXP-${pupil}T-s$s$ws
  id=$(submit $host ${group:+-g $group} -p $PRIO -l $EXP-$pupil-s$s$ws -o $run.txt SPIDER_FLAT=worlds/train "${tags[@]}" spider.distil \
    --teacher digest --like runs/exp93-memory --init gaits/pupil-start.npz --plates-known \
    $charged --holdout 16 --threads 6 --seconds 21600 --know-chargers 0.5 --dark-after 4 --dark-when-emptied \
    --way-margin 2 --wall-cost 200 --unknown-cost 3 --frontier-turn 1 $WORLD $(teacher $arm) $skip \
    --robust $ROBUST $fused $wall --champion last --seed $s --run $run)
  echo "distil $pupil-s$s: $id"
  id=$(submit $host ${group:+-g $group} -p $PRIO -l $EXP-graft-$pupil-s$s$ws -a $id -t 1 -o $grafted.txt \
    spider.graft_memory $run/champion.npz runs/exp93-memory/champion.npz $grafted)
  echo "graft ${pupil}T-s$s: $id"
  for w in 1 0; do
    fit=$(submit $host ${group:+-g $group} -p $PRIO -l $FIT-${pupil}T-s$s$ws-r$w -a $id -t 2 \
      -o runs/$FIT-${pupil}T-s$s$ws-r$w.txt SPIDER_FLAT=worlds/train "${tags[@]}" spider.distil_fit $grafted --events --dock \
      --episodes 32 --threads 2 --robust $w)
    echo "distil_fit ${pupil}T-s$s --robust $w: $fit"
  done
  for f in $FLATS; do
    n=${EXP}d-${pupil}T-s$s-$f-k0$ws
    d=$(submit $host ${group:+-g $group} -p $PRIO -l $n -a $id -o runs/${EXP}d/$n.txt SPIDER_FLAT=worlds/train/$f.json \
      "${tags[@]}" spider.deaths runs/${EXP}d/${pupil}T-s$s-$f-k0$ws $grafted/champion.npz $SCORE --seconds 21600 --know-chargers 0)
    echo "deaths ${pupil}T-s$s flat $f: $d"
  done
  if [[ -n $CELLS ]]; then
    # FLATS (the deaths') must not narrow the cells: all 20, whatever FLATS was given.
    EXP=$EXP BRAIN=$grafted NAME= AFTER=$id P=$PRIO FLATS= KS= bash pc/cells.sh $host "$group"
    echo "cells ${pupil}T-s$s: after $id"
  fi
done
[[ -n "$TEACHER_HOST" ]] || exit 0
for f in ${TEACHER_FLATS:-$FLATS}; do
  n=${EXP}d-X0U3WF8DKCR$arm-$f-k0$ws
  d=$(submit $TEACHER_HOST -p $PRIO -l $n -o runs/${EXP}d/$n.txt SPIDER_FLAT=worlds/train/$f.json "${tags[@]}" \
    spider.deaths runs/${EXP}d/X0U3WF8DKCR$arm-$f-k0$ws runs/exp93-memory/champion.npz --teach $(teacher $arm) \
    $(score_of $arm) --seconds 21600 --know-chargers 0)
  echo "deaths X0U3WF8DKCR$arm flat $f on $TEACHER_HOST: $d"
done
