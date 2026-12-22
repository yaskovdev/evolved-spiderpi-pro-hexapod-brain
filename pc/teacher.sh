#!/bin/bash
# Queue the hand-made teacher's runs from the Mac (pc/submit.sh), an arm's letters as in pc/teacher_flags.sh, into
# runs/OUT:
#   deaths: spider.deaths of each ARM:FLAT over LEN s (default 21600) to runs/OUT/X0U3WF8DKCR<arm>-<flat>-k<KNOW>
#           (KNOW: --know-chargers, default 0); TAGS=rRsS reads the tags within R m (SPIDER_TAG_REACH) and S degrees
#           slantwise (SPIDER_TAG_SLANT; either part may go; exp173), the name then ends in -TAGS. With ARENA (as 133)
#           only that arena, both worlds, at 1 thread (a smoke run), the name then ends in -aARENA: alone it draws
#           other noise than in score's batch (planner2d.score_batch), so its rows are not the full run's; a film is.
#   films:  the film (trace) of each ARM:FLAT:ARENA over FLEN s (default 1800) to runs/OUT, nominal;
#           FILM_WORLD=robust films the robust world, the name then ends in -robust. MAP_AT="S..." also saves the
#           robot's memory (map, cells looked at, walls faced) at the decisions nearest those seconds to runs/OUT, .npz.
#           TAGS as in deaths, the name then has -TAGS before -aARENA; KNOW as in deaths, the name then has -kKNOW after
#           the flat (none at 0).
#   cells:  planner2d score of each ARM:FLAT at k0 and k0.5 (KS, default "0 05") over LEN s with --each tables (exp149's
#           cells) to runs/OUT/OUT-X0U3WF8DKCR<arm>-<flat>-k<k>-s<LEN>.
# FLAT is home, 1 to 9, or all (home and 1 to 9). DRY=1 prints the commands; P sets the pueue priority.
# Usage: OUT=.. [DRY=1] [P=..] pc/teacher.sh deaths HOST GROUP ARM:FLAT[:ARENA]...
#        OUT=.. [FLEN=..] [FILM_WORLD=robust] [MAP_AT="S..."] [KNOW=..] pc/teacher.sh films HOST GROUP ARM:FLAT:ARENA...
#        OUT=.. [KS=..] pc/teacher.sh cells HOST GROUP ARM:FLAT...
# e.g. OUT=exp175 P=3 pc/teacher.sh deaths pc2 "" MIFOD5KG35B50L05Z60U4PC30b0rw05:1
set -e
LEN=${LEN:-21600}
KNOW=${KNOW:-0}
cd "$(dirname "$0")/.."
source pc/teacher_flags.sh
usage() { sed -n 2,20p pc/teacher.sh >&2; exit 1; }
[[ $# -ge 4 && -n $OUT ]] || usage
case ${FILM_WORLD:-nominal} in
  nominal) world=--nominal suffix= ;;
  robust) world= suffix=-robust ;;
  *) echo "FILM_WORLD is nominal or robust, not $FILM_WORLD" >&2; exit 1 ;;
esac
mode=$1 host=$2 group=$3; shift 3
tags=()
[[ $TAGS =~ r([0-9.]+) ]] && tags+=(SPIDER_TAG_REACH=${BASH_REMATCH[1]})
[[ $TAGS =~ s([0-9.]+) ]] && tags+=(SPIDER_TAG_SLANT=${BASH_REMATCH[1]})
xs=()
for x in "$@"; do
  if [[ $x == *:all ]]; then for f in home 1 2 3 4 5 6 7 8 9; do xs+=("${x%:all}:$f"); done; else xs+=("$x"); fi
done
# All checked before any is queued: in "$A{v10:1,v40:1}" bash expands the braces first, and the arms come out empty.
for x in "${xs[@]}"; do
  IFS=: read -r arm f a <<< "$x"
  [[ -n $arm && ($f == home || -f worlds/train/$f.json) ]] ||
    { echo "not ARM:FLAT (an empty arm or no such flat): $x" >&2; exit 1; }
done
[[ $mode == cells ]] && { ys=(); for x in "${xs[@]}"; do for k in ${KS:-0 05}; do ys+=("$x:$k"); done; done; xs=("${ys[@]}"); }
for x in "${xs[@]}"; do
  IFS=: read -r arm f a <<< "$x"
  flat=worlds/train/$f.json
  [[ $f == home ]] && flat=worlds/flat.json
  case $mode in
    deaths)
      d=X0U3WF8DKCR$arm-$f-k$KNOW${TAGS:+-$TAGS}${a:+-a$a}
      n=$OUT-$d
      S=$SCORE t=4
      if [[ -n $a ]]; then S="${S/--threads 4/--threads 1}"; S="${S/--episodes 64/--episodes 1}"; S="${S/--first 100/--first $a}"; t=1; fi
      cmd=(SPIDER_FLAT=$flat "${tags[@]}" spider.deaths runs/$OUT/$d runs/exp93-memory/champion.npz --teach
           $(teacher $arm) $S --seconds $LEN --know-chargers $KNOW) ;;
    films)
      k=; [[ $KNOW != 0 ]] && k=-k$KNOW
      n=$OUT-X0U3WF8DKCR$arm-$f$k${TAGS:+-$TAGS}-a$a$suffix
      F="${SCORE/--threads 4/--threads 1}"
      cmd=(SPIDER_FLAT=$flat "${tags[@]}" spider.planner2d film runs/exp93-memory/champion.npz $a - --trace runs/$OUT/$n.csv
           --teach $(teacher $arm) $F --seconds ${FLEN:-1800} --know-chargers $KNOW
           $world)
      [[ -n $MAP_AT ]] && cmd+=(--maps runs/$OUT/$n.npz --map-at $MAP_AT)
      t=1 ;;
    cells)
      kc=0; [[ $a == 05 ]] && kc=0.5
      n=$OUT-X0U3WF8DKCR$arm-$f-k$a-s$LEN
      cmd=(SPIDER_FLAT=$flat spider.planner2d score runs/exp93-memory/champion.npz --teach $(teacher $arm) $SCORE
           --seconds $LEN --know-chargers $kc --each runs/$OUT/$n.tsv)
      t=4 ;;
    *) usage ;;
  esac
  if [[ -n "$DRY" ]]; then echo "${cmd[*]}"; continue; fi
  bash pc/submit.sh $host ${group:+-g $group} ${P:+-p $P} -l $n -t $t -o runs/$OUT/$n.txt "${cmd[@]}" 2>&1 |
    grep "New task" || { echo "$n not queued" >&2; exit 1; }
done
