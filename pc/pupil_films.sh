#!/bin/bash
# Queue films (traces) of a pupil from the Mac (pc/submit.sh), or of any brain with its run's args.json beside it (the
# flags it was distilled or evolved with, as --look-near, come from there), in each FLAT:ARENA over FLEN s (default
# 1800), nominal (FILM_WORLD=robust films the robust world, the name then ends in -robust), in the world of
# pc/teacher_flags.sh's SCORE, to runs/OUT/OUT-NAME-FLAT-aARENA.csv, NAME being the brain's run without its experiment
# (runs/exp182-PWF8..UT-s1/champion.npz: PWF8..UT-s1). The brain need only be on HOST. FLAT is home or 1 to 9. The
# teacher's films are pc/teacher.sh's. WORLD_TAGS: the world's letters (pc/teacher.sh's TAGS, e.g.
# mdg0.02f4h0.01w0.00001b0.02: the mats, the gyro, the walls' Kalman fix), the name then has -WORLD_TAGS before -aARENA.
# DRY=1 prints the commands; P sets the pueue priority.
# Usage: OUT=.. [FLEN=..] [FILM_WORLD=robust] [WORLD_TAGS=..] [DRY=1] [P=..]
#        pc/pupil_films.sh HOST GROUP BRAIN FLAT:ARENA...
# e.g. OUT=exp182f pc/pupil_films.sh pc2 "" runs/exp182-PWF8DKCRSMIFOD5KG35B50L05Z60U4PnUT-s1/champion.npz 1:2000134
set -e
cd "$(dirname "$0")/.."
source pc/teacher_flags.sh
usage() { sed -n 2,12p pc/pupil_films.sh >&2; exit 1; }
[[ $# -ge 4 && -n $OUT ]] || usage
case ${FILM_WORLD:-nominal} in
  nominal) world=--nominal suffix= ;;
  robust) world= suffix=-robust ;;
  *) echo "FILM_WORLD is nominal or robust, not $FILM_WORLD" >&2; exit 1 ;;
esac
host=$1 group=$2 brain=$3; shift 3
run=$(basename "$(dirname "$brain")")
name=${run#exp*-}
for x in "$@"; do
  IFS=: read -r f a <<< "$x"
  [[ ($f == home || -f worlds/train/$f.json) && $a =~ ^[0-9]+$ ]] || { echo "not FLAT:ARENA: $x" >&2; exit 1; }
done
world_tags "$WORLD_TAGS"
F="${SCORE/--threads 4/--threads 1}"
for x in "$@"; do
  IFS=: read -r f a <<< "$x"
  flat=worlds/train/$f.json
  [[ $f == home ]] && flat=worlds/flat.json
  n=$OUT-$name-$f${WORLD_TAGS:+-$WORLD_TAGS}-a$a$suffix
  cmd=(SPIDER_FLAT=$flat "${tags[@]}" spider.planner2d film $brain $a - --trace runs/$OUT/$n.csv $F --seconds ${FLEN:-1800}
       --know-chargers 0 $world)
  if [[ -n "$DRY" ]]; then echo "${cmd[*]}"; continue; fi
  bash pc/submit.sh $host ${group:+-g $group} ${P:+-p $P} -l $n -t 1 -o runs/$OUT/$n.txt "${cmd[@]}" 2>&1 |
    grep "New task" || { echo "$n not queued" >&2; exit 1; }
done
