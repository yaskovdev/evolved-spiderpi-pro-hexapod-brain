#!/bin/bash
# Queue the hand-made teacher's runs from the Mac (pc/submit.sh), an arm's letters as in pc/teacher_flags.sh, into
# runs/OUT:
#   deaths: spider.deaths of each ARM:FLAT over LEN s (default 21600) to runs/OUT/X0U3WF8DKCR<arm>-<flat>-k<KNOW>
#           (KNOW: --know-chargers, default 0); TAGS=rRsS reads the tags within R m (SPIDER_TAG_REACH) and S degrees
#           slantwise (SPIDER_TAG_SLANT; either part may go; exp173), with m mats on the floor instead of tags
#           (SPIDER_MATS, exp215; d the dark ones seen too, SPIDER_MATS_DARK, exp221; jN_F one mat moved N to F m
#           once, SPIDER_MATS_MOVE, exp230), with zM_S the doors but the balcony's opening and shutting every M s
#           on average, shut S of the time (SPIDER_DOORS), with y walls the rays'
#           free floor does not wear away (SPIDER_STICKY_WALLS, exp222), with oO gG cC the pose
#           dead-reckoned (SPIDER_ODOMETRY: the step's scale error O,
#           the gyro's bias G °/s, the creep C m/s, each an sd, missing ones 0; exp216; vV the gyro's further bias
#           for each kind of walking, V °/s, exp223; eM_S the gyro's turn scale, mean M and sd S fractions,
#           SPIDER_GYRO_SCALE, exp227; tD a stall dead-reckoned as a free walk till found after D s (99999 never;
#           tD_1 its slide then taken back, tD_2 all it walked those D s, as the robot does, exp257; tD_R_S a
#           stall only while slower than S times the free walk, exp258),
#           SPIDER_STALL, exp256), with f the brain mending the
#           heading by the walls' axes (SPIDER_POSE_FIX, exp217; f2 the position too, f3 the position by the plates'
#           marks as it starts to charge, f4 the heading through a Kalman filter (hHwW its wander, bB the
#           bias before any reading, SPIDER_POSE_Q), f5 the walls read but nothing mended, f6 f4 with f3's
#           marks, f7 f4 with f2's position, f8 f4 with a bias for each kind of walking, f9 f4 with the
#           gyro's turn scale (exp228); qQ the Kalman filter's gate widening to Q times its spread,
#           SPIDER_POSE_GATE; xR_G[_L[_C]] f2/f7's
#           shift: its reach R m, gain G, least gain L and cost C, SPIDER_POSE_SHIFT, exp225; aR_G f3/f6's anchor:
#           its reach R m and the share G of the way to the mark, SPIDER_POSE_ANCHOR, exp226; l the position and the
#           plates' marks estimated together, SPIDER_MAT_SLAM, exp260 (lB_D_W_T_S its errors, spider/mat_slam.py);
#           nB_D the plates' sightings off by B° in bearing and D of their distance (sd), SPIDER_MAT_NOISE; kN[_S_L]
#           N chairs, legs L m across at the corners of an S m square (SPIDER_CHAIRS, exp263); uS each wall ray the
#           nearest of S rays across its sector (SPIDER_WALL_SECTOR, exp263); iM the camera missing a mat in sight
#           with the chance M (SPIDER_MAT's miss, the pad score's 0.15, exp264); pN_E the mat filter mapping a mat
#           once seen in N decisions none more than E s apart (SPIDER_MAT_CONFIRM, exp264); S the way's first steps
#           by its own prices (SPIDER_WAY_SIGHT=1, exp266, the default since)), the
#           name then ends in
#           -TAGS. With ARENA (one of score's, as 133 or
#           as its seed 2000133) only that arena, both worlds, at 1 thread (a smoke run), the name then ends in -a133:
#           alone it draws other noise than in score's batch (planner2d.score_batch), so its rows are not the full
#           run's; a film is.
#   films:  the film (trace) of each ARM:FLAT:ARENA (as in deaths; the name has the seed, -a2000133) over FLEN s
#           (default 1800) to runs/OUT, nominal; FILM_WORLD=robust films the robust world, the name then ends in
#           -robust. GIF=1 also draws it to runs/OUT, .gif, a frame every EVERY decisions (default 6), on the
#           machine whose bits the run's were. MAP_AT="S..." also saves the robot's memory (map, cells looked at, walls
#           faced) at the decisions nearest those seconds to runs/OUT, .npz. TAGS as in deaths, the name then has -TAGS
#           before -aARENA; KNOW as in deaths, the name then has -kKNOW after the flat (none at 0).
#   cells:  planner2d score of each ARM:FLAT at k0 and k0.5 (KS, default "0 05") over LEN s with --each tables (exp149's
#           cells) to runs/OUT/OUT-X0U3WF8DKCR<arm>-<flat>-k<k>-s<LEN>.
#   maps:   spider.map_eval of each ARM:FLAT over LEN s (the memory map against the truth; Plan 27), TAGS and KNOW as
#           in deaths, to runs/OUT/X0U3WF8DKCR<arm>-<flat>-k<KNOW>[-TAGS]-maps.tsv.
#   legs:   body3d teacher (six legs in MuJoCo, task-and-progress.md's measure) of each ARM:FLAT on ARENAS of score's
#           arenas from its --first (default 64), in WORLDS (default "nominal robust"), over LEN s, WORKERS (default
#           8) at once, a run a flat and world, each arena a row (and its flat-world run's) to
#           runs/OUT/OUT-X0U3WF8DKCR<arm>-<flat>-k<KNOW>[-TAGS]-a<first seed>[-robust].tsv. TAGS and KNOW as in
#           deaths. Each flat and world has its own arenas (spider/seeds.py), the ratchet's (SEEDS=validation: the
#           validation's); SEED=N runs the arenas from seed N instead (the judge's test is worlds/test, FLAT test).
#           For the judge the modes are given, not defaulted (the addendum, item 8): LEN 7200 (2 h) or 604800 (a week),
#           ARENAS, and K, the first of each cell's arenas (spider.seeds' k), a new block for each comparison
#           (the Measure page records the blocks used); DIAG=1 lets them default (LEN 6 h, ARENAS 64, K score's
#           --first), a diagnosis legs_report judges only with --partial.
#           Each life's journal (forage2d.run's) goes to runs/OUT/journals; a week has no flat-world run beside.
#           IDLE=still|lie runs the do-nothing brain instead (body3d teacher --idle), in the same world and arenas,
#           the name then has -IDLE after the flat. ORACLE=1 runs the first oracle (oracle-legs: knows the flat, the
#           mats and its pose; the ceiling, never judged) instead, the name then has -oracle after the flat; ORACLE=2
#           the second (oracle-legs-seen: the flat and its pose, a mat only once seen), -oracle2. START="LO HI" sets
#           the start's charge (the judge's 0.15 0.3; the second oracle's test 0.15 0.15).
# FLAT is home, 1 to 19, or all (home and 1 to 19, the judge's training flats, 2.01); a test flat (worlds/test, held
# out: the verdict only) is t1, t2, ..., or test (all of them). DRY=1 prints the commands; P sets the pueue priority.
# Usage: OUT=.. [DRY=1] [P=..] pc/teacher.sh deaths HOST GROUP ARM:FLAT[:ARENA]...
#        OUT=.. [FLEN=..] [GIF=1] [FILM_WORLD=robust] [MAP_AT="S..."] [KNOW=..] pc/teacher.sh films HOST GROUP \
#            ARM:FLAT:ARENA...
#        OUT=.. [LEN=..] [TAGS=..] [ARENAS=..] [WORLDS=..] [SEEDS=..|SEED=..] [IDLE=..|ORACLE=1] pc/teacher.sh legs \
#            HOST GROUP ARM:FLAT...
#        OUT=.. [KS=..] pc/teacher.sh cells HOST GROUP ARM:FLAT...
#        OUT=.. [LEN=..] [TAGS=..] pc/teacher.sh maps HOST GROUP ARM:FLAT...
# e.g. OUT=exp175 P=3 pc/teacher.sh deaths pc2 "" MIFOD5KG35B50L05Z60U4PC30b0rw05:1
set -e
LEN=${LEN:-21600}
KNOW=${KNOW:-0}
cd "$(dirname "$0")/.."
source pc/teacher_flags.sh
usage() { sed -n 2,40p pc/teacher.sh >&2; exit 1; }
[[ $# -ge 4 && -n $OUT ]] || usage
case ${FILM_WORLD:-nominal} in
  nominal) world=--nominal suffix= ;;
  robust) world= suffix=-robust ;;
  *) echo "FILM_WORLD is nominal or robust, not $FILM_WORLD" >&2; exit 1 ;;
esac
mode=$1 host=$2 group=$3; shift 3
world_tags "$TAGS"
xs=()
for x in "$@"; do
  if [[ $x == *:all ]]; then for f in home $(seq 1 19); do xs+=("${x%:all}:$f"); done
  elif [[ $x == *:test ]]; then for f in worlds/test/*.json; do f=${f##*/}; xs+=("${x%:test}:t${f%.json}"); done
  else xs+=("$x"); fi
done
# All checked before any is queued: in "$A{v10:1,v40:1}" bash expands the braces first, and the arms come out empty.
# An arena is one of score's, as 133 or as its seed 2000133 (planner2d.EPISODE_BASE): a film of 133 fails at the start,
# and deaths of 2000133 would run another arena.
BASE=2000000
[[ $SCORE =~ --first\ ([0-9]+) ]] && first=${BASH_REMATCH[1]}
[[ $SCORE =~ --episodes\ ([0-9]+) ]] && episodes=${BASH_REMATCH[1]}
for x in "${xs[@]}"; do
  IFS=: read -r arm f a <<< "$x"
  [[ -n $arm && ($f == home || -f worlds/train/$f.json || ($f == t* && -f worlds/test/${f#t}.json)) ]] ||
    { echo "not ARM:FLAT (an empty arm or no such flat): $x" >&2; exit 1; }
  if [[ $mode == films || ($mode == deaths && -n $a) ]]; then
    [[ $a =~ ^[0-9]+$ ]] && (( 10#$a % BASE >= first && 10#$a % BASE < first + episodes )) ||
      { echo "no arena of score's $episodes from $first (as 133 or as its seed 2000133): $x" >&2; exit 1; }
  fi
done
if [[ $mode == legs ]]; then
  if [[ -z $DIAG && -z $SEED ]]; then
    [[ ($LEN == 7200 || $LEN == 604800) && -n $ARENAS && -n $K ]] ||
      { echo "legs for the judge: give LEN=7200|604800, ARENAS and K (or DIAG=1 for a diagnosis)" >&2; exit 1; }
  fi
  ys=()
  for x in "${xs[@]}"; do
    IFS=: read -r arm f a <<< "$x"
    for w in ${WORLDS:-nominal robust}; do
      # Each flat and world its own arenas (spider/seeds.py): SEEDS=ratchet (default) or validation.
      ys+=("$x:${SEED:-$(.venv/bin/python -m spider.seeds ${SEEDS:-ratchet} $f $w ${K:-$first})}:$w")
    done
  done
  xs=("${ys[@]}")
fi
[[ $mode == cells ]] && { ys=(); for x in "${xs[@]}"; do for k in ${KS:-0 05}; do ys+=("$x:$k"); done; done; xs=("${ys[@]}"); }
for x in "${xs[@]}"; do
  IFS=: read -r arm f a w <<< "$x"
  [[ $mode != cells && $mode != legs && -n $a ]] && a=$((10#$a % BASE))
  flat=worlds/train/$f.json
  [[ $f == home ]] && flat=worlds/flat.json
  [[ $f == t* ]] && flat=worlds/test/${f#t}.json
  case $mode in
    deaths)
      d=X0U3WF8DKCR$arm-$f-k$KNOW${TAGS:+-$TAGS}${a:+-a$a}
      n=$OUT-$d
      S=$(score_of $arm) t=4
      if [[ -n $a ]]; then S="${S/--threads 4/--threads 1}"; S="${S/--episodes 64/--episodes 1}"; S="${S/--first 100/--first $a}"; t=1; fi
      cmd=(SPIDER_FLAT=$flat "${tags[@]}" spider.deaths runs/$OUT/$d runs/exp93-memory/champion.npz --teach
           $(teacher $arm) $S --seconds $LEN --know-chargers $KNOW) ;;
    films)
      k=; [[ $KNOW != 0 ]] && k=-k$KNOW
      seed=$((BASE + a))
      n=$OUT-X0U3WF8DKCR$arm-$f$k${TAGS:+-$TAGS}-a$seed$suffix
      F=$(score_of $arm); F="${F/--threads 4/--threads 1}"
      cmd=(SPIDER_FLAT=$flat "${tags[@]}" spider.planner2d film runs/exp93-memory/champion.npz $seed
           $([[ -n $GIF ]] && echo "runs/$OUT/$n.gif --every ${EVERY:-6}" || echo -) --trace runs/$OUT/$n.csv
           --teach $(teacher $arm) $F --seconds ${FLEN:-1800} --know-chargers $KNOW
           $world)
      [[ -n $MAP_AT ]] && cmd+=(--maps runs/$OUT/$n.npz --map-at $MAP_AT)
      t=1 ;;
    legs)
      seed=$a
      n=$OUT-X0U3WF8DKCR$arm-$f${IDLE:+-$IDLE}${ORACLE:+-oracle}${ORACLE/1}-k$KNOW${TAGS:+-$TAGS}-a$seed$([[ $w == robust ]] && echo -robust || true)
      F=$(score_of $arm); F="${F/--threads 4/--threads 1}"
      [[ -n $START ]] && F="${F/--start-charge 0.15 0.3/--start-charge $START}"
      nom=; [[ $w == nominal ]] && nom=--nominal
      brain=(runs/exp93-memory/champion.npz $seed - --teach $(teacher $arm) $F --know-chargers $KNOW) t_=("${tags[@]}")
      if [[ -n $ORACLE ]]; then
        # The oracle (a ceiling, never judged) is told the truth, and the reflex's own flags are not its.
        F=$(sed -E 's/--(episodes|first|way-margin|wall-cost|unknown-cost|frontier-turn|dark-after) [0-9]+//g;
          s/--(dark-when-emptied|frontier-reach)//g' <<< "$F")
        brain=(oracle-legs$([[ $ORACLE == 2 ]] && echo -seen || true) $seed - $F) t_=("${tags[@]/SPIDER_SENSORS_ONLY=1}")
      fi
      cmd=(SPIDER_FLAT=$flat ${t_[@]} OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
           OPENBLAS_NUM_THREADS=1 spider.body3d teacher ${IDLE:+--idle $IDLE} --journal runs/$OUT/journals
           $([[ $LEN -ge 604800 ]] && echo --no-flat || true) --each runs/$OUT/$n.tsv --arenas ${ARENAS:-64}
           --workers ${WORKERS:-8} "${brain[@]}" --seconds $LEN $nom)
      t=${WORKERS:-8} ;;
    cells)
      kc=0; [[ $a == 05 ]] && kc=0.5
      n=$OUT-X0U3WF8DKCR$arm-$f-k$a-s$LEN
      cmd=(SPIDER_FLAT=$flat spider.planner2d score runs/exp93-memory/champion.npz --teach $(teacher $arm)
           $(score_of $arm) --seconds $LEN --know-chargers $kc --each runs/$OUT/$n.tsv)
      t=4 ;;
    maps)
      d=X0U3WF8DKCR$arm-$f-k$KNOW${TAGS:+-$TAGS}-maps
      n=$OUT-$d
      cmd=(SPIDER_FLAT=$flat "${tags[@]}" spider.map_eval runs/$OUT/$d.tsv score runs/exp93-memory/champion.npz --teach
           $(teacher $arm) $(score_of $arm) --seconds $LEN --know-chargers $KNOW)
      t=4 ;;
    *) usage ;;
  esac
  if [[ -n "$DRY" ]]; then echo "${cmd[*]}"; continue; fi
  bash pc/submit.sh $host ${group:+-g $group} ${P:+-p $P} -l $n -t $t -o runs/$OUT/$n.txt "${cmd[@]}" 2>&1 |
    grep "New task" || { echo "$n not queued" >&2; exit 1; }
done
