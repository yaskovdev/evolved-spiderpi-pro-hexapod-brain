# Sourced by pc/teacher.sh and pc/pupil.sh: the hand-made teacher's flags from an arm's letters, and the flags of the
# world its runs are scored in (experiments 150 to 180). Runs are named X0U3WF8DKCR<arm> (a fixed prefix, exp150's);
# the teacher since exp170 is the arm MIFOD5KG35B50L05Z60U4P. Letters (n, m: digits; 0.n: a share of a battery):
#   MI      (leading) fed, it explores until it knows every plate (--teach-explore-fed-until inf; else 4)
#   F       --frontier-free            O     --occlude                  Dn    --occlude-depth 0.n
#   K       --occlude-known            Tn    --occlude-wall 0.n         Gn    --camera-margin 0.n
#   Sn      --teach-stay 0.n           En    --dark-relight n           EnA   --dark-afford
#   Nn      --dark-reserve 0.n         Ln    --lit-afford 0.n           Lnpm  --lit-afford-price m
#   P       --dark-idle                W     --frontier-face            Wn    --face-price n (WI: inf)
#   Hn      --dark-hold n              Vn    --dark-lasts 0.n           Qn    --explore-patience n 3
#   Jn      --dark-early n             R     --frontier-fallback        Zn    --lit-explore 0.n
#   Y       --frontier-border          Wum   (after W, Wn or WI) --face-until m
#   Wvn     (after W, Wn or WI, and um if any) --face-way 0.n: a viewpoint only while the battery spares 0.n more
#   Bn      fed above 0.n (--teach-explore-fed 0.n, --dark-fed 0.n ...; default 0.8)
#   Un      hungry, it explores until it knows n plates (--teach-explore-until n, --dark-fed ... n; default 3)
#   Xn      hungry, it explores only above 0.n (--teach-explore 0.n; default 0, the prefix's X0: at any battery)
#   Cn[bm][r][wm]  --frontier-renew 60n 0.m (without b: 0.60); r: --frontier-reopen; wm: --frontier-renew-way 0.m
#   n       --look-near: a camera ray at its near limit looks no farther (experiment 181)
#   fn      --teach-wait-far 0.n: lying on a dark plate, it waits for it to relight only above 0.n when the plate held
#           lit lies 4 m or farther along its way (else above --teach-wait's 0.3; experiment 183)
#   gn      --walk-gain 0.n: each robot prices its walks at its own pace, by the square of 0.n over its forward gain
#           learnt (experiment 186)
#   an[sm]  --glance n: while it knows fewer than n plates, it turns to face the walls it passed; sm: --glance-every
#           m/10 metres (experiment 190)
#   cn      --pan n: awake and farther than 1 m from the plates it knows, its camera turns n degrees to the left and
#           to the right in turn, looking ahead between (experiment 193; a pupil's distil takes it too, and its scores)
#   ln      --look-reach n/10: the brain takes the tags to be read within n/10 metres, and its look, the walls it
#           faces and its glances go no farther (experiment 194; with TAGS=r..., the reading the world gives)
#   en      --dark-last 0.n: lying on a plate held dark whose relight the memory expects after its battery runs
#           out, it gets up as the battery only just lasts the walk (0.n to spare) to the plate held dark expected to
#           relight soonest (experiment 199)
#   entm    (after en) --dark-last-relight m: the last walk takes each plate held dark to relight m seconds after the
#           memory found it dark, rather than at the memory's wait (experiment 203)
#   hn      --dark-reserve-any 0.n: holding no plate lit, hungry also below the walk to the nearest plate held dark and
#           the wait there plus 0.n, at any count of plates known (experiment 203)
#   o       --know-relight: an oracle, the memory holds each plate it knows that is truly dark till its true
#           relight (experiment 206)
#   in      --teach-lie-within n/100: it lies down only within n cm of where it believes a plate's centre is (else
#           10; experiment 248)
#   mn      --way-margin n: its way keeps n cells (0.1 m) off what its map holds occupied (else SCORE's 2, 0.22 m,
#           less than the body's radius; 3 holds the body's 0.28 m: experiment 265); score_of puts it in SCORE
#   y       --dark-lying: the memory finds a plate dark by its tag unseen there only lying on it (experiment 250)
# A letter matches anywhere in the arm, so a capital must not stand in it for anything else (a, b, c, e, f, g, h,
# i, l, m, n, o, p, r, s, t, u, v, w, y are lower case).

# The judge's world (AGENTS.md, The judge; task-and-progress.md): the battery measured on the robot (exp241, JUDGE's
# SPIDER_BATTERY the drains), full to empty in the 40 min of treading in place the robot walked (the battery session
# of 2026-12-26, runs/battery1: 2388 s of treading, --life 2388; the owner, 2.01), full from empty in 3 h net of
# lying's drain (--charge 10800 --net-charge), each life starting at 0.15 to 0.3 of it (0.1 till the owner, 2.01: from
# 0.1 the second oracle did not reach a mat on flat 5); a mat per 20 m² of rooms, at least 2, rounded up, anywhere the
# robot can lie and no floor farther than 8 m of way from one (JUDGE's SPIDER_MAT_COVER, spider/flat.py); each mat
# holds --reserve and refills from empty in --refill s (exp466); an emptied mat is still seen and lain on, only its
# charge stops till it is half full again (SPIDER_STOCK_UNSEEN: the brain is told the belly on a mat, not the charge).
# Lying down and getting up are the robot's scripts (SPIDER_LYING: 1.7 s and 1.5 s at standing's drain, no fall).
# The brain sees only the robot's sensors (SPIDER_SENSORS_ONLY: no truth, score or mats known), its battery as the
# voltage reads it (SPIDER_VOLTAGE_NOISE: sd 0.0106 a reading, runs/battery1).
JUDGE=(SPIDER_BATTERY=0.07,0.35,0.20,0.11 SPIDER_MAT_COVER=8 SPIDER_LYING=1.7,1.5,0.63 SPIDER_STOCK_UNSEEN=1
  SPIDER_SENSORS_ONLY=1 SPIDER_VOLTAGE_NOISE=0.0106)
WORLD="--charger-area 20 --foods 2 --touch-awake --camera-measured --life 2388 --charge 10800 --net-charge
  --start-charge 0.15 0.3"
SCORE="--reserve 0.218 --apart --gap 1 --sleep --real --collision 2 --hit 1
  --model gaits/self-model1.npz --device cpu --pad 0.15 --fitness energy --refill 6790 6790 --threads 4 --episodes 64
  --first 100 --dark-after 4 --dark-when-emptied --way-margin 2 --wall-cost 200 --unknown-cost 3 --frontier-turn 1
  --camera-walls --camera-near --frontier-reach $WORLD"

score_of() {  # ARM: SCORE with the arm's own way margin (mn), which SCORE, coming after the teacher's flags, would undo
  if [[ $1 =~ m([0-9]+) ]]; then echo "${SCORE/--way-margin 2/--way-margin ${BASH_REMATCH[1]}}"; else echo "$SCORE"; fi
}

teacher() {  # ARM: the teacher's flags
  local until=4 extra=""
  [[ $1 == MI* ]] && until=inf
  [[ $1 == *F* ]] && extra="$extra --frontier-free"
  [[ $1 == *O* ]] && extra="$extra --occlude"
  [[ $1 =~ D([0-9]+) ]] && extra="$extra --occlude-depth 0.${BASH_REMATCH[1]}"
  [[ $1 == *K* ]] && extra="$extra --occlude-known"
  [[ $1 =~ T([0-9]+) ]] && extra="$extra --occlude-wall 0.${BASH_REMATCH[1]}"
  [[ $1 =~ G([0-9]+) ]] && extra="$extra --camera-margin 0.${BASH_REMATCH[1]}"
  [[ $1 =~ S([0-9]+) ]] && extra="$extra --teach-stay 0.${BASH_REMATCH[1]}"
  [[ $1 =~ E([0-9]+) ]] && extra="$extra --dark-relight ${BASH_REMATCH[1]}"
  [[ $1 =~ E[0-9]+A ]] && extra="$extra --dark-afford"
  [[ $1 =~ N([0-9]+) ]] && extra="$extra --dark-reserve 0.${BASH_REMATCH[1]}"
  [[ $1 =~ L([0-9]+) ]] && extra="$extra --lit-afford 0.${BASH_REMATCH[1]}"
  [[ $1 =~ L[0-9]+p([0-9]+) ]] && extra="$extra --lit-afford-price ${BASH_REMATCH[1]}"
  [[ $1 == *P* ]] && extra="$extra --dark-idle"
  [[ $1 == *W* ]] && extra="$extra --frontier-face"
  [[ $1 =~ W([0-9]+) ]] && extra="$extra --face-price ${BASH_REMATCH[1]}"
  [[ $1 == *WI* ]] && extra="$extra --face-price inf"
  [[ $1 =~ W(I|[0-9]+)?u([0-9]+) ]] && extra="$extra --face-until ${BASH_REMATCH[2]}"
  [[ $1 =~ W(I|[0-9]+)?(u[0-9]+)?v([0-9]+) ]] && extra="$extra --face-way 0.${BASH_REMATCH[3]}"
  [[ $1 =~ H([0-9]+) ]] && extra="$extra --dark-hold ${BASH_REMATCH[1]}"
  [[ $1 =~ V([0-9]+) ]] && extra="$extra --dark-lasts 0.${BASH_REMATCH[1]}"
  [[ $1 =~ Q([0-9]+) ]] && extra="$extra --explore-patience ${BASH_REMATCH[1]} 3"
  [[ $1 =~ J([0-9]+) ]] && extra="$extra --dark-early ${BASH_REMATCH[1]}"
  [[ $1 == *R* ]] && extra="$extra --frontier-fallback"
  [[ $1 =~ Z([0-9]+) ]] && extra="$extra --lit-explore 0.${BASH_REMATCH[1]}"
  [[ $1 == *Y* ]] && extra="$extra --frontier-border"
  [[ $1 == *n* ]] && extra="$extra --look-near"
  [[ $1 =~ f([0-9]+) ]] && extra="$extra --teach-wait-far 0.${BASH_REMATCH[1]}"
  [[ $1 =~ g([0-9]+) ]] && extra="$extra --walk-gain 0.${BASH_REMATCH[1]}"
  [[ $1 =~ c([0-9]+) ]] && extra="$extra --pan ${BASH_REMATCH[1]}"
  [[ $1 =~ l([0-9]+) ]] && extra="$extra --look-reach $((10#${BASH_REMATCH[1]} / 10)).$((10#${BASH_REMATCH[1]} % 10))"
  [[ $1 =~ e([0-9]+) ]] && extra="$extra --dark-last 0.${BASH_REMATCH[1]}"
  [[ $1 =~ e[0-9]+t([0-9]+) ]] && extra="$extra --dark-last-relight ${BASH_REMATCH[1]}"
  [[ $1 =~ h([0-9]+) ]] && extra="$extra --dark-reserve-any 0.${BASH_REMATCH[1]}"
  [[ $1 == *o* ]] && extra="$extra --know-relight"
  [[ $1 == *y* ]] && extra="$extra --dark-lying"
  [[ $1 =~ m([0-9]+) ]] && extra="$extra --way-margin ${BASH_REMATCH[1]}"
  [[ $1 =~ i([0-9]+) ]] && extra="$extra --teach-lie-within $((10#${BASH_REMATCH[1]} / 100)).$(printf %02d $((10#${BASH_REMATCH[1]} % 100)))"
  if [[ $1 =~ a([0-9]+)(s([0-9]+))? ]]; then
    extra="$extra --glance ${BASH_REMATCH[1]}"
    if [[ -n ${BASH_REMATCH[3]} ]]; then
      extra="$extra --glance-every $((10#${BASH_REMATCH[3]} / 10)).$((10#${BASH_REMATCH[3]} % 10))"
    fi
  fi
  if [[ $1 =~ C([0-9]+)(b([0-9]+))?(r?)(w([0-9]+))? ]]; then
    extra="$extra --frontier-renew $((BASH_REMATCH[1] * 60)) 0.${BASH_REMATCH[3]:-60}"
    if [[ -n ${BASH_REMATCH[4]} ]]; then extra="$extra --frontier-reopen"; fi
    if [[ -n ${BASH_REMATCH[6]} ]]; then extra="$extra --frontier-renew-way 0.${BASH_REMATCH[6]}"; fi
  fi
  local fed=0.8 hungry=3 floor=0
  [[ $1 =~ B([0-9]+) ]] && fed=0.${BASH_REMATCH[1]}
  [[ $1 =~ U([0-9]+) ]] && hungry=${BASH_REMATCH[1]}
  [[ $1 =~ X([0-9]+) ]] && floor=0.${BASH_REMATCH[1]}
  echo "--teach-explore $floor --teach-explore-until $hungry --teach-wait 0.3 --teach-explore-fed $fed --teach-explore-fed-until
  $until --dark-fed $fed $hungry --keep-relight --frontier-reach --camera-walls --camera-near$extra"
}

# The world's letters (pc/teacher.sh's TAGS) as SPIDER_* settings, into the array tags, after the judge's (JUDGE).
world_tags() {
  tags=("${JUDGE[@]}")
  [[ $1 =~ r([0-9.]+) ]] && tags+=(SPIDER_TAG_REACH=${BASH_REMATCH[1]})
  [[ $1 =~ s([0-9.]+) ]] && tags+=(SPIDER_TAG_SLANT=${BASH_REMATCH[1]})
  [[ $1 =~ m ]] && tags+=(SPIDER_MATS=1)
  [[ $1 =~ d ]] && tags+=(SPIDER_MATS_DARK=1)
  [[ $1 =~ y ]] && tags+=(SPIDER_STICKY_WALLS=1)
  [[ $1 =~ j([0-9._]+) ]] && tags+=(SPIDER_MATS_MOVE=${BASH_REMATCH[1]//_/,})
  [[ $1 =~ z([0-9._]+) ]] && tags+=(SPIDER_DOORS=${BASH_REMATCH[1]//_/,})
  [[ $1 =~ f([0-9]?) ]] && tags+=(SPIDER_POSE_FIX=${BASH_REMATCH[1]:-1})
  [[ $1 =~ q([0-9.]+) ]] && tags+=(SPIDER_POSE_GATE=${BASH_REMATCH[1]})
  [[ $1 =~ x([0-9._]+) ]] && tags+=(SPIDER_POSE_SHIFT=${BASH_REMATCH[1]//_/,})
  [[ $1 =~ a([0-9._]+) ]] && tags+=(SPIDER_POSE_ANCHOR=${BASH_REMATCH[1]//_/,})
  [[ $1 =~ e(-?[0-9._]+) ]] && tags+=(SPIDER_GYRO_SCALE=${BASH_REMATCH[1]//_/,})
  [[ $1 =~ t([0-9._]+) ]] && tags+=(SPIDER_STALL=${BASH_REMATCH[1]//_/,})
  [[ $1 =~ k([0-9._]+) ]] && tags+=(SPIDER_CHAIRS=${BASH_REMATCH[1]//_/,})
  [[ $1 =~ u([0-9]+) ]] && tags+=(SPIDER_WALL_SECTOR=${BASH_REMATCH[1]})
  # The pad and the contact as score's --pad 0.15 and a sure, steady contact: only the camera's miss changes.
  [[ $1 =~ i([0-9.]+) ]] && tags+=(SPIDER_MAT=0.15,1,0,${BASH_REMATCH[1]})
  [[ $1 =~ p([0-9._]+) ]] && tags+=(SPIDER_MAT_CONFIRM=${BASH_REMATCH[1]//_/,})
  [[ $1 =~ S ]] && tags+=(SPIDER_WAY_SIGHT=1)
  if [[ $1 =~ l([0-9._]*) ]]; then
    slam=${BASH_REMATCH[1]//_/,}
    tags+=(SPIDER_MAT_SLAM=${slam:-1})
  fi
  [[ $1 =~ n([0-9.]+_[0-9.]+) ]] && tags+=(SPIDER_MAT_NOISE=${BASH_REMATCH[1]//_/,})
  if [[ $1 =~ h([0-9.]+)w([0-9.]+)(b([0-9.]+))? ]]; then
    tags+=(SPIDER_POSE_Q=${BASH_REMATCH[1]},${BASH_REMATCH[2]}${BASH_REMATCH[4]:+,${BASH_REMATCH[4]}})
  fi
  if [[ $1 =~ [ogcv][0-9.] ]]; then
    odo=()
    for l in o g c; do [[ $1 =~ $l([0-9.]+) ]] && odo+=("${BASH_REMATCH[1]}") || odo+=(0); done
    [[ $1 =~ v([0-9.]+) ]] && odo+=("${BASH_REMATCH[1]}")
    tags+=(SPIDER_ODOMETRY=$(IFS=,; echo "${odo[*]}"))
  fi
}
