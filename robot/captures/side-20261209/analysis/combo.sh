#!/bin/bash
# combo.sh KP TAU S60 TAG [DELAY] [MU] [TQ]: replays fw bk sr sl tl in MuJoCo with these servo params (env W0, DAMP optional)
R=$(cd "$(dirname "$0")/../../../.." && pwd); H=$(cd "$(dirname "$0")" && pwd)
export TQ=${7:-1.96} KP=$1 TAU=$2 S60=$3 DELAY=${5:-0} MU=${6:-1.0}
mkdir -p "${OUT:-/tmp/simfw}/$4"; cd "${OUT:-/tmp/simfw}/$4"
for s in "fw 4 ahead=1" "bk 4 ahead=-1" "sr 4 ahead=0 aside=-1" "sl 4 ahead=0 aside=1" "tl 8 ahead=0 turn=1"; do set -- $s; n=$1; shift; sec=$1; shift
  $R/.venv/bin/python $H/simx.py $R/robot/walk_brain.py $R/gaits/omni3.npz $sec "$@" out=$n.json 2>&1 | grep model > $n.txt; done
python3 - <<'P'
import json,re,math
out=[]
for n,sec in [('fw',4),('bk',4),('sr',4),('sl',4),('tl',8)]:
    d=json.load(open(n+'.json')); b=d['gyro_bias'][2]; L=d['log']; yaw=sum(e[3][5]-b for e in L)*sec/len(L)
    x,y=map(float,re.search(r'ended at \(([-\d.]+), ([-\d.]+)\)',open(n+'.txt').read()).groups())
    out.append(f"{n} {math.hypot(x,y):.2f}m {yaw:.0f}°")
print(" | ".join(out))
P
