#!/bin/bash
# Runs gyro_session.py's part C on the robot (Hiwonder service stopped) with the overhead camera filming each part
# apart (robot/overhead_rec.swift built to /tmp/rec), and between parts a still frame checks that the tag on the robot's
# back is seen inside the floor the camera covers; when it is not, it waits for a file named ok in DIR (someone puts
# the robot back in the middle, then touches it) before touching go on the robot.
#   bash robot/overhead_parts.sh DIR PLAN [still=60] [laps=2] [box=X0,Y0,X1,Y1] [cut=X,Y]
# DIR gets part-N.mov with part-N.start (the film's first frame, Unix s), pause-N.jpg and the session's npz and log.
# box: the tag's centre must lie inside it (pixels of the 1920x1440 frame); cut: nor beyond both (the tripod's corner).
# e.g. bash robot/overhead_parts.sh runs/overhead2 F30,S30,Z30,L1,R1,F30,S30,Z30,L1,R1 box=300,250,1350,1200 cut=1350,650
set -e
ROBOT=${ROBOT:-pi@192.168.1.161}
dir=$1 plan=$2; shift 2
still=60 laps=2 box=300,250,1350,1200 cut=1350,650
for a in "$@"; do declare "${a%%=*}=${a#*=}"; done
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$dir"
parts=$(($(tr -cd , <<<"$plan" | wc -c) + 1))
log=brain/overhead.log
rec() {  # rec N: films part N until stopped
  /tmp/rec "$dir/part-$1.mov" 3600 iPhone >"$dir/part-$1.rec" 2>&1 &
  echo $! >"$dir/rec.pid"
  until grep -q '^start' "$dir/part-$1.rec"; do
    kill -0 "$(cat "$dir/rec.pid")" 2>/dev/null || { cat "$dir/part-$1.rec"; exit 1; }
    sleep 0.5
  done
  awk '/^start/ {print $2}' "$dir/part-$1.rec" >"$dir/part-$1.start"
}
stop() { kill -INT "$(cat "$dir/rec.pid")"; while kill -0 "$(cat "$dir/rec.pid")" 2>/dev/null; do sleep 0.3; done; }
dones() { ssh "$ROBOT" "grep -c 'touch go' $log || true"; }
inside() {  # inside N: the still frame's tag within box and not in cut's corner
  for _ in 1 2 3; do /tmp/rec "$dir/pause-$1.jpg" 0 iPhone | grep -q saved && break; done
  "$here/.venv/bin/python" - "$dir/pause-$1.jpg" "$box" "$cut" <<'E'
import sys, cv2
im = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
x0, y0, x1, y1 = map(float, sys.argv[2].split(","))
cx, cy = map(float, sys.argv[3].split(","))
d = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
corners, ids, _ = d.detectMarkers(im)
seen = [c[0].mean(axis=0) for c, i in zip(corners, [] if ids is None else ids.ravel()) if i == 1]
if not seen:
    print("the tag is not seen"); sys.exit(1)
x, y = seen[0]
print(f"the tag at {x:.0f},{y:.0f}")
sys.exit(0 if x0 < x < x1 and y0 < y < y1 and not (x > cx and y > cy) else 1)
E
}
ssh "$ROBOT" "cd brain && rm -f go && nohup python3 gyro_session.py gaits/omni5.npz part=C still=$still laps=$laps \
  plan=$plan out=overhead.npz > overhead.log 2>&1 &"
rec 0
for ((n = 1; n <= parts; n++)); do
  until [ "$(dones)" -ge $n ]; do sleep 1; done
  stop
  echo "$(date +%T) $(ssh "$ROBOT" "grep 'touch go' $log | tail -1 | cut -d';' -f1")"
  sleep 2
  if ! inside $n; then
    echo "$(date +%T) put the robot back in the middle, then: touch $dir/ok"
    until [ -e "$dir/ok" ]; do sleep 1; done
    rm "$dir/ok"
  fi
  [ $n -lt $parts ] && rec $n
  ssh "$ROBOT" "touch brain/go"
done
sleep 15
scp -q "$ROBOT:brain/overhead.npz" "$ROBOT:$log" "$dir/"
echo "$(date +%T) done"
