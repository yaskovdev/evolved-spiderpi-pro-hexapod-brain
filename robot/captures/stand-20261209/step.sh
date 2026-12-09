#!/bin/bash
# step.sh NAME REC SCRIPT ARGS...  (REC=1 films with the overhead camera)
name=$1; rec=$2; shift 2
S=${SESSION:-stand-20261209}
R=pi@192.168.1.161
cd /tmp/rs
if [ "$rec" = 1 ]; then
  ./rec "/tmp/rs/$name.mov" 600 >> rec.log &
  fp=$!; echo "rec_start $name $(date +%s.%N 2>/dev/null || python3 -c 'import time;print(time.time())')" >> times.txt
  sleep 4
fi
echo "step_start $name $(python3 -c 'import time;print(time.time())')" >> times.txt
ssh -o BatchMode=yes $R "mkdir -p ~/brain/sessions/$S && cd ~/brain/sessions/$S && echo '== $name '\$(date +%s.%N) >> session.log && PYTHONPATH=~/brain python3 -u ~/brain/$* 2>&1 | tee -a session.log"
echo "step_end $name $(python3 -c 'import time;print(time.time())')" >> times.txt
if [ "$rec" = 1 ]; then sleep 2; kill -INT $fp; wait $fp; fi
