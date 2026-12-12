@echo off
rem Stops all the runs; start.cmd continues them from their last generation.
wsl -d Ubuntu-22.04 -- bash -c "kill -TERM -- -$(cat ~/spider-evolve.pid); [ -f ~/spider-evolve-args2.pid ] && kill -TERM -- -$(cat ~/spider-evolve-args2.pid)"
schtasks /end /tn spider-evolve
schtasks /end /tn spider-evolve-2
