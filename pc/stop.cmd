@echo off
rem Stops all the runs; start.cmd continues them from their last generation.
wsl -d Ubuntu-22.04 -- bash -c "kill -TERM -- -$(cat ~/spider-evolve.pid)"
schtasks /end /tn spider-evolve
