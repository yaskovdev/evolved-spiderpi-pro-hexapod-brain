@echo off
rem Starts (or continues) the runs of args.txt, one per line; stop.cmd stops them.
schtasks /run /tn spider-evolve
