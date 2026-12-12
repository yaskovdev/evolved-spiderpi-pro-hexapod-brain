@echo off
rem Starts (or continues) the runs of args.txt, one per line; stop.cmd stops them. "start.cmd 2": those of args2.txt,
rem while those of args.txt still run.
if "%1"=="2" (schtasks /run /tn spider-evolve-2) else (schtasks /run /tn spider-evolve)
