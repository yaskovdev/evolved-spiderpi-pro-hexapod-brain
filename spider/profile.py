"""A spider module's run under cProfile, to find where a tool spends its time before speeding it up:

    python -m spider.profile OUT.prof spider.MODULE ARGS...

It runs the module as python -m would, writes its stats to OUT.prof (pstats) and prints the functions with the most
time of their own and with what they call. Queued by pc/submit.sh as any run (pc/gate.py counts the module's threads
and memory). Only the main thread is timed: numba's parallel loops count to the function that runs them."""
import cProfile
import pstats
import runpy
import sys

TOP = 30


def main():
    out, module, *args = sys.argv[1:]
    sys.argv = [module, *args]
    profile = cProfile.Profile()
    try:
        profile.runcall(runpy.run_module, module, run_name="__main__", alter_sys=True)
    finally:
        profile.dump_stats(out)
        for key in ("tottime", "cumulative"):
            pstats.Stats(out).sort_stats(key).print_stats(TOP)


if __name__ == "__main__":
    main()
