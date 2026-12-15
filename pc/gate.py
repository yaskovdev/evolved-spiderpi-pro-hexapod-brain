"""The machine's thread budget, which pc/job.sh waits on before its run starts (issue #47). The queue's slots (pueue
parallel) bound how many runs go at once, not how many threads they take, so they let a machine take more threads than
it has cores: on 14.12 pc2's evolutions slowed tenfold beside 65 scores.

    python3 pc/gate.py wait PID [-t THREADS] -- ARGS   pc/job.sh (PID its own, ARGS its run's): returns when it may go
    python3 pc/gate.py need [-t THREADS] -- ARGS       pc/submit.sh: the threads the run takes
    python3 pc/gate.py status                          pc/status.sh: the threads busy and the runs waiting

The budget is the number in ~/.spider-threads if there is one, else the machine's physical cores (pc2 64, pc1 8, the
Mac 14). Busy are the threads of the runs let in, each until its pc/job.sh ends, and those of every other python -m
spider.* process (queued past pc/job.sh or started in a shell). A run takes THREADS if given, else what its args say:
its --threads (times its --processes), its --workers or its module's default (DEFAULT). Runs are let in in the order
they came, so small ones do not pass a big one and starve it; one bigger than the budget runs alone. A run is a file in
~/.spider-gate named by its pc/job.sh's pid (.wait, then .run), changed under a lock; a file whose pc/job.sh has ended
(killed with it) is dropped."""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

GATE = Path.home() / ".spider-gate"
# Seconds between a waiting run's looks.
POLL = float(os.environ.get("SPIDER_GATE_POLL", 5))
# Only the processes under this one count (the tests', so that the machine's own runs do not).
UNDER = int(os.environ.get("SPIDER_GATE_UNDER", 0))
# The threads a module takes when its args do not say: its --threads' or --workers' default, 0 for every core (numba's
# and torch's unless limited; counted as the whole budget).
DEFAULT = {"spider.planner2d evolve": 4, "spider.planner2d": 0, "spider.distil": 4, "spider.ppo": 4, "spider.evolve": 0,
           "spider.map_elites": 0, "spider.baseline": 0, "spider.forage_mj": 8, "spider.heldout": 8,
           "spider.body3d": 4, "spider.senses_used": 4}
# Modules that take no thread to speak of, not counted: population_mean --at waits hours for a generation.
IDLE = {"spider.population_mean"}


def budget():
    """The threads the machine's runs may take at once: ~/.spider-threads, else its physical cores."""
    own = Path.home() / ".spider-threads"
    if own.exists():
        return int(own.read_text())
    if sys.platform == "darwin":
        return int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True).stdout)
    cores, core = set(), {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if key == "processor":
            core = {}
        elif key in ("physical id", "core id"):
            core[key] = value.strip()
            if len(core) == 2:
                cores.add((core["physical id"], core["core id"]))
    return len(cores) or os.cpu_count()


def job(args):
    """The command pc/job.sh runs for its args: without the leading KEY=VALUE ones, spider.evolve --gpu unless they name
    a module."""
    while args and "=" in args[0]:
        args = args[1:]
    return args if args and args[0].startswith("spider.") else ["spider.evolve", "--gpu", *args]


def need(command):
    """The threads a command (a module and its args) takes, 0 for every core."""
    flags = {}
    for i, arg in enumerate(command):
        name, eq, value = arg.partition("=")
        value = value if eq else command[i + 1] if i + 1 < len(command) else ""
        if name in ("--threads", "--workers", "--processes") and value.isdigit():
            flags[name] = int(value)
    if command[0] == "spider.evolve" and "--gpu" in command:
        return 1
    threads = flags.get("--threads") or flags.get("--workers")
    if threads is None:
        threads = DEFAULT.get(" ".join(command[:2]), DEFAULT.get(command[0], 1))
    return threads * flags.get("--processes", 1)


def processes():
    """Every process: its pid -> (its parent's pid, its start, its args)."""
    out = subprocess.run(["ps", "-A", "-ww", "-o", "pid=,ppid=,lstart=,args="], capture_output=True, text=True,
                         check=True, env=dict(os.environ, LC_ALL="C")).stdout
    table = {}
    for line in out.splitlines():
        fields = line.split(None, 7)
        if len(fields) == 8:
            table[int(fields[0])] = int(fields[1]), " ".join(fields[2:7]), fields[7].split()
    return table


def spider(args):
    """A python -m spider.* process's module and args, else None (a shell around one too)."""
    if args and os.path.basename(args[0]).lower().startswith("python") and "-m" in args[:-1]:
        command = args[args.index("-m") + 1:]
        if command[0].startswith("spider."):
            return command
    return None


def ancestors(table, pid):
    above = []
    while pid in table and len(above) < len(table):
        pid = table[pid][0]
        above.append(pid)
    return above


def outside(table, known, whole):
    """The threads of the python -m spider.* processes not under the runs the gate knows (known: their pids), each read
    from its args, but one under another counted in it (a pool's workers); whole: every core's."""
    threads = 0
    for pid, (_, _, args) in table.items():
        command = spider(args)
        if command is None or command[0] in IDLE:
            continue
        above = ancestors(table, pid)
        if known.intersection(above) or any(spider(table[p][2]) for p in above if p in table):
            continue
        if not UNDER or UNDER in above:
            threads += need(command) or whole
    return threads


def runs(table, clean=False):
    """The runs the gate knows, the first come first: their records, with their pid and kind (wait or run). Those whose
    pc/job.sh has ended (its pid gone or another process's) are left out, with clean their files removed."""
    found = []
    for path in GATE.glob("*.*"):
        kind = path.suffix[1:]
        if kind not in ("wait", "run"):
            continue
        try:
            record = dict(json.loads(path.read_text()), pid=int(path.stem), kind=kind)
        except (OSError, ValueError):
            continue
        if record["pid"] in table and table[record["pid"]][1] == record["start"]:
            found.append(record)
        elif clean:
            path.unlink(missing_ok=True)
    return sorted(found, key=lambda r: (r["ticket"], r["pid"]))


def look(clean=False):
    """The processes, the budget, the runs the gate knows, the threads of those let in and of the processes outside."""
    table, whole = processes(), budget()
    known = runs(table, clean)
    let_in = sum(r["threads"] or whole for r in known if r["kind"] == "run")
    return table, whole, known, let_in, outside(table, {r["pid"] for r in known}, whole)


def save(path, record):
    """Writes a run's file whole (pc/status.sh reads them without the lock)."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(record))
    part.replace(path)


def wait(pid, args, threads):
    """Returns when the run of pc/job.sh pid (its args) may start: the runs before it let in and its threads fitting."""
    GATE.mkdir(exist_ok=True)
    mine = GATE / f"{pid}.wait"
    record = {"ticket": time.time_ns(), "threads": threads or need(job(args)), "args": " ".join(args)}
    said, since = False, time.time()
    while True:
        with open(GATE / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if "start" not in record:
                record["start"] = processes().get(pid, (None, None))[1]
                save(mine, record)
            table, whole, known, let_in, others = look(clean=True)
            if pid not in [r["pid"] for r in known]:
                sys.exit(f"gate: pc/job.sh {pid} has ended")
            ahead = [r for r in known if r["kind"] == "wait" and (r["ticket"], r["pid"]) < (record["ticket"], pid)]
            busy, takes = let_in + others, record["threads"] or whole
            if not ahead and (busy == 0 or busy + takes <= whole):
                save(GATE / f"{pid}.run", record)
                mine.unlink()
                break
        if not said:
            before = counted(len(ahead), "run")
            print(f"=== waiting for {counted(takes, 'thread')}: {busy} of {whole} busy, {before} ahead", flush=True)
            said = True
        time.sleep(POLL)
    if said:
        print(f"=== waited {(time.time() - since) / 60:.0f} min", flush=True)


def counted(number, thing):
    return f"{number} {thing}{'s' * (number != 1)}"


def status():
    """The line pc/status.sh prints (the threads busy, those outside the gate, the runs waiting), the waiting runs."""
    _, whole, known, let_in, others = look()
    waiting = [r for r in known if r["kind"] == "wait"]
    busy = let_in + others
    line = f"threads: {busy} of {whole} busy ({others} outside the gate), {counted(len(waiting), 'run')} waiting"
    return line + (f" for {sum(r['threads'] or whole for r in waiting)}" if waiting else ""), waiting


def main(argv):
    action, rest = (argv[0], argv[1:]) if argv else ("", [])
    if action == "status":
        print(status()[0])
        return
    if action not in ("wait", "need"):
        sys.exit(__doc__)
    pid = int(rest.pop(0)) if action == "wait" else None
    threads = None
    if rest[:1] == ["-t"]:
        threads, rest = int(rest[1]), rest[2:]
    if rest[:1] == ["--"]:
        rest = rest[1:]
    if action == "wait":
        wait(pid, rest, threads)
    else:
        threads = threads or need(job(rest))
        print(counted(threads, "thread") if threads else "every core")


if __name__ == "__main__":
    main(sys.argv[1:])
