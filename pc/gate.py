"""The machine's thread and memory budgets, which pc/job.sh waits on before its run starts (issue #47). The queue's
slots (pueue parallel) bound how many runs go at once, not how many threads they take or how much memory they hold, so
they let a machine take more threads than it has cores (on 14.12 pc2's evolutions slowed tenfold beside 65 scores) and
more memory than it has (on 12.12 nine scores of 12 to 27 GB each ran the Mac out of it; pc2's 64 threads let 16
spider.deaths runs of 4 threads go at once, 4 to 6 GB each).

    python3 pc/gate.py wait PID [-t THREADS] [-m GB] [-p PRIORITY] -- ARGS
        pc/job.sh (PID its own, ARGS its run's): when it may go
    python3 pc/gate.py need [-t THREADS] [-m GB] -- ARGS
        pc/submit.sh: the threads and memory the run takes
    python3 pc/gate.py status
        pc/status.sh: threads busy, memory held, runs waiting
    python3 pc/gate.py guard PID [-m GB] -- ARGS
        pc/job.sh: kills its run (PID, with every process under it) once it holds more than its cap

The thread budget is the number in ~/.spider-threads if there is one, else the machine's physical cores (pc2 64, pc1 8,
the Mac 14); the memory budget, in GB, the number in ~/.spider-memory, else 3/4 of the machine's memory (pc2 94, pc1 23,
the Mac 27; the rest for the system and what else runs there). Busy are the threads of the runs let in, each until its
pc/job.sh ends, and those of every other python -m spider.* process (queued past pc/job.sh or started in a shell). A
run takes THREADS if given, else what its args say: its --threads (times its --processes), its --workers or its
module's default (DEFAULT). Held is the memory of the same runs and processes: what each holds now (resident, with every
process under it) or what it will at its peak if more, GB if given, else its module's (MEMORY). Runs are let in when
both their threads and their memory fit, those of a higher priority first and those of one in the order they came, so
small ones do not pass a big one and starve it; one bigger than a budget runs alone. A run's priority is PRIORITY if
given, else its pueue task's (pc/submit.sh -p, pc/priority.sh; 0 if none is found), so a probe queued urgently does not
wait at the gate behind the runs its queue's slots let start before it (on 21.12 a P2 probe would have waited an hour
on the Mac behind P1 deaths runs). A run is a file in ~/.spider-gate named by its pc/job.sh's pid (.wait, then .run),
changed under a lock; a file whose pc/job.sh has ended (killed with it) is dropped.

What a process holds is what the system would have to give back: on the Mac its footprint (top's MEM, the compressed
and swapped out too: on 27.12 two films of a 137-hour life held 70 GB each at 0.3 GB resident, and the Mac swapped
87 GB), elsewhere its resident memory and its swap. A run is capped (guard): above twice GB if given, else above twice
its module's peak or CAP of the memory budget, whichever is more, it is killed, and its output says so."""
import fcntl
import json
import os
import shutil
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
# The memory in GB a module's run holds at its peak when it does not say (-m), for the big ones; the others count by
# what they hold. Measured on 21.12: spider.deaths' 64 episodes of 6 hours in a flat 5 GB 20 min in (pc2), still
# growing; spider.distil's 8 rounds 2 GB in round 1 and 3 GB in round 4 on pc2, 6.4 GB in round 4 on the Mac. On 22.12
# eleven such deaths runs on pc2 peaked at 2.8 to 5.4 GB (flat 5 the most, near its end), while 8 GB each kept a third
# of pc2's threads idle.
MEMORY = {"spider.deaths": 6, "spider.distil": 8}
# What each worker of a pool takes, threads and GB at its peak, for the modules whose workers are bigger than a thread:
# spider.body3d --arenas' 6-hour episodes on six legs took 1.7 cores each (MuJoCo and the flat side) and grew to 3.5 to
# 4.3 GB on pc2. On 26.12 exp239's 16 runs of 8 such workers were let in at 0 GB (a pool holds nothing as it starts):
# 256 GB on pc2's 125 thrashed for 9 hours and killed workers, which hangs a pool.
# spider.body3d teacher --arenas' workers run a 2-hour life each, one core and 0.5 GB at its peak (score's light record;
# exp465 on 1.01, the full record held 4 GB).
WORKER = {"spider.body3d": (2, 4.5), "spider.body3d teacher": (1, 1.0)}
# The machine's memory the runs may hold when ~/.spider-memory does not say.
SHARE = 0.75
# A run's cap when neither GB nor its module's peak says more: this share of the memory budget (the Mac 20 GB).
CAP = 0.75
# Seconds between the guard's looks.
GUARD = float(os.environ.get("SPIDER_GUARD_POLL", 15))
# Where pueue is when it is not on the PATH (a pueue task's may lack it): the PCs', the Mac's.
PUEUE = (Path.home() / ".local/bin/pueue", Path("/opt/homebrew/bin/pueue"))


def pool(command):
    """The command's key in WORKER: its module, or its module and subcommand if WORKER has them."""
    return " ".join(command[:2]) if " ".join(command[:2]) in WORKER else command[0]


def workers(command):
    """The workers of a pool command whose module is in WORKER (spider.body3d only under --arenas), else 0."""
    if command[0] not in WORKER or (command[0] == "spider.body3d" and "--arenas" not in command):
        return 0
    for i, arg in enumerate(command):
        name, eq, value = arg.partition("=")
        value = value if eq else command[i + 1] if i + 1 < len(command) else ""
        if name == "--workers" and value.isdigit():
            return int(value)
    return DEFAULT.get(command[0], 1)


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


def room():
    """The memory in GB the machine's runs may hold at once: ~/.spider-memory, else SHARE of the machine's."""
    own = Path.home() / ".spider-memory"
    if own.exists():
        return float(own.read_text())
    if sys.platform == "darwin":
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    else:
        total = 1024 * next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                            if line.startswith("MemTotal:"))
    return SHARE * total / 2 ** 30


def job(args):
    """The command pc/job.sh runs for its args: without the leading KEY=VALUE ones, spider.evolve --gpu unless they name
    a module."""
    while args and "=" in args[0]:
        args = args[1:]
    return args if args and args[0].startswith("spider.") else ["spider.evolve", "--gpu", *args]


def profiled(command):
    """The module spider.profile runs (its args after OUT.prof), else the command itself."""
    return command[2:] if command[0] == "spider.profile" and len(command) > 2 else command


def need(command):
    """The threads a command (a module and its args) takes, 0 for every core."""
    command = profiled(command)
    flags = {}
    for i, arg in enumerate(command):
        name, eq, value = arg.partition("=")
        value = value if eq else command[i + 1] if i + 1 < len(command) else ""
        if name in ("--threads", "--workers", "--processes") and value.isdigit():
            flags[name] = int(value)
    if command[0] == "spider.evolve" and "--gpu" in command:
        return 1
    if workers(command):
        return workers(command) * WORKER[pool(command)][0]
    threads = flags.get("--threads") or flags.get("--workers")
    if threads is None:
        threads = DEFAULT.get(" ".join(command[:2]), DEFAULT.get(command[0], 1))
    return threads * flags.get("--processes", 1)


def peak(command):
    """The memory in GB a command (a module and its args) holds at its peak, 0 for not known."""
    command = profiled(command)
    if workers(command):
        return workers(command) * WORKER[pool(command)][1]
    return MEMORY.get(" ".join(command[:2]), MEMORY.get(command[0], 0))


def processes():
    """Every process: its pid -> (its parent's pid, its start, its args, its resident memory in GB)."""
    out = subprocess.run(["ps", "-A", "-ww", "-o", "pid=,ppid=,rss=,lstart=,args="], capture_output=True, text=True,
                         check=True, env=dict(os.environ, LC_ALL="C")).stdout
    table = {}
    for line in out.splitlines():
        fields = line.split(None, 8)
        if len(fields) == 9 and fields[2].isdigit():
            table[int(fields[0])] = int(fields[1]), " ".join(fields[3:8]), fields[8].split(), int(fields[2]) / 2 ** 20
    for pid, gb in footprints().items():
        if pid in table:
            table[pid] = (*table[pid][:3], max(table[pid][3], gb))
    return table


def footprints():
    """pid -> GB each process holds beyond its resident memory as ps sees it: on the Mac its footprint (top's MEM,
    compressed and swapped out included), elsewhere its resident memory and its swap."""
    found = {}
    if sys.platform == "darwin":
        out = subprocess.run(["top", "-l", "1", "-stats", "pid,mem"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0].isdigit():
                found[int(fields[0])] = size(fields[1])
        return found
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            kb = {k: int(v.split()[0]) for k, _, v in (line.partition(":") for line in status.read_text().splitlines())
                  if k in ("VmRSS", "VmSwap")}
        except (OSError, ValueError, IndexError):
            continue
        found[int(status.parent.name)] = sum(kb.values()) / 2 ** 20
    return found


def size(text):
    """top's 1296K, 70G, 1354M+ in GB."""
    text = text.rstrip("+-")
    scale = {"B": 2 ** -30, "K": 2 ** -20, "M": 2 ** -10, "G": 1, "T": 2 ** 10}
    try:
        return float(text[:-1]) * scale[text[-1]] if text[-1] in scale else float(text) * 2 ** -30
    except (ValueError, IndexError):
        return 0.0


def cap(command, memory=None):
    """The GB a run may hold before the guard kills it: twice GB if given, else twice its module's peak or CAP of the
    memory budget, whichever is more."""
    if memory:
        return 2 * memory
    return max(2 * peak(command), CAP * room())


def guard(pid, args, memory=None):
    """Watches the run pid (pc/job.sh's, with every process under it) till it ends; above its cap kills it."""
    limit = cap(job(args), memory)
    while True:
        table = processes()
        if pid not in table:
            return
        holds = held(table, pid)
        if holds > limit:
            print(f"=== guard: killed, it held {holds:.1f} GB, above its cap of {limit:.1f} GB (pc/gate.py)", flush=True)
            tree, todo = [], [pid]
            while todo:
                one = todo.pop()
                tree.append(one)
                todo.extend(child for child, (parent, *_) in table.items() if parent == one and child != one)
            for sig in (15, 9):
                for one in reversed(tree):
                    try:
                        os.kill(one, sig)
                    except OSError:
                        pass
                time.sleep(10)
            return
        time.sleep(GUARD)


def held(table, pid):
    """The resident memory in GB of a process and every process under it."""
    below = {}
    for child, (parent, *_) in table.items():
        if child != parent:
            below.setdefault(parent, []).append(child)
    total, todo, seen = 0.0, [pid], set()
    while todo:
        one = todo.pop()
        if one in table and one not in seen:
            seen.add(one)
            total += table[one][3]
            todo.extend(below.get(one, ()))
    return total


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
    """The threads and memory (GB) of the python -m spider.* processes not under the runs the gate knows (known: their
    pids), each's threads read from its args, its memory what it holds or its module's peak if more, but one under
    another counted in it (a pool's workers); whole: every core's."""
    threads, memory = 0, 0.0
    for pid, (_, _, args, _) in table.items():
        command = spider(args)
        if command is None:
            continue
        above = ancestors(table, pid)
        if known.intersection(above) or any(spider(table[p][2]) for p in above if p in table):
            continue
        if not UNDER or UNDER in above:
            threads += 0 if command[0] in IDLE else need(command) or whole
            memory += max(peak(command), held(table, pid))
    return threads, memory


def runs(table, clean=False):
    """The runs the gate knows, in the order it lets them in: their records, with their pid and kind (wait or run). Those
    whose pc/job.sh has ended (its pid gone or another process's) are left out, with clean their files removed."""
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
    return sorted(found, key=turn)


def turn(record):
    """A run's place in the gate's order: the higher its priority (0 in a record from before there were any) the sooner,
    then the sooner it came."""
    return -record.get("priority", 0), record["ticket"], record["pid"]


def look(clean=False):
    """The processes, the thread budget, the runs the gate knows, the threads busy and the memory held (GB) by those
    let in and the processes outside, the threads outside and the memory budget (GB)."""
    table, whole = processes(), budget()
    known = runs(table, clean)
    let_in = [r for r in known if r["kind"] == "run"]
    threads, memory = outside(table, {r["pid"] for r in known}, whole)
    busy = threads + sum(r["threads"] or whole for r in let_in)
    holds = memory + sum(max(r.get("memory", 0), held(table, r["pid"])) for r in let_in)
    return table, whole, known, busy, holds, threads, room()


def save(path, record):
    """Writes a run's file whole (pc/status.sh reads them without the lock)."""
    part = path.with_suffix(".part")
    part.write_text(json.dumps(record))
    part.replace(path)


def priority(args):
    """The priority of the pueue task (still running) whose command is pc/job.sh's with args, 0 if none is found."""
    pueue = shutil.which("pueue") or next((str(path) for path in PUEUE if path.exists()), None)
    if pueue is None:
        return 0
    try:
        out = subprocess.run([pueue, "status", "--json"], capture_output=True, text=True, timeout=60).stdout
        return task_priority(json.loads(out)["tasks"].values(), args)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return 0


def task_priority(tasks, args):
    """The priority of the running task among tasks (pueue status --json's) whose command ends with args, 0 for none."""
    tail = " " + " ".join(args)
    return max((task.get("priority", 0) for task in tasks
                if isinstance(task["status"], dict) and "Running" in task["status"]
                and (task.get("original_command") or task.get("command", "")).endswith(tail)), default=0)


def wait(pid, args, threads, memory=None, rank=None):
    """Returns when the run of pc/job.sh pid (its args) may start: the runs before it in the gate's order let in and its
    threads and memory (GB) fitting. rank is its priority, its pueue task's if None."""
    GATE.mkdir(exist_ok=True)
    mine = GATE / f"{pid}.wait"
    record = {"ticket": time.time_ns(), "threads": threads or need(job(args)),
              "memory": peak(job(args)) if memory is None else memory,
              "priority": priority(args) if rank is None else rank, "args": " ".join(args)}
    said, since = False, time.time()
    while True:
        with open(GATE / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if "start" not in record:
                record["start"] = processes().get(pid, (None, None))[1]
                save(mine, record)
            table, whole, known, busy, holds, _, memory = look(clean=True)
            if pid not in [r["pid"] for r in known]:
                sys.exit(f"gate: pc/job.sh {pid} has ended")
            ahead = [r for r in known if r["kind"] == "wait" and turn(r) < turn(dict(record, pid=pid))]
            takes = record["threads"] or whole
            if not ahead and (busy == 0 or (busy + takes <= whole and holds + record["memory"] <= memory)):
                save(GATE / f"{pid}.run", record)
                mine.unlink()
                break
        if not said:
            before = counted(len(ahead), "run")
            at = f" at priority {record['priority']}" if record["priority"] else ""
            print(f"=== waiting{at} for {counted(takes, 'thread')} and {record['memory']:g} GB: {busy} of {whole}"
                  f" threads busy, {holds:.0f} of {memory:.0f} GB held, {before} ahead", flush=True)
            said = True
        time.sleep(POLL)
    if said:
        print(f"=== waited {(time.time() - since) / 60:.0f} min", flush=True)


def counted(number, thing):
    return f"{number} {thing}{'s' * (number != 1)}"


def status():
    """The line pc/status.sh prints (the threads busy, those outside the gate, the memory held, the runs waiting), the
    waiting runs."""
    _, whole, known, busy, holds, others, memory = look()
    waiting = [r for r in known if r["kind"] == "wait"]
    line = (f"threads: {busy} of {whole} busy ({others} outside the gate), memory: {holds:.0f} of {memory:.0f} GB held,"
            f" {counted(len(waiting), 'run')} waiting")
    return line + (f" for {sum(r['threads'] or whole for r in waiting)}" if waiting else ""), waiting


def main(argv):
    action, rest = (argv[0], argv[1:]) if argv else ("", [])
    if action == "status":
        print(status()[0])
        return
    if action not in ("wait", "need", "guard"):
        sys.exit(__doc__)
    pid = int(rest.pop(0)) if action in ("wait", "guard") else None
    threads = memory = rank = None
    while rest[:1] in (["-t"], ["-m"], ["-p"]):
        if rest[0] == "-t":
            threads = int(rest[1])
        elif rest[0] == "-m":
            memory = float(rest[1])
        else:
            rank = int(rest[1])
        rest = rest[2:]
    if rest[:1] == ["--"]:
        rest = rest[1:]
    if action == "wait":
        wait(pid, rest, threads, memory, rank)
    elif action == "guard":
        guard(pid, rest, memory)
    else:
        threads = threads or need(job(rest))
        memory = peak(job(rest)) if memory is None else memory
        print((counted(threads, "thread") if threads else "every core") + (f", {memory:g} GB" if memory else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
