"""pc/gate.py, the thread and memory budgets the runs wait on: python -m pytest tests/test_gate.py (seconds). Each test
is a machine of 3 threads with a home of its own, and sees only its own processes, not the machine's runs
(SPIDER_GATE_UNDER)."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import gate  # noqa: E402


@pytest.mark.parametrize("args, threads", [
    (["SPIDER_FLAT=worlds/flat.json", "spider.planner2d", "score", "oracle", "--threads", "2"], 2),
    (["spider.planner2d", "score", "oracle"], 0),
    (["spider.planner2d", "evolve", "--run", "runs/x"], 4),
    (["spider.distil", "--threads=2", "--processes", "3"], 6),
    (["--run", "runs/walk"], 1),
    (["spider.profile", "runs/x.prof", "spider.planner2d", "evolve", "--run", "runs/x"], 4),
])
def test_threads_are_read_from_the_args(args, threads):
    assert gate.need(gate.job(args)) == threads


def test_a_pool_of_six_legged_episodes_takes_each_worker_s_threads_and_memory():
    command = gate.job(["SPIDER_FLAT=worlds/flat.json", "spider.body3d", "brain.npz", "gaits/omni5.npz", "2000100",
                        "--arenas", "64", "--workers", "8"])
    assert (gate.need(command), gate.peak(command)) == (16, 36)
    assert (gate.need(command[:4]), gate.peak(command[:4])) == (4, 0)
    teacher = gate.job(["spider.body3d", "teacher", "--each", "x.tsv", "--arenas", "64", "--workers", "8", "brain.npz",
                        "2000100", "-", "--threads", "1"])
    assert (gate.need(teacher), gate.peak(teacher)) == (8, 8)


def test_a_profiled_run_holds_its_module_s_peak():
    assert gate.peak(gate.job(["spider.profile", "runs/x.prof", "spider.deaths", "runs/x"])) == \
        gate.MEMORY["spider.deaths"]


@pytest.fixture
def machine(tmp_path):
    """Starts bash scripts on the machine (killed at the end); gives that and the gate's directory."""
    (tmp_path / ".spider-threads").write_text("3")
    env = dict(os.environ, HOME=str(tmp_path), SPIDER_GATE_POLL="0.05", SPIDER_GATE_UNDER=str(os.getpid()))
    started = []

    def start(script):
        started.append(subprocess.Popen(["bash", "-c", script], cwd=ROOT, env=env, start_new_session=True))
        return started[-1]

    yield start, tmp_path / ".spider-gate"
    for process in started:
        stop(process)


def stop(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run(start, threads, memory=None, then="sleep 600", priority=0):
    """A pc/job.sh: waits at the gate, then holds its threads (and memory, GB at its peak) while it does then."""
    peak = "" if memory is None else f" -m {memory}"
    return start(f'"{sys.executable}" pc/gate.py wait $$ -t {threads}{peak} -p {priority} -- spider.planner2d evolve'
                 f' && {then}')


def until(condition, seconds=10.0):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.02)


def test_runs_are_let_in_as_they_came_while_their_threads_fit(machine):
    start, gate_dir = machine
    first = run(start, 2)
    until(lambda: (gate_dir / f"{first.pid}.run").exists())
    big = run(start, 2)
    until(lambda: (gate_dir / f"{big.pid}.wait").exists())
    small = run(start, 1)
    until(lambda: (gate_dir / f"{small.pid}.wait").exists())
    time.sleep(0.5)
    assert not (gate_dir / f"{big.pid}.run").exists()
    assert not (gate_dir / f"{small.pid}.run").exists(), "it would fit, but the big run came first"
    stop(first)
    until(lambda: (gate_dir / f"{big.pid}.run").exists() and (gate_dir / f"{small.pid}.run").exists())


def test_a_run_of_a_higher_priority_is_let_in_before_those_that_came_before_it(machine):
    start, gate_dir = machine
    first = run(start, 3)
    until(lambda: (gate_dir / f"{first.pid}.run").exists())
    low = run(start, 2, priority=1)
    until(lambda: (gate_dir / f"{low.pid}.wait").exists())
    high = run(start, 2, priority=2)
    until(lambda: (gate_dir / f"{high.pid}.wait").exists())
    stop(first)
    until(lambda: (gate_dir / f"{high.pid}.run").exists())
    time.sleep(0.5)
    assert not (gate_dir / f"{low.pid}.run").exists(), "it came first, but at a lower priority"


def test_a_runs_priority_is_its_running_pueue_tasks():
    args = ["SPIDER_FLAT=worlds/flat.json", "spider.deaths", "runs/x", "--threads", "4"]
    tasks = [{"status": {"Running": {}}, "priority": 2, "command": "bash pc/job.sh -t 4 -o x.txt " + " ".join(args)},
             {"status": "Queued", "priority": 5, "command": "bash pc/job.sh " + " ".join(args)},
             {"status": {"Running": {}}, "priority": 3, "command": "bash pc/job.sh spider.deaths runs/ex --threads 4"}]
    assert gate.task_priority(tasks, args) == 2
    assert gate.task_priority(tasks, ["spider.deaths", "runs/y"]) == 0


def test_spider_processes_run_past_the_gate_count(machine):
    start, gate_dir = machine
    # As pueue starts a task: a shell around python -m spider.*, counted once.
    other = start(f'"{sys.executable}" -c "import time; time.sleep(600)" -m spider.planner2d score x --threads 2; true')
    until(lambda: any(parent == other.pid and gate.spider(args) for parent, _, args, _ in gate.processes().values()))
    small = run(start, 1)
    until(lambda: (gate_dir / f"{small.pid}.run").exists())
    big = run(start, 2)
    until(lambda: (gate_dir / f"{big.pid}.wait").exists())
    time.sleep(0.5)
    assert not (gate_dir / f"{big.pid}.run").exists()
    stop(other)
    until(lambda: (gate_dir / f"{big.pid}.run").exists())


def test_idle_spider_processes_take_no_threads(machine):
    start, gate_dir = machine
    # population_mean --at waits hours for a generation: once it held a thread and kept a score out.
    other = start(f'"{sys.executable}" -c "import time; time.sleep(600)" -m spider.population_mean run out --at 9; true')
    until(lambda: any(parent == other.pid and gate.spider(args) for parent, _, args, _ in gate.processes().values()))
    big = run(start, 3)
    until(lambda: (gate_dir / f"{big.pid}.run").exists())


def test_runs_wait_for_memory_as_for_threads(machine):
    start, gate_dir = machine
    (gate_dir.parent / ".spider-memory").write_text("10")
    first = run(start, 1, memory=6)
    until(lambda: (gate_dir / f"{first.pid}.run").exists())
    second = run(start, 1, memory=6)
    until(lambda: (gate_dir / f"{second.pid}.wait").exists())
    time.sleep(0.5)
    assert not (gate_dir / f"{second.pid}.run").exists(), "its thread fits, but not its memory"
    stop(first)
    until(lambda: (gate_dir / f"{second.pid}.run").exists())


def test_a_run_holding_more_than_its_peak_counts_what_it_holds(machine):
    start, gate_dir = machine
    (gate_dir.parent / ".spider-memory").write_text("0.5")
    holder = f'"{sys.executable}" -c "import time; x = b\'x\' * 400_000_000; time.sleep(600)"'
    first = run(start, 1, memory=0.1, then=holder)
    until(lambda: gate.held(gate.processes(), first.pid) > 0.35)
    second = run(start, 1, memory=0.2)
    until(lambda: (gate_dir / f"{second.pid}.wait").exists())
    time.sleep(0.5)
    assert not (gate_dir / f"{second.pid}.run").exists(), "0.1 GB said, but it holds 0.37"
    stop(first)
    until(lambda: (gate_dir / f"{second.pid}.run").exists())


def test_the_guard_kills_a_run_above_its_cap(tmp_path):
    # On 27.12 two films of a week-long life grew to 70 GB each on the Mac: a run above twice its GB is killed, and
    # says so.
    env = dict(os.environ, HOME=str(tmp_path), SPIDER_GUARD_POLL="0.1")
    hog = subprocess.Popen([sys.executable, "-c", "import time; a = bytearray(300 * 2 ** 20); a[::4096] = b'x' * "
                            "len(a[::4096]); time.sleep(60)"], start_new_session=True)
    try:
        time.sleep(1)
        out = subprocess.run([sys.executable, "pc/gate.py", "guard", str(hog.pid), "-m", "0.05", "--", "spider.x"],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=60).stdout
        assert hog.wait(timeout=30) != 0
        assert "guard: killed" in out
    finally:
        stop(hog)
