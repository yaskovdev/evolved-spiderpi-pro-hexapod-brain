"""pc/gate.py, the thread budget the runs wait on: python -m pytest tests/test_gate.py (seconds). Each test is a machine
of 3 threads with a home of its own, and sees only its own processes, not the machine's runs (SPIDER_GATE_UNDER)."""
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
])
def test_threads_are_read_from_the_args(args, threads):
    assert gate.need(gate.job(args)) == threads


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


def run(start, threads):
    """A pc/job.sh: waits at the gate, then holds its threads."""
    return start(f'"{sys.executable}" pc/gate.py wait $$ -t {threads} -- spider.planner2d evolve && sleep 600')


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


def test_spider_processes_run_past_the_gate_count(machine):
    start, gate_dir = machine
    # As pueue starts a task: a shell around python -m spider.*, counted once.
    other = start(f'"{sys.executable}" -c "import time; time.sleep(600)" -m spider.planner2d score x --threads 2; true')
    until(lambda: any(parent == other.pid and gate.spider(args) for parent, _, args in gate.processes().values()))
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
    until(lambda: any(parent == other.pid and gate.spider(args) for parent, _, args in gate.processes().values()))
    big = run(start, 3)
    until(lambda: (gate_dir / f"{big.pid}.run").exists())
