"""pc/pupil.sh's dry run: python -m pytest tests/test_pupil_sh.py (a second)."""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def dry(**env):
    done = subprocess.run(["bash", "pc/pupil.sh", "pc2", "", "MIFOD5KG35B50L05Z60U4Pnc38e20"], cwd=ROOT,
                          capture_output=True, text=True, env={**os.environ, "DRY": "1", "EXP": "exp9", "FLATS": "1",
                                                               "TEACHER_HOST": "pc1", **env})
    assert done.returncode == 0, done.stderr
    return [line for line in done.stderr.splitlines() if line.startswith("pc/submit.sh")]


def test_world_tags_set_the_world_for_every_task_but_the_graft_and_end_every_name():
    world = ["SPIDER_MATS=1", "SPIDER_MATS_DARK=1", "SPIDER_POSE_FIX=4", "SPIDER_POSE_Q=0.01,0.00001,0.02",
             "SPIDER_ODOMETRY=0,0.02,0"]
    tasks = dry(WORLD_TAGS="mdg0.02f4h0.01w0.00001b0.02")
    plain = dry()
    assert len(tasks) == len(plain) == 6  # distil, graft, two fits, the pupil's deaths, the teacher's
    for task, before in zip(tasks, plain):
        words = task.split()
        label = words[words.index("-l") + 1]
        assert label.endswith("-mdg0.02f4h0.01w0.00001b0.02") or label.endswith("-mdg0.02f4h0.01w0.00001b0.02-r1") \
            or label.endswith("-mdg0.02f4h0.01w0.00001b0.02-r0")
        graft = "spider.graft_memory" in words
        assert all((w in words) != graft for w in world)
        # Without WORLD_TAGS only the judge's settings (pc/teacher_flags.sh's JUDGE) are set, and not in the graft.
        judge = {"SPIDER_BATTERY", "SPIDER_MAT_COVER", "SPIDER_LYING", "SPIDER_STOCK_UNSEEN",
                 "SPIDER_SENSORS_ONLY", "SPIDER_VOLTAGE_NOISE"}
        assert not any(w.startswith("SPIDER_") and w.split("=")[0] not in {"SPIDER_FLAT"} | judge
                       for w in before.split())
        assert all((any(w.startswith(j + "=") for w in words)) != graft for j in judge)
