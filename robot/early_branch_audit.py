"""Exp425. Audit the original readings and moving forks without exposing geometry to the policy."""
import numpy as np

from robot import cause_report, early_routes, echo_clock, passage_audit, post_pair_report, return_body
from robot import return_scan, return_walk, route_menu, sector_audit, staged_audit, weak_audit
from spider import sonar_route, world2d


def available(trace, tick, seconds):
    if tick is None or tick >= seconds * return_body.HZ:
        return False
    rows = trace["decision"]
    i = np.searchsorted(rows[:, 0], tick)
    return i < len(rows) and rows[i, 0] == tick and np.isfinite(rows[i, 11]) and rows[i, -2] <= 0.


def differences(post, ticks, exposures, actual, absent, sensor):
    for i, j in zip(*np.nonzero(np.abs(actual - absent) >= .01), strict=True):
        yield dict(post=post, tick=ticks[i], exposure=exposures[i], sensor=sensor, channel=j,
                   delivered=actual[i, j], omitted=absent[i, j])


def influence(row, trace, delays, draw, seconds, frames):
    """Remove a post from ranges, not mat detection, motion, exposure, noise or any other mask."""
    seed, layout = int(row["seed"]), row["layout"]
    start, posts, mask, _ = draw(seed, layout)
    stream = layout.split("-")[-1]
    obs, signal = trace["decision"], trace["signal"]
    ticks = obs[:, 0].astype(int)
    exposures = ticks - delays[:len(ticks)]
    polls = np.arange(len(signal)) * echo_clock.EVERY
    wall_noise, usable, noise = passage_audit.clocks(seed, seconds)
    for j in range(len(posts)):
        name = f"leg{j}"
        raw, _, _ = weak_audit.forecast(trace["q"][polls], start, posts[:j] + posts[j + 1:], "both")
        valid = usable[:len(raw)] & (raw < world2d.SONAR_MAX)
        echo = np.where(valid, np.clip(raw + noise[:len(raw)], .02, world2d.SONAR_MAX), world2d.SONAR_MAX)
        yield from differences(name, polls, polls, signal[:, 3:4], echo[:, None], "sonar")
        if len(ticks):
            native = passage_audit.camera(row, trace, exposures, wall_noise, draw, j)
            walls = sector_audit.expected(native, stream, frames)
            if mask[j]:
                np.testing.assert_allclose(walls, obs[:, 4:11], atol=1e-12, rtol=0.)
            yield from differences(name, ticks, exposures, obs[:, 4:11], walls, "sector")


def check_influence(directory, room, key, trace, events):
    """Verify the offline intersections with the simulator's own rays at recorded poses."""
    from robot import centre_error, flank_trial as gate, omit_trial, post_visibility, transport_trial
    from robot import view_persistence, weak_post

    seed = key[2]
    delays, _ = transport_trial.clocks(transport_trial.ages(directory), seed, "mid", seconds=gate.SECONDS)
    usable, noise = return_scan.clock(seed, gate.SECONDS)
    values = {}
    for j in range(4):
        scene = gate.scene(key, directory=directory, sample=post_visibility.ROOMS[room])
        scene.camera_delay = delays
        scene.mat_camera = view_persistence.Detector(seed, "view")
        scene.mat_report = centre_error.Report(scene, None, model="nearby")
        scene.missed_posts = scene.missed_posts.copy()
        body = weak_post.Body(scene, gate.SECONDS)
        omit_trial.omit(scene, body, j)
        for i, sample in enumerate(trace["signal"]):
            tick = i * echo_clock.EVERY
            body.d.qpos[:] = trace["q"][tick]
            raw = body.echo()
            reading = world2d.SONAR_MAX
            if usable[i] and raw < reading:
                reading = np.clip(raw + noise[i], .02, reading)
            if abs(reading - sample[3]) >= .01:
                values[f"leg{j}", tick, "sonar", 0] = reading
        for i, d in enumerate(trace["decision"]):
            tick = int(d[0])
            walls, *_ = scene.capture(i, trace["q"][:tick + 1])
            for channel in np.flatnonzero(abs(walls[0] - d[4:11]) >= .01):
                values[f"leg{j}", tick, "sector", channel] = walls[0, channel]
    for e in events:
        v = values.pop((e["post"], e["tick"], e["sensor"], e["channel"]))
        if abs(v - e["omitted"]) > 1e-10:
            raise ValueError("omitted range differs from simulation")
    if values:
        raise ValueError("missing post influence")


def replacement(ref, trace, arm, tick, goal):
    change = staged_audit.divergence(ref, trace)
    if change is not None and change < tick:
        raise ValueError("different movement before the fork")
    through = tick // return_body.HZ
    for name in ("detection", "error"):
        np.testing.assert_array_equal(ref[name][:through], trace[name][:through])
    reports, views, _ = post_pair_report.history(ref)
    scan, _ = cause_report.replay(reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                                  views[-1, 11:13], route_menu.Scan("residual", None))
    if scan.goal != goal or trace["decision"][through - 1, 0] != tick:
        raise ValueError("changed destination or missing decision")
    first, second = early_routes.PATHS[arm]
    actions = trace["action"]
    leg = 0 if first else 2
    for d in trace["decision"][through - 1:]:
        k = int(d[0])
        if k >= len(actions) or d[-2] > 0. or not np.isfinite(d[11]):
            continue
        yaw, echo = trace["signal"][k // echo_clock.EVERY, 2:4]
        aim = scan.destination(0, d[11:13], yaw)
        expected, leg = sonar_route.follow(aim, scan.axis[0] - yaw, scan.distance[0], first, leg, return_walk.SPEEDS,
                                           second_fraction=second / first if first else 0.)
        command = np.array(expected)
        sonar_route.brake(command, actions[k - 1, :3], echo)
        if not np.all(actions[k:k + return_body.HZ, :3] == command):
            raise ValueError(f"incorrect continuation: {arm} at {k}")
    return change
