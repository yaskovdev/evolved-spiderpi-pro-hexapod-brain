"""Exp349. Recreate sonar sites independently and check both motions through departure."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot import leg_trial, mirror_trial as trial


def clearances(samples, target, goal, bend, fraction):
    from robot import return_scan
    from spider import world2d

    valid = samples[(samples[:, 3] > 0.) & (samples[:, 3] < world2d.SONAR_MAX)]
    x, y, yaw, _ = samples[-1]
    centre = yaw + np.angle(complex(*target))
    origin = (valid[:, 0] - x + 1j * (valid[:, 1] - y)) * np.exp(-1j * centre)
    direction = np.exp(1j * (valid[:, 2] - centre))
    angles = np.exp(1j * np.radians([-16., -8., 0., 8., 16.]))
    sites = (origin + world2d.SONAR_X * direction)[:, None] + (valid[:, 3] * direction)[:, None] * angles
    end = np.linalg.norm(target) + (complex(*return_scan.GOALS[goal - 1]) if goal else 0j)
    result = np.full((2, len(angles)), .36)
    for side in range(2):
        # Hold the path in its own axes, reflect the sites instead of the path.
        points = (sites.conj() if side else sites) * np.exp(-1j * np.angle(end))
        route = [0j, .25 * abs(end) + 1j * bend, .75 * abs(end) + 1j * fraction * bend, abs(end)]
        for a, b in zip(route, route[1:]):
            t = ((points - a) / (b - a)).real.clip(0., 1.)
            result[side] = np.minimum(result[side], np.min(abs(points - a - t * (b - a)), axis=0, initial=.36))
    return result


def verify(job):
    directory, prior, out, key, ref, row, history = job
    leg_trial.controller(directory)
    from robot import centre_audit, leg_report, passage_audit, persistence_report, post_pair_report
    from robot import return_scan, search_report, speed_loop_trial, staged_audit, turn_back_report

    with np.load(prior / trial.filename(key)) as z:
        old = speed_loop_trial.trace(z, "spinhold")
        old_views = z["spinhold_views"]
    with np.load(out / trial.filename(key)) as z:
        data = {k: z[k] for k in z.files}
    track = dict(speed_loop_trial.trace(data, "mirror"), detection=data["mirror_detection"])
    reports, views, commands = post_pair_report.history(old)
    actual = post_pair_report.history(track)
    if not post_pair_report.same_inputs((reports, views, commands), actual):
        raise ValueError("motion diverged before the route choice")
    np.testing.assert_array_equal(old_views, data["mirror_views"])
    tick = staged_audit.divergence(old, track)
    if tick is not None and tick < len(commands):
        raise ValueError("early change")
    for saved, raw in zip(history, (reports[-return_scan.BLOCK:], views[-len(return_scan.LOOKS):, 4:11],
                                    views[-1, 11:13]), strict=True):
        np.testing.assert_array_equal(saved, raw)
    goal, bend = int(ref["goal"]), float(ref["bend"])
    for name, b, f in (("wide", 2 * bend, 1.), ("gaps", bend, .5)):
        expected = clearances(history[0], history[2], goal, b, f)
        np.testing.assert_allclose(data["mirror_" + name], expected, rtol=0., atol=1e-12)
    handoff = turn_back_report.handoff(track, float(row["bend"]), int(row["goal"]))
    if row["handoff"] != ("" if handoff is None else str(handoff)):
        raise ValueError("wrong first waypoint")
    passage_audit.readings(row, track)
    errors = centre_audit.reconstruct(row, track, model="nearby")
    np.testing.assert_allclose(data["mirror_error"], errors, rtol=0., atol=1e-12)
    stats = persistence_report.detections(key[0].split("-")[0], key[2], track["detection"], track["decision"],
                                          errors=errors)
    search = [v for v in search_report.views(row, data, hold_parent="spin") if v["active"] and v["sent"]]
    contacts = []
    leg_report.audit([row], out, contacts=contacts)
    touched = np.flatnonzero(track["touch"])
    if len(touched) and round(float(row["first_s"]) * 500) != touched[0]:
        raise ValueError("wrong first contact")
    return dict(**contacts[0], **stats, searches=len(search), turns=sum(v["turn_deg"] != 0. for v in search),
                departure=len(commands), changed=tick)


def audit(directory, prior, out, groups, motions, histories, workers):
    from robot.mat_replay import write

    jobs = ((directory, prior, out, key, groups[key]["spinhold"], row, histories[key])
            for key, row in motions.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        write(out / "audit.tsv", list(pool.map(verify, jobs)))
