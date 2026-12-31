"""Exp394. What could the unchanged camera have seen along the recorded path? Scoring only."""
import numpy as np

STAGES = ("place", "path", "frame", "raw", "usable")


def geometry(room, q):
    from robot import target_search
    from spider import forage2d

    w, x, y, z = q[:, 3:7].T
    yaw = np.arctan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)
    mat = room.initial_disc + q[:, 25:27]
    delta = mat - q[:, :2]
    radius = np.linalg.norm(delta, axis=1)
    place = radius >= forage2d.CAMERA_X + forage2d.MAT_NEAR
    aim, bearing, distance = target_search.view(delta, yaw)
    path = aim.copy()
    # Project the furniture discs onto the finite eye-to-target segment, not an infinite ray.
    eye = q[aim, :2] + forage2d.CAMERA_X * np.column_stack((np.cos(yaw[aim]), np.sin(yaw[aim])))
    ray = mat[aim] - eye
    offset = room.centres[:, :-1] - eye[:, None]
    t = np.einsum("ijk,ik->ij", offset, ray) / distance[aim, None] ** 2
    gap = offset - np.clip(t, 0., 1.)[:, :, None] * ray[:, None]
    path[aim] &= ~(np.linalg.norm(gap, axis=2) < room.radii[:, :-1]).any(axis=1)
    if np.any(aim & ~place):
        raise ValueError("a body too near cannot point at the mat")
    return radius, place, aim, path, bearing, distance


def pairs(slots, expiry):
    """A second look must be in a different slot and arrive before the first expires."""
    seen = np.flatnonzero(slots)
    return bool(np.any(np.diff(seen) <= expiry))


def windows(room, q, decisions, log, ages):
    from robot.echo_clock import HZ

    n = len(decisions)
    ends = HZ * np.arange(1, n + 1)
    np.testing.assert_array_equal(decisions[:, 0], ends)
    delays = ages[:n]
    if len(delays) != n or np.any((delays < 0) | (delays >= HZ)):
        raise ValueError("exposure outside decision window")
    exposure = ends - delays
    radius, place, aim, path, bearing, distance = geometry(room, q[1:n * HZ + 1])
    frame = path[exposure - 1]
    lens = np.column_stack((frame, bearing[exposure - 1], distance[exposure - 1]))
    np.testing.assert_allclose(log[:, :3], lens, rtol=0., atol=1e-12)
    ticks = {k: values.reshape(n, HZ) for k, values in
             (("radius", radius), ("place", place), ("aim", aim), ("path", path))}
    slots = dict(place=ticks["place"].any(axis=1), path=ticks["path"].any(axis=1), frame=frame,
                 raw=log[:, -1].astype(bool), usable=decisions[:, 1].astype(bool))
    for a, b in zip(STAGES, STAGES[1:]):
        if np.any(slots[b] & ~slots[a]):
            raise ValueError(f"{b} without {a}")
    return exposure, ticks, slots


def prefix(row, room, track, ages):
    from robot import centre_audit, persistence_report
    from spider import forage2d, mat_slam

    d, log = track["decision"], track["detection"]
    errors = centre_audit.reconstruct(row, track, model="nearby")
    np.testing.assert_allclose(track["error"], errors, atol=1e-12, rtol=0.)
    persistence_report.detections("view", room.seed, log, d, errors=errors)
    exposure, ticks, slots = windows(room, track["q"], d, log, ages)
    marked = np.flatnonzero(np.isfinite(d[:, 11]))
    n = int(marked[0]) + 1 if len(marked) else len(d)
    if (int(row["confirmed"]) != bool(len(marked)) or int(row["seen"]) != slots["usable"].sum()
            or int(row["mark_tick"] or 0) != (d[n - 1, 0] if len(marked) else 0)):
        raise ValueError("changed first confirmation")
    first = max(0, n - 1 - int(mat_slam.EXPIRE))
    if len(marked) and not (slots["usable"][n - 1] and slots["usable"][first:n - 1].any()):
        raise ValueError("confirmation without a recent pair")
    far = ticks["radius"][:n].max(initial=0.)
    if row["arm"] == "spinhold" and far + forage2d.CAMERA_X >= forage2d.REACH:
        raise ValueError("far cutoff may bind")
    pair = {k: pairs(v[:n], mat_slam.EXPIRE) for k, v in slots.items()}
    missing = next((k for k in STAGES if not pair[k]), "association")
    reason = "confirmed" if len(marked) else "standing" if row["arm"] == "still" else missing
    stats = dict(checked=len(d), seconds=n, max_m=far if n else None, reason=reason,
                 **{k: int(v[:n].sum()) for k, v in slots.items()},
                 **{k + "_pair": int(v) for k, v in pair.items()},
                 aim_pair=int(pairs(ticks["aim"][:n].any(axis=1), mat_slam.EXPIRE)),
                 copied_misses=int((log[:n, 7].astype(bool) & ~slots["raw"][:n]).sum()))
    records = []
    for i in range(n):
        frames = {k + "_ticks": int(ticks[k][i].sum()) for k in ("place", "aim", "path")}
        records.append(dict(second=i + 1, exposure=int(exposure[i]), max_m=ticks["radius"][i].max(), **frames,
                            frame=int(slots["frame"][i]), copied=int(log[i, 7]), raw=int(slots["raw"][i]),
                            usable=int(slots["usable"][i]), confirmed=int(np.isfinite(d[i, 11]))))
    return stats, records
