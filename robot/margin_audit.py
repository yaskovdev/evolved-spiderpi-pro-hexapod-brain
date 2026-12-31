"""Exp373. Check the directional margins by moving the body, independently of the score kernel."""
import numpy as np

from robot import floor_post as post, floor_post_audit, guard_report, leg_reach as reach, motion_margin as margin


def offsets(segments, sites):
    a = segments[:, :, 0, None]
    v = segments[:, :, 1, None] - a
    length2 = np.sum(v * v, axis=-1, keepdims=True)
    fraction = np.sum(v * (sites - a), axis=-1, keepdims=True) / np.where(length2 > 0., length2, 1.)
    return sites - a - v * fraction.clip(0., 1.)


def perturb(angles, poses, moments, expected):
    ticks = [0, len(poses) // 2, len(poses) - 1]
    sites = post.SITES[floor_post_audit.SAMPLE]
    poses, m = poses[ticks], moments[ticks]
    segments, radii = reach.links(angles[ticks])

    def distance(delta):
        q = post.world(segments, poses + delta)
        return np.linalg.norm(offsets(q, sites), axis=-1)

    delta = 1e-6
    closure = np.stack([(distance(-v) - distance(v)) / (2 * delta) for v in np.eye(3) * delta], axis=-1)
    vectors = offsets(post.world(segments, poses), sites)
    length = np.linalg.norm(vectors, axis=-1)
    gap = length - radii[None, :, None] - reach.RADIUS
    clear = gap > post.EPS
    normal = vectors / np.where(clear, length, 1.)[..., None]
    # Sliding the closest point along the normal leaves its moment arm unchanged.
    arm = sites - poses[:, None, None, :2]
    yaw = arm[..., 0] * normal[..., 1] - arm[..., 1] * normal[..., 0]
    np.testing.assert_allclose(closure[clear, :2], normal[clear], atol=2e-5, rtol=0.)
    np.testing.assert_allclose(closure[clear, 2], yaw[clear], atol=2e-5, rtol=0.)
    age = .5 * (m[:, 0, 0] + m[:, 1, 1])[:, None, None]

    def variance(k):
        j = closure[..., :k]
        return np.einsum("tlpi,tij,tlpj->tlp", j, m[:, :k, :k], j)

    sizes = (.001, *(np.sqrt(x + margin.FLOOR**2) for x in (age, variance(2), variance(3))))
    scaled = np.stack([np.where(clear, gap / s, 0.).min(axis=1) for s in sizes], axis=-1)
    np.testing.assert_allclose(scaled, expected[ticks][:, floor_post_audit.SAMPLE], atol=2e-5, rtol=2e-5)
    return int(clear.sum())


def previous(root):
    rows = guard_report.read(root / "exp372/blocks.tsv")
    return {(r["walk"], int(r["block"]), r["clock"], float(r["shift"]), float(r["scale"])): r
            for r in rows if r["method"] == "gait"}


def baseline(row, prior):
    inside = row.truth <= post.EPS
    zero = row.scores[:, 0] == 0.
    twenty = row.scores[:, 0] <= (post.BUFFER + post.EPS) * 1000
    counts = dict(positive=inside, clear=~inside, miss=inside & ~zero, false=~inside & zero,
                  wide=inside & ~twenty, blocked=~inside & twenty)
    for name, mask in counts.items():
        if int(prior[name]) != mask.sum():
            raise ValueError(f"exp372 mismatch for {row.walk} block {row.block}: {name}")
