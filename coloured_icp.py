"""Coloured point-to-plane ICP with a limit on how far one step may move.

ICP (iterative closest point) lines up two point clouds: match every point to
its nearest neighbour in the other cloud, solve for the small motion that
reduces the mismatch, repeat. Matching on shape alone cannot tell "turned in
front of a flat wall" from "slid along the wall", so a colour term is added
(Park, Zhou and Koltun, "Colored Point Cloud Registration Revisited",
ICCV 2017):

    E = 0.968 * sum(((p' - q) . n)^2) + 0.032 * sum((I_q(p') - I(p))^2)

p' is a moved source point, q its match in the target, n the normal at q, I(p)
the grey level of the source point, and I_q the target's grey level extended
over the plane at q.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass
class IcpResult:
    transformation: np.ndarray    # 4x4, source frame -> target frame
    fitness: float                # share of source points that found a match
    inlier_rmse: float            # RMS distance of those matches, metres
    motion_check: str = "within limit"


def grey_levels(cloud):
    """Grey level per point, divided by the cloud's mean, so a frame that is
    darker overall does not look like a mismatch."""
    grey = np.asarray(cloud.colors).mean(axis=1)
    return grey / max(grey.mean(), 1e-6)


def colour_gradients(points, normals, grey, k=10):
    """How the grey level changes along the surface at each point.

    Least-squares fit of I(q') = I(q) + d . (q' - q) over the k nearest
    neighbours, with one extra row that keeps d in the tangent plane.
    """
    _, neighbours = cKDTree(points).query(points, k=k + 1)
    diff = points[neighbours[:, 1:]] - points[:, None, :]          # (N, k, 3)
    d_grey = grey[neighbours[:, 1:]] - grey[:, None]               # (N, k)
    A = np.einsum("nki,nkj->nij", diff, diff) + np.einsum("ni,nj->nij", normals, normals)
    b = np.einsum("nki,nk->ni", diff, d_grey)
    A += 1e-9 * np.eye(3)
    d = np.linalg.solve(A, b[..., None])[..., 0]
    return d - np.einsum("ni,ni->n", d, normals)[:, None] * normals


def motion_size(T):
    """Translation in metres and rotation angle in degrees of a 4x4 pose."""
    angle = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1.0, 1.0)))
    return float(np.linalg.norm(T[:3, 3])), float(angle)


def coloured_icp(source, target, start, voxel_size, lambda_geometric=0.968,
                 max_iter=60, max_step_m=0.45, max_step_deg=20.0, steps=1):
    """Refine `start`, the 4x4 guess that maps `source` onto `target`.

    Both clouds are Open3D point clouds with colours; the target needs normals.

    Motion limit: the capture rules allow at most 0.4 m / 18 degrees between two
    captures, plus a little slack here. `steps` is how many captures apart the
    two frames are. If the result from `start` moves further than that, ICP is
    run again from "no motion", and that result is used whenever it is inside
    the limit, whatever its fitness. Fitness cannot choose: on a flat wall the
    wrong, slid pose overlaps more than the right one.
    Known weakness: a retry that is inside the limit but wrong is also accepted
    (frame pair 394 -> 395 in the README).
    """
    src = np.asarray(source.points)
    tgt = np.asarray(target.points)
    normals = np.asarray(target.normals)
    src_grey, tgt_grey = grey_levels(source), grey_levels(target)
    gradients = colour_gradients(tgt, normals, tgt_grey)
    tree = cKDTree(tgt)
    max_dist = voxel_size * 1.5
    w_shape, w_colour = np.sqrt(lambda_geometric), np.sqrt(1.0 - lambda_geometric)

    def refine(T0):
        T = np.array(T0, dtype=np.float64)
        for _ in range(max_iter):
            moved = src @ T[:3, :3].T + T[:3, 3]
            dist, idx = tree.query(moved)
            inlier = dist < max_dist
            if inlier.sum() < 10:
                break
            p, q = moved[inlier], tgt[idx[inlier]]
            n, d = normals[idx[inlier]], gradients[idx[inlier]]

            # Shape residual, and its derivative for a small rotation and shift.
            r_shape = np.einsum("ij,ij->i", p - q, n)
            J_shape = np.hstack([np.cross(p, n), n])
            # Colour residual: the target's grey level where p' lands on the
            # tangent plane, minus the source point's own. d lies in that plane,
            # so the derivative has the same form with d in place of n.
            on_plane = p - r_shape[:, None] * n
            r_colour = (tgt_grey[idx[inlier]] + np.einsum("ij,ij->i", d, on_plane - q)
                        - src_grey[inlier])
            J_colour = np.hstack([np.cross(p, d), d])

            J = np.vstack([w_shape * J_shape, w_colour * J_colour])
            r = np.concatenate([w_shape * r_shape, w_colour * r_colour])
            update = np.linalg.solve(J.T @ J + 1e-9 * np.eye(6), -J.T @ r)
            delta = np.eye(4)
            delta[:3, :3] = Rotation.from_rotvec(update[:3]).as_matrix()
            delta[:3, 3] = update[3:]
            T = delta @ T
            if np.linalg.norm(update) < 1e-6:
                break
        dist, _ = tree.query(src @ T[:3, :3].T + T[:3, 3])
        inlier = dist < max_dist
        return IcpResult(
            transformation=T,
            fitness=float(inlier.mean()) if len(src) else 0.0,
            inlier_rmse=float(np.sqrt((dist[inlier] ** 2).mean())) if inlier.any() else 0.0)

    def size(result):
        """Motion in units of one allowed step (1.0 = exactly at the limit)."""
        metres, degrees = motion_size(result.transformation)
        return max(metres / max_step_m, degrees / max_step_deg)

    limit = max(1, steps)
    result = refine(start)
    if size(result) > limit:
        retry = refine(np.eye(4))
        if size(retry) <= limit:
            retry.motion_check = "replaced: over the motion limit"
            return retry
        if size(retry) < size(result):
            retry.motion_check = "replaced, suspect: both starts over the limit"
            return retry
        result.motion_check = "kept, suspect: both starts over the limit"
    return result
