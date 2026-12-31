"""Measure which parts of the floor a capture actually SAW (independent of
any reconstruction): a navigable floor point counts as seen when it projects
inside some frame's image and that frame's depth agrees with its distance
(so points behind walls do not count).

    pixi run -e habitat python tools/floor_coverage.py eval/_data/second_floor/<capture> \
        [more captures ...] --plot coverage.png
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "packages", "simulator"))
from simulator.engine import Engine  # noqa: E402


def floor_points(config, n=8000, min_y=1.3, seed=0):
    cfg = yaml.safe_load(open(config))
    cfg["display"]["show_birdseye"] = False
    cfg["marker"]["enabled"] = False
    eng = Engine(cfg)
    pf = eng.sim.pathfinder
    pf.seed(seed)
    island = pf.get_island(pf.snap_point(eng.agent.get_state().position))
    pts = np.array([pf.get_random_navigable_point(island_index=island) for _ in range(n)])
    eng.close()
    return pts[pts[:, 1] > min_y]


def seen_mask(capture, pts, max_dist=6.0, tol=0.10):
    intr = json.load(open(os.path.join(capture, "intrinsics.json")))
    W, H = intr["width"], intr["height"]
    f = (W / 2) / np.tan(np.radians(intr["hfov"]) / 2)
    gt = np.load(os.path.join(capture, "GT_pose.npy")).astype(np.float64)
    stems = sorted(int(os.path.splitext(s)[0]) for s in os.listdir(os.path.join(capture, "depth")))
    seen = np.zeros(len(pts), bool)
    for row, stem in enumerate(stems):
        p = gt[row]
        R = Rotation.from_quat([p[4], p[5], p[6], p[3]]).as_matrix()
        c = (pts - p[:3]) @ R            # world -> camera (x right, y up, -z forward)
        z = -c[:, 2]
        ok = (z > 0.1) & (z < max_dist)
        u = np.round(W / 2 + f * c[:, 0] / np.where(ok, z, 1)).astype(int)
        v = np.round(H / 2 - f * c[:, 1] / np.where(ok, z, 1)).astype(int)
        ok &= (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
        if not ok.any():
            continue
        d = cv2.imread(os.path.join(capture, "depth", f"{stem}.png"), -1).astype(np.float32) / 1000
        idx = np.flatnonzero(ok)
        # 3x3 neighbourhood: tolerates the random depth dropout inside noise zones
        win = np.stack([d[v[idx] + dv, u[idx] + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)], 1)
        win[win == 0] = np.nan
        med = np.nanmedian(win, 1) if np.isfinite(win).any() else np.full(len(idx), np.nan)
        seen[idx[np.abs(med - z[idx]) < tol]] = True
    return seen


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--config", default="configs/second_floor.yaml")
    ap.add_argument("--floor-offset", type=float, default=0.13,
                    help="navmesh height above the rendered floor surface (m), measured "
                         "by unprojecting bottom-row depth pixels")
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    pts = floor_points(args.config)
    # The navmesh floats above the rendered floor; test the actual surface.
    pts_floor = pts.copy()
    pts_floor[:, 1] -= args.floor_offset
    results = []
    for cap in args.captures:
        s = seen_mask(cap, pts_floor)
        results.append((cap, s))
        print(f"{os.path.basename(cap.rstrip('/')):24s} frames={len(os.listdir(os.path.join(cap, 'depth'))):4d}  "
              f"floor seen: {100 * s.mean():5.1f}%")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 8), squeeze=False)
        for ax, (cap, s) in zip(axes[0], results):
            gt = np.load(os.path.join(cap, "GT_pose.npy"))
            ax.scatter(pts[s, 0], pts[s, 2], s=2, c="lightgray")
            ax.scatter(pts[~s, 0], pts[~s, 2], s=5, c="tab:red", label="never seen")
            ax.plot(gt[:, 0], gt[:, 2], "k-", lw=0.6)
            ax.set_title(f"{os.path.basename(cap.rstrip('/'))}: {100 * s.mean():.0f}% floor seen")
            ax.set_aspect("equal")
            ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=70)


if __name__ == "__main__":
    main()
