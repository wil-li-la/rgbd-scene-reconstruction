"""Recompute the README's statistics from the recorded files in results/.

    python check_results.py

The camera images are not in this repository, so the mean errors themselves
cannot be recomputed here; they are printed as recorded.
"""

import csv
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FULL = 512 * 512                       # pixels in one depth image


def rows(name):
    with open(os.path.join(HERE, name), newline="") as f:
        return list(csv.DictReader(f))


def spots(keys):
    """Capture spot of each frame: `c` presses with no move in between share one."""
    out, spot, previous = [], 0, ""
    for key in keys:
        if key == "c":
            spot += previous != "c"
            out.append(spot)
        previous = key
    return out


def main():
    print("Recorded runs")
    for r in rows("runs.csv"):
        print(f"  {r['experiment']:24s} {r['frames_used']:>3s} frames  {r['icp']:8s} "
              f"voxel {r['voxel_m']}  mean error {float(r['mean_error_m']):.3f} m")

    frames = {}
    for r in rows("frames.csv"):
        frames.setdefault(r["experiment"], {})[int(r["frame"])] = (
            int(r["raw_points"]), int(r["voxel_points"]))

    print("\nFloor 1: frames below the first quartile on both counts")
    counts = frames["ff_baseline"]
    q_raw, q_voxel = np.percentile(list(counts.values()), 25, axis=0)
    print(" ", [n for n, (raw, voxel) in counts.items() if raw < q_raw and voxel < q_voxel])

    print("\nFloor 2: frame selection")
    raw = {n: c[0] for n, c in frames["sf_baseline"].items()}
    passed = {n for n in raw if raw[n] >= 0.85 * FULL}
    with open(os.path.join(HERE, "floor2_key_log.json")) as f:
        spot_of = dict(enumerate(spots(json.load(f)["keys"]), start=1))
    empty = set(spot_of.values()) - {spot_of[n] for n in passed}
    rescued = [max((n for n in raw if spot_of[n] == s), key=raw.get) for s in sorted(empty)]
    print(f"  {len(raw)} frames at {len(set(spot_of.values()))} spots; "
          f"{len(passed)} have depth on at least 85% of pixels")
    print(f"  spots with no such frame: {len(empty)}; best copy at each: {rescued}")

    print("\nFloor 2: true camera motion")
    gt = np.load(os.path.join(HERE, "floor2_true_poses.npy")).astype(np.float64)
    step = np.linalg.norm(np.diff(gt[:, :3], axis=0), axis=1)
    rot = Rotation.from_quat(gt[:, [4, 5, 6, 3]])
    turn = np.degrees((rot[:-1].inv() * rot[1:]).magnitude())
    print(f"  path length {step.sum():.1f} m, largest turn {turn.max():.0f} deg, "
          f"largest step {step.max():.2f} m (frame {step.argmax() + 1} -> {step.argmax() + 2}), "
          f"next largest {np.sort(step)[-2]:.2f} m")

    pairs = {}
    for r in rows("pairs.csv"):
        pairs.setdefault(r["experiment"], {})[int(r["frame"])] = (
            float(r["ransac_fitness"]), float(r["icp_fitness"]))
    print("\nFloor 2: pairs whose ICP fitness changed when the motion limit was added")
    print("  pair         true move       no limit  soft limit  hard limit")
    names = ("sf_coloricp", "sf_motioncheck", "sf_motioncheck2")
    for n in pairs["sf_coloricp"]:
        fitness = [pairs[e][n][1] for e in names]
        if len(set(fitness)) > 1:
            print(f"  {n - 1} -> {n:<5d} {step[n - 2]:.2f} m {turn[n - 2]:3.0f} deg"
                  + "".join(f"{v:12.3f}" for v in fitness))


if __name__ == "__main__":
    main()
