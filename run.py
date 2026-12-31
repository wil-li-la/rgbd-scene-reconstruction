"""Reconstruct one capture folder, score it and draw the camera path.

    python run.py CAPTURE --icp coloured --voxel-size 0.05 --plot path.png --map map.ply
"""

import argparse
import os
import time

import reconstruction as rec                                  # first: it sets the thread count
import numpy as np
import open3d as o3d


def plot_path(positions, truth, errors, frames, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = positions @ rec.CAMERA_TO_GT_AXES
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6))
    left.plot(truth[:, 0], truth[:, 2], "k-", label="ground truth")
    left.plot(path[:, 0], path[:, 2], "r-", label="estimated")
    left.plot(0, 0, "go", label="start")
    left.set(aspect="equal", xlabel="x (m)", ylabel="z (m)", title=title)
    left.legend()
    right.plot(frames, errors, "r-")
    right.set(xlabel="frame", ylabel="position error (m)", title="error along the path")
    fig.tight_layout()
    fig.savefig(out, dpi=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("capture")
    ap.add_argument("--icp", choices=["open3d", "coloured"], default="open3d")
    ap.add_argument("--voxel-size", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-depth-share", type=float, default=0.0,
                    help="drop frames where a smaller share of pixels has depth (Phase 2 used 0.85)")
    ap.add_argument("--no-colour", action="store_true", help="coloured ICP with shape only")
    ap.add_argument("--no-motion-limit", action="store_true", help="coloured ICP without the limit")
    ap.add_argument("--plot", metavar="PNG")
    ap.add_argument("--map", metavar="PLY")
    args = ap.parse_args()

    options = {}
    if args.no_colour:
        options["lambda_geometric"] = 1.0
    if args.no_motion_limit:
        options.update(max_step_m=np.inf, max_step_deg=np.inf)
    if options and args.icp != "coloured":
        ap.error("--no-colour and --no-motion-limit need --icp coloured")

    frames = rec.frame_numbers(args.capture)
    if args.min_depth_share > 0:
        frames = [n for n in frames
                  if (rec.read_frame(args.capture, n)[1] > 0).mean() >= args.min_depth_share]
    begin = time.perf_counter()
    cloud, positions, pairs = rec.reconstruct(
        args.capture, icp=args.icp, voxel_size=args.voxel_size, seed=args.seed,
        frames=frames, build_map=args.map is not None, **options)
    seconds = time.perf_counter() - begin
    print(f"{len(frames)} frames in {seconds:.1f} s, icp {args.icp}, voxel {args.voxel_size} m")
    for pair in pairs:
        if pair["motion_check"] not in ("", "within limit"):
            print(f"  {pair['previous']} -> {pair['frame']}: {pair['motion_check']}, "
                  f"fitness {pair['icp_fitness']:.2f}")
    if args.map:
        if not o3d.io.write_point_cloud(args.map, cloud):
            raise OSError(f"could not write {args.map}")
    if os.path.exists(os.path.join(args.capture, "GT_pose.npy")):
        truth = rec.true_positions(args.capture, frames)
        errors = rec.position_errors(positions, truth)
        length = np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()
        print(f"mean position error {errors.mean():.4f} m, last frame {errors[-1]:.4f} m, "
              f"path length {length:.2f} m")
        if args.plot:
            plot_path(positions, truth, errors, frames,
                      f"{args.icp} ICP, voxel {args.voxel_size} m", args.plot)


if __name__ == "__main__":
    main()
