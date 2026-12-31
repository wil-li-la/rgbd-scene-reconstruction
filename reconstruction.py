"""RGB-D frames -> camera path and coloured 3D map, by frame-to-frame registration.

A capture folder holds:
    rgb/<n>.png        8-bit colour
    depth/<n>.png      16-bit depth in millimetres, 0 = no reading
    intrinsics.json    {"width", "height", "hfov"}, hfov in degrees
    GT_pose.npy        optional, one row per frame: x y z qw qx qy qz

Camera axes here: x right, y down, z forward. Every pose is expressed in the
camera frame of the first frame used.
"""

import json
import os

# One thread, set before Open3D loads: with more, the same seed gives
# different RANSAC results from run to run.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2                                                    # noqa: E402
import numpy as np                                            # noqa: E402
import open3d as o3d                                          # noqa: E402
from scipy.spatial.transform import Rotation                  # noqa: E402

from coloured_icp import coloured_icp                         # noqa: E402

registration = o3d.pipelines.registration

# The simulator's camera has y up and z backward.
CAMERA_TO_GT_AXES = np.diag([1.0, -1.0, -1.0])


def unproject(bgr, depth_m, hfov):
    """Turn one colour + depth image into a coloured point cloud (metres)."""
    height, width = depth_m.shape
    v, u = np.mgrid[0:height, 0:width]
    f = (width / 2.0) / np.tan(np.deg2rad(hfov) / 2.0)        # pixels
    valid = depth_m > 0
    z = depth_m[valid]
    x = (u[valid] - width / 2.0) * z / f
    y = (v[valid] - height / 2.0) * z / f
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.stack([x, y, z], axis=1))
    cloud.colors = o3d.utility.Vector3dVector(bgr[valid][:, ::-1].astype(np.float64) / 255.0)
    return cloud


def prepare(cloud, voxel_size):
    """Thin the cloud to one point per voxel, then add normals and FPFH.

    FPFH (fast point feature histogram) describes the shape around a point, so
    that points can be matched without knowing the camera motion.
    """
    down = cloud.voxel_down_sample(voxel_size)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    fpfh = registration.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))
    return down, fpfh


def ransac_start(source, target, source_fpfh, target_fpfh, max_dist, seed):
    """Rough alignment from feature matches, with no starting guess."""
    o3d.utility.random.seed(seed)                # per pair, so runs repeat exactly
    return registration.registration_ransac_based_on_feature_matching(
        source, target, source_fpfh, target_fpfh, True, max_dist,
        registration.TransformationEstimationPointToPoint(False), 3,
        [registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
         registration.CorrespondenceCheckerBasedOnDistance(max_dist)],
        registration.RANSACConvergenceCriteria(100000, 0.999))


def open3d_icp(source, target, start, max_dist):
    """Open3D's point-to-plane ICP, the baseline."""
    return registration.registration_icp(
        source, target, max_dist, start,
        registration.TransformationEstimationPointToPlane(),
        registration.ICPConvergenceCriteria(max_iteration=100))


def frame_numbers(capture):
    """Frames that have both a colour and a depth image, in numeric order."""
    def numbers(sub):
        names = (os.path.splitext(name) for name in os.listdir(os.path.join(capture, sub)))
        return {int(base) for base, ext in names if ext == ".png" and base.isdigit()}
    return sorted(numbers("rgb") & numbers("depth"))


def read_frame(capture, frame):
    bgr = cv2.imread(os.path.join(capture, "rgb", f"{frame}.png"), cv2.IMREAD_COLOR)
    depth = cv2.imread(os.path.join(capture, "depth", f"{frame}.png"), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        # Skipping it would shift every later frame against the ground truth.
        raise OSError(f"cannot read frame {frame} in {capture}")
    return bgr, depth.astype(np.float64) / 1000.0


def reconstruct(capture, icp="open3d", voxel_size=0.05, seed=0, frames=None, build_map=True,
                **icp_options):
    """Register each frame to the one before it and chain the motions.

    icp: "open3d" or "coloured". frames: frame numbers to use, default all.
    icp_options are passed on to coloured_icp.
    Returns (map_cloud, camera_positions (N, 3), pairs), where pairs holds one
    dict per registered pair with its fitness values and relative pose.
    """
    if icp not in ("open3d", "coloured"):
        raise ValueError(f"unknown icp {icp!r}")
    with open(os.path.join(capture, "intrinsics.json")) as f:
        hfov = json.load(f)["hfov"]
    frames = frame_numbers(capture) if frames is None else [int(n) for n in frames]
    max_dist = voxel_size * 1.5

    pose = np.eye(4)                              # current frame -> first frame
    positions, pairs = [], []
    map_cloud = o3d.geometry.PointCloud()
    previous = None
    for frame in frames:
        cloud = unproject(*read_frame(capture, frame), hfov)
        down, fpfh = prepare(cloud, voxel_size)
        if previous is not None:
            prev_frame, prev_down, prev_fpfh = previous
            coarse = ransac_start(down, prev_down, fpfh, prev_fpfh, max_dist, seed)
            if icp == "open3d":
                fine = open3d_icp(down, prev_down, coarse.transformation, max_dist)
            else:
                fine = coloured_icp(down, prev_down, coarse.transformation, voxel_size,
                                    steps=abs(frame - prev_frame), **icp_options)
            pose = pose @ fine.transformation
            pairs.append({"previous": prev_frame, "frame": frame,
                          "ransac_fitness": coarse.fitness, "icp_fitness": fine.fitness,
                          "icp_rmse_m": fine.inlier_rmse,
                          "motion_check": getattr(fine, "motion_check", ""),
                          "transformation": np.array(fine.transformation)})
        positions.append(pose[:3, 3].copy())
        if build_map:
            map_cloud += cloud.voxel_down_sample(voxel_size).transform(pose)
        previous = (frame, down, fpfh)
    return map_cloud, np.array(positions), pairs


def true_positions(capture, frames):
    """Ground-truth camera positions seen from the first frame used."""
    gt = np.load(os.path.join(capture, "GT_pose.npy")).astype(np.float64)
    order = {n: row for row, n in enumerate(frame_numbers(capture))}
    gt = gt[[order[int(n)] for n in frames]]
    qw, qx, qy, qz = gt[0, 3:7]
    R0 = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    return (gt[:, :3] - gt[0, :3]) @ R0           # R0^T (t_i - t_0), row by row


def position_errors(positions, truth):
    """Distance in metres between estimated and true position, per frame.

    Only the first frame is shared. The path is not shifted, rotated or scaled
    to fit the ground truth, so an early heading error keeps growing.
    """
    if len(positions) != len(truth):
        raise ValueError(f"{len(positions)} estimated positions, {len(truth)} true ones")
    return np.linalg.norm(positions @ CAMERA_TO_GT_AXES - truth, axis=1)
