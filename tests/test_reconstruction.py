"""Checks with known answers; no dataset needed.  Run: python -m pytest"""

import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import reconstruction as rec                                  # noqa: E402
from coloured_icp import coloured_icp, motion_size            # noqa: E402
from make_synthetic_room import write_capture                 # noqa: E402

o3d = rec.o3d
VOXEL = 0.05


def pose(translation=(0, 0, 0), turn_deg=0.0):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", turn_deg, degrees=True).as_matrix()
    T[:3, 3] = translation
    return T


def flat_wall(shift=0.0):
    """A wall 2 m ahead with a colour pattern fixed to the wall."""
    x, y = np.meshgrid(np.arange(-1.5, 1.5, VOXEL), np.arange(-1.0, 1.0, VOXEL))
    x, y = x.ravel(), y.ravel()
    grey = 0.5 + 0.2 * np.sin(4.0 * (x + shift)) + 0.2 * np.cos(3.0 * y)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.stack([x, y, np.full(x.shape, 2.0)], 1))
    cloud.normals = o3d.utility.Vector3dVector(np.tile([0.0, 0.0, -1.0], (len(x), 1)))
    cloud.colors = o3d.utility.Vector3dVector(np.repeat(grey[:, None], 3, axis=1))
    return cloud


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("room"))
    write_capture(out)
    return out


def test_unproject_places_pixels_and_drops_missing_depth():
    depth = np.full((4, 4), 2.0)
    depth[0, 0] = 0.0
    bgr = np.zeros((4, 4, 3), np.uint8)
    bgr[..., 0] = 255                                         # blue
    cloud = rec.unproject(bgr, depth, hfov=90.0)              # f = 2 pixels
    points = np.asarray(cloud.points)
    assert len(points) == 15
    assert np.allclose(points[0], [(1 - 2) * 2 / 2, (0 - 2) * 2 / 2, 2.0])
    assert np.allclose(np.asarray(cloud.colors), [0.0, 0.0, 1.0])


def test_colour_stops_the_slide_along_a_flat_wall():
    source, target = flat_wall(shift=0.03), flat_wall()       # true motion: +0.03 m in x
    shape_only = rec.open3d_icp(source, target, np.eye(4), VOXEL * 1.5).transformation
    coloured = coloured_icp(source, target, np.eye(4), VOXEL).transformation
    assert abs(shape_only[0, 3]) < 0.001                      # shape alone sees no motion
    assert abs(coloured[0, 3] - 0.03) < 0.002


def test_motion_limit_replaces_a_flipped_start(capture):
    a, b = (rec.prepare(rec.unproject(*rec.read_frame(capture, n), 90.0), VOXEL)[0] for n in (4, 5))
    result = coloured_icp(b, a, pose(turn_deg=180.0), VOXEL)
    assert result.motion_check.startswith("replaced")
    gt = np.load(os.path.join(capture, "GT_pose.npy"))
    metres, degrees = motion_size(result.transformation)
    assert abs(metres - np.linalg.norm(gt[4, :3] - gt[3, :3])) < 0.02
    assert abs(degrees - 360 / len(gt)) < 0.5


def test_error_uses_only_the_first_frame_as_reference(capture):
    frames = rec.frame_numbers(capture)
    truth = rec.true_positions(capture, frames)
    perfect = truth @ rec.CAMERA_TO_GT_AXES
    assert np.allclose(rec.position_errors(perfect, truth), 0.0)
    # A constant offset is reported in full, not fitted away.
    assert np.allclose(rec.position_errors(perfect + [0.1, 0, 0], truth), 0.1)
    with pytest.raises(ValueError):
        rec.position_errors(perfect[:-1], truth)


def test_whole_pipeline_follows_the_synthetic_lap(capture):
    frames = rec.frame_numbers(capture)
    _, positions, pairs = rec.reconstruct(capture, icp="coloured", build_map=False)
    errors = rec.position_errors(positions, rec.true_positions(capture, frames))
    assert len(pairs) == len(frames) - 1
    assert errors.mean() < 0.10                               # path length 7.4 m
