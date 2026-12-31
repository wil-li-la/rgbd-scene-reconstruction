"""Write a small made-up RGB-D capture, so the code runs without Replica.

One textured room with a few boxes, one lap of the camera, no sensor noise.
It only shows that the pipeline works; it says nothing about real scenes.

    python make_synthetic_room.py /tmp/room
"""

import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

SIZE, HFOV = 160, 90.0


def room():
    """Boxes as (min corner, max corner); x right, y up, z backward."""
    return [((-3.0, 0.0, -2.5), (3.0, 2.6, 2.5)),              # the room itself
            ((-3.0, 0.0, -2.5), (-1.6, 0.9, -1.7)), ((1.8, 0.0, -2.5), (3.0, 1.9, -2.0)),
            ((2.2, 0.0, 0.4), (3.0, 0.7, 2.0)), ((-3.0, 0.0, 1.2), (-2.3, 1.4, 2.5)),
            ((-0.4, 0.0, -0.3), (0.4, 0.6, 0.3)), ((-0.9, 0.0, 2.1), (0.7, 1.1, 2.5))]


def texture(points, box):
    """Smooth colour pattern, different on every box."""
    x, y, z = points.T
    waves = [np.sin(2.1 * x + 1.3 * box), np.sin(2.7 * y + 0.7 * box) * np.cos(1.9 * z),
             np.sin(3.3 * (x + z) + box)]
    return np.stack([0.5 + 0.22 * a + 0.18 * b for a, b in zip(waves, waves[1:] + waves[:1])], 1)


def render(scene, position, rotation):
    f = SIZE / 2 / np.tan(np.deg2rad(HFOV) / 2)
    v, u = np.mgrid[0:SIZE, 0:SIZE]
    rays = np.stack([(u - SIZE / 2) / f, -(v - SIZE / 2) / f, -np.ones(u.shape)], -1).reshape(-1, 3)
    rays = rays @ rotation.T
    hit = scene.cast_rays(o3d.core.Tensor(np.hstack([np.broadcast_to(position, rays.shape), rays])
                                          .astype(np.float32)))
    depth = hit["t_hit"].numpy().astype(np.float64)            # rays have z = 1, so t is depth
    points = position + depth[:, None] * rays
    rgb = texture(points, hit["geometry_ids"].numpy().astype(float))
    return rgb.reshape(SIZE, SIZE, 3), depth.reshape(SIZE, SIZE)


def write_capture(out, frames=48):
    scene = o3d.t.geometry.RaycastingScene()
    for low, high in room():
        box = o3d.geometry.TriangleMesh.create_box(*(np.subtract(high, low)))
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(box.translate(low)))
    for sub in ("rgb", "depth"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    poses = []
    for i in range(frames):
        a = 2 * np.pi * i / frames
        position = np.array([1.2 * np.sin(a), 1.4, 1.2 * np.cos(a)])
        rotation = Rotation.from_euler("y", np.degrees(a) + 180.0, degrees=True)
        rgb, depth = render(scene, position, rotation.as_matrix())
        cv2.imwrite(os.path.join(out, "rgb", f"{i + 1}.png"), (rgb[..., ::-1] * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(out, "depth", f"{i + 1}.png"), np.round(depth * 1000).astype(np.uint16))
        qx, qy, qz, qw = rotation.as_quat()
        poses.append([*position, qw, qx, qy, qz])
    np.save(os.path.join(out, "GT_pose.npy"), np.array(poses))
    with open(os.path.join(out, "intrinsics.json"), "w") as f:
        json.dump({"width": SIZE, "height": SIZE, "hfov": HFOV}, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    args = ap.parse_args()
    write_capture(args.out)
    print(f"wrote {args.out}")
