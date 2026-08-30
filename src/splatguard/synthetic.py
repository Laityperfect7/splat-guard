"""Deterministic synthetic RGB-D room for hardware-free integration tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from splatguard.geometry import CameraIntrinsics, project_points, yaw_pose


@dataclass(frozen=True)
class SyntheticFrame:
    rgb: NDArray[np.uint8]
    depth: NDArray[np.float32]
    pose_world_camera: NDArray[np.float64]


def make_room_points() -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    """Create a back wall, floor, and red obstacle in camera-style world axes."""
    wall_x, wall_y = np.meshgrid(np.linspace(-2.0, 2.0, 180), np.linspace(-1.1, 1.1, 100))
    wall = np.column_stack((wall_x.ravel(), wall_y.ravel(), np.full(wall_x.size, 3.2)))
    wall_color = np.column_stack(
        (
            np.clip(70 + (wall_x.ravel() + 2) * 35, 0, 255),
            np.clip(100 + (wall_y.ravel() + 1.1) * 45, 0, 255),
            np.full(wall_x.size, 190),
        )
    )

    floor_x, floor_z = np.meshgrid(np.linspace(-2.0, 2.0, 160), np.linspace(0.6, 3.2, 130))
    floor = np.column_stack((floor_x.ravel(), np.full(floor_x.size, 1.05), floor_z.ravel()))
    checker = ((np.floor((floor_x.ravel() + 2) * 3) + np.floor(floor_z.ravel() * 3)) % 2) * 35
    floor_color = np.column_stack(
        (
            np.full(floor_x.size, 95) + checker,
            np.full(floor_x.size, 115) + checker,
            np.full(floor_x.size, 105) + checker,
        )
    )

    box_x, box_y = np.meshgrid(np.linspace(-0.38, 0.38, 70), np.linspace(0.28, 1.02, 68))
    box = np.column_stack((box_x.ravel(), box_y.ravel(), np.full(box_x.size, 1.75)))
    box_color = np.column_stack(
        (np.full(box_x.size, 225), np.full(box_x.size, 55), np.full(box_x.size, 48))
    )
    points = np.vstack((wall, floor, box)).astype(np.float64)
    colors = np.clip(np.rint(np.vstack((wall_color, floor_color, box_color))), 0, 255).astype(
        np.uint8
    )
    return points, colors


def render_point_cloud_rgbd(
    points_world: NDArray[np.floating],
    colors: NDArray[np.uint8],
    intrinsics: CameraIntrinsics,
    pose_world_camera: NDArray[np.floating],
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    points = np.asarray(points_world, dtype=np.float64)
    color_values = np.asarray(colors, dtype=np.uint8)
    if color_values.shape != points.shape:
        raise ValueError("Synthetic point colors must match point shape [N, 3].")
    uv, depth, front = project_points(points, intrinsics, pose_world_camera)
    pixels = np.rint(uv).astype(np.int64)
    valid = front & (pixels[:, 0] >= 0) & (pixels[:, 0] < intrinsics.width)
    valid &= (pixels[:, 1] >= 0) & (pixels[:, 1] < intrinsics.height)
    selected = np.flatnonzero(valid)
    linear = pixels[selected, 1] * intrinsics.width + pixels[selected, 0]
    order = np.argsort(depth[selected])
    sorted_linear = linear[order]
    _, first = np.unique(sorted_linear, return_index=True)
    nearest = selected[order[first]]
    nearest_linear = pixels[nearest, 1] * intrinsics.width + pixels[nearest, 0]
    rgb = np.zeros((intrinsics.height * intrinsics.width, 3), dtype=np.uint8)
    depth_image = np.zeros((intrinsics.height * intrinsics.width,), dtype=np.float32)
    rgb[nearest_linear] = color_values[nearest]
    depth_image[nearest_linear] = depth[nearest].astype(np.float32)
    return rgb.reshape(intrinsics.height, intrinsics.width, 3), depth_image.reshape(
        intrinsics.height, intrinsics.width
    )


def make_sequence(
    *,
    frames: int = 7,
    width: int = 96,
    height: int = 72,
) -> tuple[CameraIntrinsics, tuple[SyntheticFrame, ...]]:
    if frames < 3:
        raise ValueError("Synthetic sequence requires at least three frames.")
    intrinsics = CameraIntrinsics(width, height, 88.0, 88.0, (width - 1) / 2, (height - 1) / 2)
    points, colors = make_room_points()
    result = []
    for x in np.linspace(-0.42, 0.42, frames):
        pose = yaw_pose(x=float(x), yaw_radians=float(-x * 0.12))
        rgb, depth = render_point_cloud_rgbd(points, colors, intrinsics, pose)
        result.append(SyntheticFrame(rgb, depth, pose))
    return intrinsics, tuple(result)
