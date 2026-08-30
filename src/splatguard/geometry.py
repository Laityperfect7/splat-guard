"""Camera and rigid-transform geometry for RGB-D fusion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole intrinsics using pixel coordinates and image dimensions."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image dimensions must be positive.")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Focal lengths must be positive.")

    @property
    def matrix(self) -> FloatArray:
        return np.asarray(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def scaled(self, width: int, height: int) -> CameraIntrinsics:
        sx = width / self.width
        sy = height / self.height
        return CameraIntrinsics(
            width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, float | int]) -> CameraIntrinsics:
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
        )


def validate_pose(pose: NDArray[np.floating]) -> FloatArray:
    """Validate a camera-to-world rigid transform."""
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"Pose must be 4x4, received {matrix.shape}.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Pose contains NaN or infinity.")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("Pose bottom row must be [0, 0, 0, 1].")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        raise ValueError("Pose rotation is not orthonormal.")
    if np.linalg.det(rotation) < 0.999:
        raise ValueError("Pose rotation must be right-handed.")
    return matrix


def invert_pose(pose_world_camera: NDArray[np.floating]) -> FloatArray:
    pose = validate_pose(pose_world_camera)
    rotation = pose[:3, :3]
    translation = pose[:3, 3]
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -rotation.T @ translation
    return inverse


def transform_points(points: NDArray[np.floating], transform: NDArray[np.floating]) -> FloatArray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Points must have shape [N, 3].")
    matrix = validate_pose(transform)
    return values @ matrix[:3, :3].T + matrix[:3, 3]


def backproject_rgbd(
    rgb: NDArray[np.uint8],
    depth: NDArray[np.floating],
    intrinsics: CameraIntrinsics,
    pose_world_camera: NDArray[np.floating],
    *,
    stride: int = 4,
    min_depth: float = 0.1,
    max_depth: float = 8.0,
) -> tuple[FloatArray, NDArray[np.uint8], FloatArray]:
    """Backproject valid RGB-D pixels into world points, colors, and source depths."""
    color = np.asarray(rgb)
    depth_values = np.asarray(depth, dtype=np.float64)
    if color.shape != (intrinsics.height, intrinsics.width, 3) or color.dtype != np.uint8:
        raise ValueError("RGB must match intrinsics and use HWC uint8.")
    if depth_values.shape != (intrinsics.height, intrinsics.width):
        raise ValueError("Depth must match intrinsics height and width.")
    if stride < 1:
        raise ValueError("stride must be at least one.")
    pose = validate_pose(pose_world_camera)
    rows, cols = np.mgrid[0 : intrinsics.height : stride, 0 : intrinsics.width : stride]
    z = depth_values[rows, cols]
    valid = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    if not np.any(valid):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.uint8),
            np.empty((0,), dtype=np.float64),
        )
    u = cols[valid].astype(np.float64)
    v = rows[valid].astype(np.float64)
    z = z[valid]
    camera_points = np.column_stack(
        ((u - intrinsics.cx) * z / intrinsics.fx, (v - intrinsics.cy) * z / intrinsics.fy, z)
    )
    world_points = transform_points(camera_points, pose)
    return world_points, np.ascontiguousarray(color[rows[valid], cols[valid]]), z


def project_points(
    points_world: NDArray[np.floating],
    intrinsics: CameraIntrinsics,
    pose_world_camera: NDArray[np.floating],
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """Project world points and return UV, camera depth, and in-front mask."""
    camera_points = transform_points(points_world, invert_pose(pose_world_camera))
    depth = camera_points[:, 2]
    front = depth > 1e-6
    safe_depth = np.where(front, depth, 1.0)
    uv = np.column_stack(
        (
            intrinsics.fx * camera_points[:, 0] / safe_depth + intrinsics.cx,
            intrinsics.fy * camera_points[:, 1] / safe_depth + intrinsics.cy,
        )
    )
    return uv, depth, front


def yaw_pose(
    x: float = 0.0, y: float = 0.0, z: float = 0.0, yaw_radians: float = 0.0
) -> FloatArray:
    """Create a camera-to-world pose with yaw around the world Y axis."""
    cosine = np.cos(yaw_radians)
    sine = np.sin(yaw_radians)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
    pose[:3, 3] = [x, y, z]
    return pose
