"""Framework-neutral VLA visual-context assembly."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from splatguard.geometry import CameraIntrinsics, validate_pose, yaw_pose
from splatguard.map import SplatMap


@dataclass(frozen=True)
class VLAContext:
    images: Mapping[str, NDArray[np.uint8]]
    depths: Mapping[str, NDArray[np.float32]]
    coverages: Mapping[str, float]
    poses_world_camera: Mapping[str, NDArray[np.float64]]
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "images", MappingProxyType(dict(self.images)))
        object.__setattr__(self, "depths", MappingProxyType(dict(self.depths)))
        object.__setattr__(self, "coverages", MappingProxyType(dict(self.coverages)))
        object.__setattr__(
            self, "poses_world_camera", MappingProxyType(dict(self.poses_world_camera))
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def summary(self) -> dict[str, Any]:
        return {
            "views": list(self.images),
            "coverages": dict(self.coverages),
            "image_shapes": {name: list(value.shape) for name, value in self.images.items()},
            "depth_unit": "meter",
            **dict(self.metadata),
        }


class VLAContextBuilder:
    """Render named memory views without importing any model framework."""

    def __init__(self, splat_map: SplatMap, intrinsics: CameraIntrinsics) -> None:
        self.splat_map = splat_map
        self.intrinsics = intrinsics

    @staticmethod
    def default_relative_views(yaw_degrees: float = 22.5) -> dict[str, NDArray[np.float64]]:
        angle = np.deg2rad(yaw_degrees)
        return {
            "memory_center": np.eye(4, dtype=np.float64),
            "memory_left": yaw_pose(yaw_radians=-angle),
            "memory_right": yaw_pose(yaw_radians=angle),
        }

    def build(
        self,
        pose_world_camera: NDArray[np.floating],
        *,
        relative_views: Mapping[str, NDArray[np.floating]] | None = None,
        current_rgb: NDArray[np.uint8] | None = None,
        instruction: str | None = None,
    ) -> VLAContext:
        base_pose = validate_pose(pose_world_camera)
        views = relative_views or self.default_relative_views()
        images: dict[str, NDArray[np.uint8]] = {}
        depths: dict[str, NDArray[np.float32]] = {}
        coverages: dict[str, float] = {}
        poses: dict[str, NDArray[np.float64]] = {}
        if current_rgb is not None:
            current = np.asarray(current_rgb)
            if current.shape != (self.intrinsics.height, self.intrinsics.width, 3):
                raise ValueError("current_rgb does not match context intrinsics.")
            if current.dtype != np.uint8:
                raise ValueError("current_rgb must use uint8.")
            images["current"] = np.ascontiguousarray(current)
        for name, relative_pose in views.items():
            if not name.strip():
                raise ValueError("Context view names cannot be empty.")
            pose = base_pose @ validate_pose(relative_pose)
            rendered = self.splat_map.render(self.intrinsics, pose)
            images[name] = rendered.rgb
            depths[name] = rendered.depth
            coverages[name] = rendered.coverage
            poses[name] = pose
        return VLAContext(
            images=images,
            depths=depths,
            coverages=coverages,
            poses_world_camera=poses,
            metadata={
                "map_revision": self.splat_map.step,
                "gaussians": self.splat_map.cloud.count,
                "evidence_voxels": len(self.splat_map.evidence.cells),
                "instruction": instruction,
                "warning": "Perception context only; no action is generated or executed.",
            },
        )

    def as_observation(
        self,
        context: VLAContext,
        *,
        image_prefix: str = "observation.images",
        prompt_key: str = "prompt",
    ) -> dict[str, Any]:
        observation: dict[str, Any] = {
            f"{image_prefix}.{name}": image for name, image in context.images.items()
        }
        instruction = context.metadata.get("instruction")
        if instruction is not None:
            observation[prompt_key] = instruction
        return observation
