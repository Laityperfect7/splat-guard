"""SplatGuard public API."""

from splatguard.context import VLAContext, VLAContextBuilder
from splatguard.evidence import EvidenceGrid, EvidenceGridConfig
from splatguard.geometry import (
    CameraIntrinsics,
    backproject_rgbd,
    invert_pose,
    project_points,
    transform_points,
    validate_pose,
    yaw_pose,
)
from splatguard.map import SplatMap, SplatMapConfig
from splatguard.model import (
    GaussianCloud,
    IntegrationStats,
    RaycastResult,
    RenderResult,
    SpaceQuery,
    SpaceState,
)

__version__ = "0.1.0"

__all__ = [
    "CameraIntrinsics",
    "EvidenceGrid",
    "EvidenceGridConfig",
    "GaussianCloud",
    "IntegrationStats",
    "RaycastResult",
    "RenderResult",
    "SpaceQuery",
    "SpaceState",
    "SplatMap",
    "SplatMapConfig",
    "VLAContext",
    "VLAContextBuilder",
    "backproject_rgbd",
    "invert_pose",
    "project_points",
    "transform_points",
    "validate_pose",
    "yaw_pose",
]
