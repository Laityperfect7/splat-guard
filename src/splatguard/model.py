"""Typed Gaussian-map data structures."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class GaussianCloud:
    means: NDArray[np.float64]
    colors: NDArray[np.uint8]
    scales: NDArray[np.float64]
    opacities: NDArray[np.float64]
    confidences: NDArray[np.float64]
    last_seen: NDArray[np.int64]

    def __post_init__(self) -> None:
        arrays: dict[str, tuple[NDArray[Any], tuple[int, ...]]] = {
            "means": (self.means, (3,)),
            "colors": (self.colors, (3,)),
            "scales": (self.scales, (3,)),
            "opacities": (self.opacities, ()),
            "confidences": (self.confidences, ()),
            "last_seen": (self.last_seen, ()),
        }
        count = int(np.asarray(self.means).shape[0]) if np.asarray(self.means).ndim else 0
        for name, (value, tail) in arrays.items():
            if np.asarray(value).shape != (count, *tail):
                raise ValueError(
                    f"{name} has invalid shape {np.asarray(value).shape} for {count} splats."
                )
        if np.asarray(self.colors).dtype != np.uint8:
            raise ValueError("colors must use uint8.")
        for name in ("means", "scales", "opacities", "confidences"):
            if not np.all(np.isfinite(np.asarray(getattr(self, name)))):
                raise ValueError(f"{name} contains NaN or infinity.")
        if np.any(np.asarray(self.scales) <= 0):
            raise ValueError("scales must be positive.")
        if np.any((np.asarray(self.opacities) < 0) | (np.asarray(self.opacities) > 1)):
            raise ValueError("opacities must be in [0, 1].")

    @property
    def count(self) -> int:
        return int(self.means.shape[0])

    @classmethod
    def empty(cls) -> GaussianCloud:
        return cls(
            means=np.empty((0, 3), dtype=np.float64),
            colors=np.empty((0, 3), dtype=np.uint8),
            scales=np.empty((0, 3), dtype=np.float64),
            opacities=np.empty((0,), dtype=np.float64),
            confidences=np.empty((0,), dtype=np.float64),
            last_seen=np.empty((0,), dtype=np.int64),
        )

    def select(self, mask: NDArray[np.bool_]) -> GaussianCloud:
        selected = np.asarray(mask, dtype=bool)
        if selected.shape != (self.count,):
            raise ValueError("Selection mask length must match the cloud.")
        return GaussianCloud(
            self.means[selected],
            self.colors[selected],
            self.scales[selected],
            self.opacities[selected],
            self.confidences[selected],
            self.last_seen[selected],
        )


@dataclass(frozen=True)
class IntegrationStats:
    step: int
    valid_pixels: int
    created: int
    merged: int
    pruned: int
    total: int


@dataclass(frozen=True)
class RenderResult:
    rgb: NDArray[np.uint8]
    depth: NDArray[np.float32]
    alpha: NDArray[np.float32]

    @property
    def coverage(self) -> float:
        return float(np.mean(self.alpha > 0.05))


@dataclass(frozen=True)
class RaycastResult:
    hit: NDArray[np.bool_]
    distance: NDArray[np.float64]
    points: NDArray[np.float64]
    occupancy: NDArray[np.float64]


class SpaceState(str, Enum):
    OCCUPIED = "occupied"
    FREE = "free"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class SpaceQuery:
    surface_score: NDArray[np.float64]
    log_odds: NDArray[np.float64]
    observed: NDArray[np.bool_]
    state: NDArray[np.object_]
