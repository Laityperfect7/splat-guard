"""Sparse ray-evidence grid that keeps unknown distinct from free space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EvidenceGridConfig:
    voxel_size: float = 0.10
    free_update: float = -0.35
    occupied_update: float = 0.85
    min_log_odds: float = -3.0
    max_log_odds: float = 3.0
    max_ray_steps: int = 80
    max_voxels: int = 200_000

    def __post_init__(self) -> None:
        if self.voxel_size <= 0 or self.max_ray_steps < 1 or self.max_voxels < 1:
            raise ValueError("Evidence-grid scale and capacity must be positive.")
        if self.free_update >= 0 or self.occupied_update <= 0:
            raise ValueError("Free evidence must be negative and occupied evidence positive.")
        if self.min_log_odds >= self.max_log_odds:
            raise ValueError("Evidence log-odds limits are invalid.")


class EvidenceGrid:
    def __init__(
        self,
        config: EvidenceGridConfig | None = None,
        cells: dict[tuple[int, int, int], float] | None = None,
    ) -> None:
        self.config = config or EvidenceGridConfig()
        self.cells = dict(cells or {})
        self._enforce_budget()

    def _key(self, point: NDArray[np.floating]) -> tuple[int, int, int]:
        raw = np.floor(np.asarray(point, dtype=np.float64) / self.config.voxel_size).astype(int)
        return int(raw[0]), int(raw[1]), int(raw[2])

    def _update(self, key: tuple[int, int, int], delta: float) -> None:
        value = self.cells.get(key, 0.0) + delta
        self.cells[key] = float(np.clip(value, self.config.min_log_odds, self.config.max_log_odds))

    def integrate_rays(
        self,
        origin_world: NDArray[np.floating],
        endpoints_world: NDArray[np.floating],
    ) -> tuple[int, int]:
        """Add free evidence before each surface and occupied evidence at its endpoint."""
        origin = np.asarray(origin_world, dtype=np.float64)
        endpoints = np.asarray(endpoints_world, dtype=np.float64)
        if origin.shape != (3,) or endpoints.ndim != 2 or endpoints.shape[1] != 3:
            raise ValueError("Ray origin must be [3] and endpoints [N, 3].")
        free_updates = 0
        occupied_updates = 0
        for endpoint in endpoints:
            ray = endpoint - origin
            distance = float(np.linalg.norm(ray))
            if not np.isfinite(distance) or distance <= self.config.voxel_size:
                continue
            direction = ray / distance
            steps = min(
                self.config.max_ray_steps,
                max(1, int(np.floor(distance / self.config.voxel_size)) - 1),
            )
            sample_distances = np.linspace(
                self.config.voxel_size,
                max(self.config.voxel_size, distance - self.config.voxel_size),
                steps,
            )
            free_keys = {self._key(origin + direction * value) for value in sample_distances}
            endpoint_key = self._key(endpoint)
            free_keys.discard(endpoint_key)
            for key in free_keys:
                self._update(key, self.config.free_update)
            self._update(endpoint_key, self.config.occupied_update)
            free_updates += len(free_keys)
            occupied_updates += 1
        self._enforce_budget()
        return free_updates, occupied_updates

    def _enforce_budget(self) -> None:
        excess = len(self.cells) - self.config.max_voxels
        if excess <= 0:
            return
        ranked = sorted(self.cells, key=lambda key: (abs(self.cells[key]), key))
        for key in ranked[:excess]:
            del self.cells[key]

    def query(
        self, points_world: NDArray[np.floating]
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        points = np.asarray(points_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Evidence queries must have shape [N, 3].")
        values = np.zeros(points.shape[0], dtype=np.float64)
        observed = np.zeros(points.shape[0], dtype=bool)
        for index, point in enumerate(points):
            key = self._key(point)
            if key in self.cells:
                values[index] = self.cells[key]
                observed[index] = True
        return values, observed

    def arrays(self) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        if not self.cells:
            return np.empty((0, 3), dtype=np.int64), np.empty((0,), dtype=np.float64)
        keys = np.asarray(sorted(self.cells), dtype=np.int64)
        values = np.asarray([self.cells[(int(key[0]), int(key[1]), int(key[2]))] for key in keys])
        return keys, values

    @classmethod
    def from_arrays(
        cls,
        keys: NDArray[np.integer],
        values: NDArray[np.floating],
        config: EvidenceGridConfig | None = None,
    ) -> EvidenceGrid:
        key_array = np.asarray(keys, dtype=np.int64)
        value_array = np.asarray(values, dtype=np.float64)
        if key_array.ndim != 2 or key_array.shape[1] != 3 or value_array.shape != (len(key_array),):
            raise ValueError("Serialized evidence arrays have invalid shapes.")
        cells = {
            (int(key[0]), int(key[1]), int(key[2])): float(value)
            for key, value in zip(key_array, value_array, strict=True)
        }
        return cls(config, cells)
