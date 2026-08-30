"""Incremental Gaussian scene memory, CPU renderer, and spatial queries."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from splatguard.evidence import EvidenceGrid, EvidenceGridConfig
from splatguard.geometry import CameraIntrinsics, backproject_rgbd, project_points
from splatguard.model import (
    GaussianCloud,
    IntegrationStats,
    RaycastResult,
    RenderResult,
    SpaceQuery,
    SpaceState,
)


@dataclass(frozen=True)
class SplatMapConfig:
    voxel_size: float = 0.05
    sample_stride: int = 3
    min_depth: float = 0.15
    max_depth: float = 8.0
    scale_multiplier: float = 1.35
    min_scale: float = 0.008
    max_scale: float = 0.12
    initial_opacity: float = 0.62
    confidence_gain: float = 0.25
    decay_after_steps: int = 30
    decay_rate: float = 0.985
    prune_confidence: float = 0.05
    max_gaussians: int = 50_000
    evidence_voxel_size: float = 0.10
    free_log_odds_update: float = -0.35
    occupied_log_odds_update: float = 0.85
    max_ray_steps: int = 80
    max_evidence_voxels: int = 200_000

    def __post_init__(self) -> None:
        positive = (
            self.voxel_size,
            self.min_depth,
            self.max_depth,
            self.scale_multiplier,
            self.min_scale,
            self.max_scale,
            self.evidence_voxel_size,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("Map scale and depth parameters must be positive.")
        if self.sample_stride < 1 or self.max_gaussians < 1:
            raise ValueError("sample_stride and max_gaussians must be positive.")
        if self.max_ray_steps < 1 or self.max_evidence_voxels < 1:
            raise ValueError("Evidence-grid limits must be positive.")
        if self.min_depth >= self.max_depth or self.min_scale > self.max_scale:
            raise ValueError("Minimum thresholds must be smaller than maximum thresholds.")
        unit = (self.initial_opacity, self.confidence_gain, self.decay_rate)
        if any(value <= 0 or value > 1 for value in unit):
            raise ValueError("Opacity, confidence gain, and decay rate must be in (0, 1].")


class SplatMap:
    """A bounded Gaussian-surfel map designed for robot-side read/write queries.

    This is a geometric CPU reference, not a photometrically optimized 3DGS trainer.
    """

    schema_version = 1

    def __init__(
        self,
        config: SplatMapConfig | None = None,
        cloud: GaussianCloud | None = None,
        evidence: EvidenceGrid | None = None,
        *,
        step: int = 0,
    ) -> None:
        self.config = config or SplatMapConfig()
        self.cloud = cloud or GaussianCloud.empty()
        self.evidence = evidence or EvidenceGrid(
            EvidenceGridConfig(
                voxel_size=self.config.evidence_voxel_size,
                free_update=self.config.free_log_odds_update,
                occupied_update=self.config.occupied_log_odds_update,
                max_ray_steps=self.config.max_ray_steps,
                max_voxels=self.config.max_evidence_voxels,
            )
        )
        self.step = step
        self._decayed_until = step
        self._voxel_index: dict[tuple[int, int, int], int] = {}
        self._rebuild_index()

    def _voxel_keys(self, points: NDArray[np.floating]) -> NDArray[np.int64]:
        return np.floor(np.asarray(points) / self.config.voxel_size).astype(np.int64)

    def _rebuild_index(self) -> None:
        self._voxel_index = {
            (int(key[0]), int(key[1]), int(key[2])): index
            for index, key in enumerate(self._voxel_keys(self.cloud.means))
        }

    def integrate(
        self,
        rgb: NDArray[np.uint8],
        depth: NDArray[np.floating],
        intrinsics: CameraIntrinsics,
        pose_world_camera: NDArray[np.floating],
        *,
        step: int | None = None,
    ) -> IntegrationStats:
        """Fuse one posed RGB-D frame using confidence-weighted voxel merging."""
        next_step = self.step + 1 if step is None else int(step)
        if next_step < self.step:
            raise ValueError("Integration step cannot move backwards.")
        points, colors, source_depth = backproject_rgbd(
            rgb,
            depth,
            intrinsics,
            pose_world_camera,
            stride=self.config.sample_stride,
            min_depth=self.config.min_depth,
            max_depth=self.config.max_depth,
        )
        if points.shape[0] == 0:
            self.step = next_step
            return IntegrationStats(next_step, 0, 0, 0, 0, self.cloud.count)

        keys = self._voxel_keys(points)
        unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        aggregate_points = np.empty((len(unique_keys), 3), dtype=np.float64)
        aggregate_colors = np.empty((len(unique_keys), 3), dtype=np.float64)
        aggregate_scales = np.empty((len(unique_keys), 3), dtype=np.float64)
        aggregate_weights = np.empty((len(unique_keys),), dtype=np.float64)
        focal = (intrinsics.fx + intrinsics.fy) / 2
        for group in range(len(unique_keys)):
            member = inverse == group
            aggregate_points[group] = np.mean(points[member], axis=0)
            aggregate_colors[group] = np.mean(colors[member].astype(np.float64), axis=0)
            footprint = (
                float(np.median(source_depth[member]))
                * self.config.sample_stride
                / focal
                * self.config.scale_multiplier
            )
            scale = float(np.clip(footprint, self.config.min_scale, self.config.max_scale))
            aggregate_scales[group] = scale
            aggregate_weights[group] = float(np.count_nonzero(member))

        camera_origin = np.asarray(pose_world_camera, dtype=np.float64)[:3, 3]
        self.evidence.integrate_rays(camera_origin, aggregate_points)

        means = self.cloud.means.copy()
        cloud_colors = self.cloud.colors.astype(np.float64)
        scales = self.cloud.scales.copy()
        opacities = self.cloud.opacities.copy()
        confidences = self.cloud.confidences.copy()
        last_seen = self.cloud.last_seen.copy()
        new_means: list[NDArray[np.float64]] = []
        new_colors: list[NDArray[np.float64]] = []
        new_scales: list[NDArray[np.float64]] = []
        new_confidences: list[float] = []
        created = 0
        merged = 0

        for group, raw_key in enumerate(unique_keys):
            key = (int(raw_key[0]), int(raw_key[1]), int(raw_key[2]))
            existing = self._voxel_index.get(key)
            evidence = min(1.0, aggregate_weights[group] * self.config.confidence_gain)
            if existing is None:
                new_means.append(aggregate_points[group])
                new_colors.append(aggregate_colors[group])
                new_scales.append(aggregate_scales[group])
                new_confidences.append(evidence)
                created += 1
                continue
            old_weight = max(confidences[existing], 1e-6)
            total_weight = old_weight + evidence
            means[existing] = (
                means[existing] * old_weight + aggregate_points[group] * evidence
            ) / total_weight
            cloud_colors[existing] = (
                cloud_colors[existing] * old_weight + aggregate_colors[group] * evidence
            ) / total_weight
            scales[existing] = (
                scales[existing] * old_weight + aggregate_scales[group] * evidence
            ) / total_weight
            confidences[existing] = min(1.0, confidences[existing] + evidence)
            opacities[existing] = 1 - (1 - opacities[existing]) * (
                1 - self.config.initial_opacity * evidence
            )
            last_seen[existing] = next_step
            merged += 1

        if new_means:
            count = len(new_means)
            means = np.vstack((means, np.asarray(new_means)))
            cloud_colors = np.vstack((cloud_colors, np.asarray(new_colors)))
            scales = np.vstack((scales, np.asarray(new_scales)))
            opacities = np.concatenate(
                (opacities, np.full(count, self.config.initial_opacity, dtype=np.float64))
            )
            confidences = np.concatenate((confidences, np.asarray(new_confidences)))
            last_seen = np.concatenate((last_seen, np.full(count, next_step, dtype=np.int64)))

        self.cloud = GaussianCloud(
            means=means,
            colors=np.clip(np.rint(cloud_colors), 0, 255).astype(np.uint8),
            scales=scales,
            opacities=np.clip(opacities, 0, 1),
            confidences=confidences,
            last_seen=last_seen,
        )
        self.step = next_step
        before_budget = self.cloud.count
        self._enforce_budget()
        pruned = before_budget - self.cloud.count
        self._rebuild_index()
        return IntegrationStats(
            next_step, int(points.shape[0]), created, merged, pruned, self.cloud.count
        )

    def _enforce_budget(self) -> None:
        excess = self.cloud.count - self.config.max_gaussians
        if excess <= 0:
            return
        priority = self.cloud.confidences * self.cloud.opacities
        stable_index = np.arange(self.cloud.count)
        ranked = np.lexsort((stable_index, self.cloud.last_seen, priority))
        keep_indices = ranked[excess:]
        mask = np.zeros(self.cloud.count, dtype=bool)
        mask[keep_indices] = True
        self.cloud = self.cloud.select(mask)

    def decay(self, current_step: int | None = None) -> int:
        """Decay splats that have not been observed recently; return affected count."""
        target = self.step if current_step is None else int(current_step)
        if target < self._decayed_until:
            raise ValueError("Decay step cannot move backwards.")
        age_start = np.maximum(
            self._decayed_until, self.cloud.last_seen + self.config.decay_after_steps
        )
        elapsed = np.maximum(0, target - age_start)
        affected = int(np.count_nonzero(elapsed > 0))
        if affected:
            factor = np.power(self.config.decay_rate, elapsed)
            self.cloud = GaussianCloud(
                self.cloud.means,
                self.cloud.colors,
                self.cloud.scales,
                np.clip(self.cloud.opacities * factor, 0, 1),
                self.cloud.confidences * factor,
                self.cloud.last_seen,
            )
        self._decayed_until = target
        self.step = max(self.step, target)
        return affected

    def prune(self, *, min_confidence: float | None = None, max_age: int | None = None) -> int:
        """Remove low-confidence or old splats and return the removed count."""
        threshold = self.config.prune_confidence if min_confidence is None else min_confidence
        if threshold < 0 or (max_age is not None and max_age < 0):
            raise ValueError("Prune thresholds must be non-negative.")
        keep = self.cloud.confidences >= threshold
        if max_age is not None:
            keep &= (self.step - self.cloud.last_seen) <= max_age
        removed = self.cloud.count - int(np.count_nonzero(keep))
        if removed:
            self.cloud = self.cloud.select(keep)
            self._rebuild_index()
        return removed

    @property
    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        if self.cloud.count == 0:
            return None
        return np.min(self.cloud.means - self.cloud.scales * 3, axis=0), np.max(
            self.cloud.means + self.cloud.scales * 3, axis=0
        )

    def query_occupancy(
        self,
        points_world: NDArray[np.floating],
        *,
        chunk_size: int = 512,
    ) -> NDArray[np.float64]:
        """Return a Gaussian influence proxy in [0, 1], not collision probability."""
        points = np.asarray(points_world, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Query points must have shape [N, 3].")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        if self.cloud.count == 0:
            return np.zeros(points.shape[0], dtype=np.float64)
        result = np.empty(points.shape[0], dtype=np.float64)
        safe_scales = np.maximum(self.cloud.scales, self.config.min_scale)
        strengths = self.cloud.opacities * self.cloud.confidences
        for start in range(0, len(points), chunk_size):
            query = points[start : start + chunk_size]
            delta = (query[:, None, :] - self.cloud.means[None, :, :]) / safe_scales[None, :, :]
            influence = np.exp(-0.5 * np.sum(delta * delta, axis=2)) * strengths[None, :]
            result[start : start + len(query)] = np.clip(np.max(influence, axis=1), 0, 1)
        return result

    def query_space(
        self,
        points_world: NDArray[np.floating],
        *,
        occupied_surface_threshold: float = 0.25,
        occupied_log_odds_threshold: float = 0.70,
        free_log_odds_threshold: float = -0.35,
    ) -> SpaceQuery:
        """Classify explicit occupied/free/unknown evidence without conflating unknown with free."""
        if not 0 <= occupied_surface_threshold <= 1:
            raise ValueError("Surface threshold must be in [0, 1].")
        surface = self.query_occupancy(points_world)
        log_odds, observed = self.evidence.query(points_world)
        occupied = (surface >= occupied_surface_threshold) | (
            observed & (log_odds >= occupied_log_odds_threshold)
        )
        free = observed & (log_odds <= free_log_odds_threshold) & ~occupied
        state = np.empty(surface.shape, dtype=object)
        state.fill(SpaceState.UNKNOWN.value)
        state[free] = SpaceState.FREE.value
        state[occupied] = SpaceState.OCCUPIED.value
        return SpaceQuery(surface, log_odds, observed, state)

    def occupancy_grid(
        self,
        x_range: tuple[float, float],
        z_range: tuple[float, float],
        *,
        y: float = 0.5,
        resolution: float = 0.05,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if resolution <= 0 or x_range[0] >= x_range[1] or z_range[0] >= z_range[1]:
            raise ValueError("Grid ranges and resolution are invalid.")
        xs = np.arange(x_range[0], x_range[1] + resolution / 2, resolution)
        zs = np.arange(z_range[0], z_range[1] + resolution / 2, resolution)
        zz, xx = np.meshgrid(zs, xs, indexing="ij")
        points = np.column_stack((xx.reshape(-1), np.full(xx.size, y), zz.reshape(-1)))
        occupancy = self.query_occupancy(points).reshape(zz.shape)
        return xs, zs, occupancy

    def raycast(
        self,
        origins: NDArray[np.floating],
        directions: NDArray[np.floating],
        *,
        max_distance: float = 5.0,
        step_size: float = 0.05,
        threshold: float = 0.25,
    ) -> RaycastResult:
        starts = np.asarray(origins, dtype=np.float64)
        rays = np.asarray(directions, dtype=np.float64)
        if starts.ndim != 2 or starts.shape[1] != 3 or rays.shape != starts.shape:
            raise ValueError("Origins and directions must both have shape [R, 3].")
        if max_distance <= 0 or step_size <= 0 or not 0 <= threshold <= 1:
            raise ValueError("Raycast distance, step, or threshold is invalid.")
        norms = np.linalg.norm(rays, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Ray directions cannot be zero.")
        rays = rays / norms
        distances = np.arange(0, max_distance + step_size / 2, step_size)
        samples = starts[:, None, :] + rays[:, None, :] * distances[None, :, None]
        occupancy = self.query_occupancy(samples.reshape(-1, 3)).reshape(len(starts), -1)
        above = occupancy >= threshold
        hit = np.any(above, axis=1)
        first = np.argmax(above, axis=1)
        selected_distance = np.where(hit, distances[first], max_distance)
        selected_occupancy = np.where(hit, occupancy[np.arange(len(starts)), first], 0.0)
        points = starts + rays * selected_distance[:, None]
        return RaycastResult(hit, selected_distance, points, selected_occupancy)

    def render(
        self,
        intrinsics: CameraIntrinsics,
        pose_world_camera: NDArray[np.floating],
        *,
        background: tuple[int, int, int] = (8, 13, 20),
        max_splats: int = 20_000,
        max_radius_px: int = 24,
    ) -> RenderResult:
        """Render an approximate anisotropic splat image on CPU."""
        height, width = intrinsics.height, intrinsics.width
        base = np.empty((height, width, 3), dtype=np.float64)
        base[:] = background
        alpha = np.zeros((height, width), dtype=np.float64)
        depth_premultiplied = np.zeros((height, width), dtype=np.float64)
        if self.cloud.count == 0:
            return RenderResult(
                base.astype(np.uint8),
                depth_premultiplied.astype(np.float32),
                alpha.astype(np.float32),
            )
        uv, depths, front = project_points(self.cloud.means, intrinsics, pose_world_camera)
        visible = front & (uv[:, 0] >= -max_radius_px) & (uv[:, 0] < width + max_radius_px)
        visible &= (uv[:, 1] >= -max_radius_px) & (uv[:, 1] < height + max_radius_px)
        indices = np.flatnonzero(visible)
        if len(indices) > max_splats:
            priority = self.cloud.confidences[indices] * self.cloud.opacities[indices]
            indices = indices[np.argpartition(priority, -max_splats)[-max_splats:]]
        indices = indices[np.argsort(depths[indices])[::-1]]
        for index in indices:
            z = depths[index]
            scale_x = self.cloud.scales[index, 0] * intrinsics.fx / z
            scale_y = self.cloud.scales[index, 1] * intrinsics.fy / z
            sigma_x = float(np.clip(scale_x, 0.5, max_radius_px / 3))
            sigma_y = float(np.clip(scale_y, 0.5, max_radius_px / 3))
            radius_x = max(1, min(max_radius_px, int(np.ceil(sigma_x * 3))))
            radius_y = max(1, min(max_radius_px, int(np.ceil(sigma_y * 3))))
            center_x, center_y = uv[index]
            left = max(0, int(np.floor(center_x)) - radius_x)
            right = min(width, int(np.floor(center_x)) + radius_x + 1)
            top = max(0, int(np.floor(center_y)) - radius_y)
            bottom = min(height, int(np.floor(center_y)) + radius_y + 1)
            if left >= right or top >= bottom:
                continue
            yy, xx = np.mgrid[top:bottom, left:right]
            exponent = -0.5 * (((xx - center_x) / sigma_x) ** 2 + ((yy - center_y) / sigma_y) ** 2)
            local_alpha = np.exp(exponent) * self.cloud.opacities[index]
            local_alpha = np.clip(local_alpha, 0, 0.995)
            patch = base[top:bottom, left:right]
            patch[:] = (
                patch * (1 - local_alpha[..., None])
                + self.cloud.colors[index] * local_alpha[..., None]
            )
            depth_patch = depth_premultiplied[top:bottom, left:right]
            depth_patch[:] = depth_patch * (1 - local_alpha) + z * local_alpha
            alpha_patch = alpha[top:bottom, left:right]
            alpha_patch[:] = alpha_patch + (1 - alpha_patch) * local_alpha
        depth = np.divide(
            depth_premultiplied,
            alpha,
            out=np.zeros_like(depth_premultiplied),
            where=alpha > 1e-6,
        )
        return RenderResult(
            np.clip(np.rint(base), 0, 255).astype(np.uint8),
            depth.astype(np.float32),
            alpha.astype(np.float32),
        )

    def save(self, path: str | Path) -> None:
        metadata = json.dumps(
            {
                "schema_version": self.schema_version,
                "step": self.step,
                "config": asdict(self.config),
            }
        )
        evidence_keys, evidence_values = self.evidence.arrays()
        payload: dict[str, Any] = {
            "metadata": np.asarray(metadata),
            "means": self.cloud.means,
            "colors": self.cloud.colors,
            "scales": self.cloud.scales,
            "opacities": self.cloud.opacities,
            "confidences": self.cloud.confidences,
            "last_seen": self.cloud.last_seen,
            "evidence_keys": evidence_keys,
            "evidence_values": evidence_values,
        }
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> SplatMap:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            if metadata.get("schema_version") != cls.schema_version:
                raise ValueError("Unsupported SplatGuard map schema.")
            cloud = GaussianCloud(
                means=np.asarray(archive["means"], dtype=np.float64),
                colors=np.asarray(archive["colors"], dtype=np.uint8),
                scales=np.asarray(archive["scales"], dtype=np.float64),
                opacities=np.asarray(archive["opacities"], dtype=np.float64),
                confidences=np.asarray(archive["confidences"], dtype=np.float64),
                last_seen=np.asarray(archive["last_seen"], dtype=np.int64),
            )
            config = SplatMapConfig(**metadata["config"])
            evidence = EvidenceGrid.from_arrays(
                np.asarray(archive["evidence_keys"], dtype=np.int64),
                np.asarray(archive["evidence_values"], dtype=np.float64),
                EvidenceGridConfig(
                    voxel_size=config.evidence_voxel_size,
                    free_update=config.free_log_odds_update,
                    occupied_update=config.occupied_log_odds_update,
                    max_ray_steps=config.max_ray_steps,
                    max_voxels=config.max_evidence_voxels,
                ),
            )
        return cls(config, cloud, evidence, step=int(metadata["step"]))

    def export_ply(self, path: str | Path) -> None:
        """Export an ASCII PLY with robot-memory attributes."""
        output = Path(path)
        header = [
            "ply",
            "format ascii 1.0",
            f"element vertex {self.cloud.count}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property float scale_x",
            "property float scale_y",
            "property float scale_z",
            "property float opacity",
            "property float confidence",
            "property int last_seen",
            "end_header",
        ]
        with output.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(header) + "\n")
            for index in range(self.cloud.count):
                mean = self.cloud.means[index]
                color = self.cloud.colors[index]
                scale = self.cloud.scales[index]
                handle.write(
                    f"{mean[0]:.7g} {mean[1]:.7g} {mean[2]:.7g} "
                    f"{int(color[0])} {int(color[1])} {int(color[2])} "
                    f"{scale[0]:.7g} {scale[1]:.7g} {scale[2]:.7g} "
                    f"{self.cloud.opacities[index]:.7g} "
                    f"{self.cloud.confidences[index]:.7g} {int(self.cloud.last_seen[index])}\n"
                )
