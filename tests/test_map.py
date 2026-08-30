from pathlib import Path

import numpy as np
import pytest

from splatguard.context import VLAContextBuilder
from splatguard.geometry import CameraIntrinsics
from splatguard.map import SplatMap, SplatMapConfig
from splatguard.model import SpaceState


def simple_frame() -> tuple[np.ndarray, np.ndarray, CameraIntrinsics]:
    intrinsics = CameraIntrinsics(8, 6, 8, 8, 3.5, 2.5)
    rgb = np.full((6, 8, 3), [200, 50, 25], dtype=np.uint8)
    depth = np.full((6, 8), 2.0, dtype=np.float32)
    return rgb, depth, intrinsics


def test_integrate_creates_then_merges_gaussians() -> None:
    rgb, depth, intrinsics = simple_frame()
    splat_map = SplatMap(SplatMapConfig(sample_stride=1, voxel_size=0.2))
    first = splat_map.integrate(rgb, depth, intrinsics, np.eye(4), step=1)
    second = splat_map.integrate(rgb, depth, intrinsics, np.eye(4), step=2)
    assert first.created > 0
    assert second.merged == first.created
    assert second.total == first.total
    assert len(splat_map.evidence.cells) > 0
    assert splat_map.bounds is not None


def test_integrate_empty_and_rejects_backwards_step() -> None:
    rgb, depth, intrinsics = simple_frame()
    splat_map = SplatMap()
    empty = splat_map.integrate(rgb, np.zeros_like(depth), intrinsics, np.eye(4), step=2)
    assert empty.valid_pixels == 0 and empty.total == 0
    with pytest.raises(ValueError, match="backwards"):
        splat_map.integrate(rgb, depth, intrinsics, np.eye(4), step=1)


def test_budget_decay_and_prune() -> None:
    rgb, depth, intrinsics = simple_frame()
    config = SplatMapConfig(
        sample_stride=1,
        voxel_size=0.05,
        max_gaussians=5,
        decay_after_steps=1,
        decay_rate=0.5,
    )
    splat_map = SplatMap(config)
    stats = splat_map.integrate(rgb, depth, intrinsics, np.eye(4), step=1)
    assert stats.total <= 5 and stats.pruned > 0
    before = splat_map.cloud.confidences.copy()
    assert splat_map.decay(4) > 0
    assert np.all(splat_map.cloud.confidences < before)
    assert (
        splat_map.prune(min_confidence=1.0) == splat_map.cloud.count or splat_map.cloud.count == 0
    )
    with pytest.raises(ValueError, match="backwards"):
        splat_map.decay(3)
    with pytest.raises(ValueError, match="non-negative"):
        splat_map.prune(min_confidence=-1)


def test_space_query_keeps_unknown_distinct() -> None:
    rgb, depth, intrinsics = simple_frame()
    splat_map = SplatMap(SplatMapConfig(sample_stride=1, voxel_size=0.2, evidence_voxel_size=0.2))
    splat_map.integrate(rgb, depth, intrinsics, np.eye(4), step=1)
    query = splat_map.query_space(np.asarray([[0, 0, 2.0], [0, 0, 1.0], [9, 9, 9]]))
    assert list(query.state) == [
        SpaceState.OCCUPIED.value,
        SpaceState.FREE.value,
        SpaceState.UNKNOWN.value,
    ]
    assert not query.observed[2]
    with pytest.raises(ValueError, match="Surface"):
        splat_map.query_space(np.zeros((1, 3)), occupied_surface_threshold=2)


def test_occupancy_grid_and_query_validation() -> None:
    splat_map = SplatMap()
    assert np.array_equal(splat_map.query_occupancy(np.zeros((2, 3))), [0, 0])
    xs, zs, occupancy = splat_map.occupancy_grid((-1, 1), (0, 2), resolution=0.5)
    assert occupancy.shape == (len(zs), len(xs))
    with pytest.raises(ValueError, match="shape"):
        splat_map.query_occupancy(np.zeros((1, 2)))
    with pytest.raises(ValueError, match="chunk"):
        splat_map.query_occupancy(np.zeros((1, 3)), chunk_size=0)
    with pytest.raises(ValueError, match="Grid"):
        splat_map.occupancy_grid((1, -1), (0, 1))


def test_raycast_hit_and_miss() -> None:
    rgb, depth, intrinsics = simple_frame()
    splat_map = SplatMap(SplatMapConfig(sample_stride=1, voxel_size=0.2))
    splat_map.integrate(rgb, depth, intrinsics, np.eye(4), step=1)
    result = splat_map.raycast(
        np.asarray([[0, 0, 0], [0, 0, 0]], dtype=float),
        np.asarray([[0, 0, 1], [0, 1, 0]], dtype=float),
        max_distance=3,
        step_size=0.1,
        threshold=0.03,
    )
    assert result.hit.tolist() == [True, False]
    assert result.distance[0] < 3
    with pytest.raises(ValueError, match="shape"):
        splat_map.raycast(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="zero"):
        splat_map.raycast(np.zeros((1, 3)), np.zeros((1, 3)))


def test_render_empty_and_populated_map() -> None:
    rgb, depth, intrinsics = simple_frame()
    empty = SplatMap().render(intrinsics, np.eye(4))
    assert empty.coverage == 0
    splat_map = SplatMap(SplatMapConfig(sample_stride=1, voxel_size=0.2))
    splat_map.integrate(rgb, depth, intrinsics, np.eye(4), step=1)
    rendered = splat_map.render(intrinsics, np.eye(4))
    assert rendered.rgb.shape == rgb.shape
    assert rendered.coverage > 0.5
    assert np.max(rendered.depth) > 1


def test_roundtrip_ply_and_context(tmp_path: Path) -> None:
    rgb, depth, intrinsics = simple_frame()
    splat_map = SplatMap(SplatMapConfig(sample_stride=1, voxel_size=0.2))
    splat_map.integrate(rgb, depth, intrinsics, np.eye(4), step=1)
    native = tmp_path / "map.npz"
    ply = tmp_path / "map.ply"
    splat_map.save(native)
    splat_map.export_ply(ply)
    restored = SplatMap.load(native)
    assert restored.cloud.count == splat_map.cloud.count
    assert restored.evidence.cells == splat_map.evidence.cells
    assert f"element vertex {splat_map.cloud.count}" in ply.read_text(encoding="utf-8")
    builder = VLAContextBuilder(restored, intrinsics)
    context = builder.build(np.eye(4), current_rgb=rgb, instruction="move")
    assert set(context.images) == {"current", "memory_center", "memory_left", "memory_right"}
    assert context.summary()["instruction"] == "move"
    observation = builder.as_observation(context)
    assert observation["prompt"] == "move"
    assert "observation.images.memory_center" in observation


def test_map_config_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        SplatMapConfig(voxel_size=0)
    with pytest.raises(ValueError, match="limits"):
        SplatMapConfig(max_ray_steps=0)
    with pytest.raises(ValueError, match="Minimum"):
        SplatMapConfig(min_depth=2, max_depth=1)
    with pytest.raises(ValueError, match="Opacity"):
        SplatMapConfig(initial_opacity=0)
