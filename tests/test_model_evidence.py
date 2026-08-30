import numpy as np
import pytest

from splatguard.evidence import EvidenceGrid, EvidenceGridConfig
from splatguard.model import GaussianCloud, RenderResult


def cloud(count: int = 2) -> GaussianCloud:
    return GaussianCloud(
        means=np.zeros((count, 3)),
        colors=np.zeros((count, 3), dtype=np.uint8),
        scales=np.full((count, 3), 0.1),
        opacities=np.full(count, 0.5),
        confidences=np.full(count, 0.8),
        last_seen=np.zeros(count, dtype=np.int64),
    )


def test_gaussian_cloud_validation_and_selection() -> None:
    item = cloud()
    assert item.count == 2
    selected = item.select(np.asarray([True, False]))
    assert selected.count == 1
    assert GaussianCloud.empty().count == 0
    with pytest.raises(ValueError, match="mask"):
        item.select(np.asarray([True]))
    with pytest.raises(ValueError, match="invalid shape"):
        GaussianCloud(
            np.zeros((2, 3)),
            np.zeros((1, 3), dtype=np.uint8),
            np.ones((2, 3)),
            np.ones(2),
            np.ones(2),
            np.zeros(2, dtype=np.int64),
        )
    with pytest.raises(ValueError, match="uint8"):
        GaussianCloud(
            np.zeros((1, 3)),
            np.zeros((1, 3)),
            np.ones((1, 3)),
            np.ones(1),
            np.ones(1),
            np.zeros(1, dtype=np.int64),
        )
    with pytest.raises(ValueError, match="positive"):
        GaussianCloud(
            np.zeros((1, 3)),
            np.zeros((1, 3), dtype=np.uint8),
            np.zeros((1, 3)),
            np.ones(1),
            np.ones(1),
            np.zeros(1, dtype=np.int64),
        )


def test_render_coverage() -> None:
    result = RenderResult(
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.zeros((2, 2), dtype=np.float32),
        np.asarray([[0.1, 0.0], [0.2, 0.0]], dtype=np.float32),
    )
    assert result.coverage == 0.5


def test_evidence_grid_marks_free_occupied_and_unknown() -> None:
    grid = EvidenceGrid(EvidenceGridConfig(voxel_size=0.25, max_ray_steps=20))
    free_count, occupied_count = grid.integrate_rays(
        np.asarray([0.0, 0.0, 0.0]), np.asarray([[0.0, 0.0, 1.0]])
    )
    assert free_count > 0 and occupied_count == 1
    values, observed = grid.query(np.asarray([[0, 0, 0.5], [0, 0, 1.0], [4, 4, 4]]))
    assert values[0] < 0
    assert values[1] > 0
    assert not observed[2]
    keys, stored = grid.arrays()
    restored = EvidenceGrid.from_arrays(keys, stored, grid.config)
    assert restored.cells == grid.cells


def test_evidence_grid_budget_and_validation() -> None:
    config = EvidenceGridConfig(voxel_size=0.1, max_voxels=3, max_ray_steps=5)
    grid = EvidenceGrid(config)
    grid.integrate_rays(np.zeros(3), np.asarray([[0, 0, 1.0], [1.0, 0, 0]]))
    assert len(grid.cells) <= 3
    with pytest.raises(ValueError, match="capacity"):
        EvidenceGridConfig(voxel_size=0)
    with pytest.raises(ValueError, match="negative"):
        EvidenceGridConfig(free_update=0.1)
    with pytest.raises(ValueError, match="limits"):
        EvidenceGridConfig(min_log_odds=2, max_log_odds=1)
    with pytest.raises(ValueError, match="origin"):
        grid.integrate_rays(np.zeros(2), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="shape"):
        grid.query(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="shapes"):
        EvidenceGrid.from_arrays(np.zeros((2, 2)), np.zeros(2))
