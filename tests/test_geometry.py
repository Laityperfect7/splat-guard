import numpy as np
import pytest

from splatguard.geometry import (
    CameraIntrinsics,
    backproject_rgbd,
    invert_pose,
    project_points,
    transform_points,
    validate_pose,
    yaw_pose,
)


def test_intrinsics_matrix_scaling_and_roundtrip() -> None:
    intrinsics = CameraIntrinsics(4, 2, 2, 2, 1.5, 0.5)
    assert np.array_equal(intrinsics.matrix, [[2, 0, 1.5], [0, 2, 0.5], [0, 0, 1]])
    scaled = intrinsics.scaled(8, 4)
    assert scaled.to_dict() == {"width": 8, "height": 4, "fx": 4, "fy": 4, "cx": 3, "cy": 1}
    assert CameraIntrinsics.from_dict(scaled.to_dict()) == scaled


def test_intrinsics_reject_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        CameraIntrinsics(0, 2, 1, 1, 0, 0)
    with pytest.raises(ValueError, match="Focal"):
        CameraIntrinsics(2, 2, 0, 1, 0, 0)


def test_pose_validation_and_inverse() -> None:
    pose = yaw_pose(1, 2, 3, np.pi / 4)
    inverse = invert_pose(pose)
    assert np.allclose(pose @ inverse, np.eye(4))
    assert np.allclose(validate_pose(pose), pose)
    with pytest.raises(ValueError, match="4x4"):
        validate_pose(np.eye(3))
    bad_bottom = np.eye(4)
    bad_bottom[3, 0] = 1
    with pytest.raises(ValueError, match="bottom"):
        validate_pose(bad_bottom)
    bad_rotation = np.eye(4)
    bad_rotation[0, 0] = 2
    with pytest.raises(ValueError, match="orthonormal"):
        validate_pose(bad_rotation)
    reflected = np.eye(4)
    reflected[0, 0] = -1
    with pytest.raises(ValueError, match="right-handed"):
        validate_pose(reflected)
    nonfinite = np.eye(4)
    nonfinite[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_pose(nonfinite)


def test_transform_and_project_roundtrip() -> None:
    points = np.asarray([[0.0, 0.0, 2.0], [0.5, 0.0, 2.0]])
    pose = yaw_pose(x=1.0)
    world = transform_points(points, pose)
    assert np.allclose(world[:, 0], [1.0, 1.5])
    intrinsics = CameraIntrinsics(5, 5, 4, 4, 2, 2)
    uv, depth, front = project_points(world, intrinsics, pose)
    assert np.allclose(uv, [[2, 2], [3, 2]])
    assert np.allclose(depth, 2)
    assert np.all(front)
    with pytest.raises(ValueError, match="shape"):
        transform_points(np.zeros((2, 2)), pose)


def test_backproject_known_pixels_and_filters_depth() -> None:
    intrinsics = CameraIntrinsics(2, 2, 1, 1, 0, 0)
    rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    depth = np.asarray([[1.0, 2.0], [0.0, np.nan]], dtype=np.float32)
    points, colors, source_depth = backproject_rgbd(
        rgb, depth, intrinsics, np.eye(4), stride=1, min_depth=0.1, max_depth=3
    )
    assert np.allclose(points, [[0, 0, 1], [2, 0, 2]])
    assert np.array_equal(colors, rgb[0])
    assert np.allclose(source_depth, [1, 2])
    empty = backproject_rgbd(rgb, np.zeros((2, 2)), intrinsics, np.eye(4))
    assert empty[0].shape == (0, 3)


def test_backproject_rejects_contract_mismatch() -> None:
    intrinsics = CameraIntrinsics(2, 2, 1, 1, 0, 0)
    with pytest.raises(ValueError, match="RGB"):
        backproject_rgbd(np.zeros((2, 2, 3)), np.ones((2, 2)), intrinsics, np.eye(4))
    with pytest.raises(ValueError, match="Depth"):
        backproject_rgbd(
            np.zeros((2, 2, 3), dtype=np.uint8), np.ones((3, 2)), intrinsics, np.eye(4)
        )
    with pytest.raises(ValueError, match="stride"):
        backproject_rgbd(
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.ones((2, 2)),
            intrinsics,
            np.eye(4),
            stride=0,
        )
