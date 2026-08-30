import json
from pathlib import Path

import numpy as np
import pytest

from splatguard.cli import main
from splatguard.synthetic import make_room_points, make_sequence, render_point_cloud_rgbd


def test_synthetic_scene_and_sequence() -> None:
    points, colors = make_room_points()
    assert points.shape == colors.shape
    assert len(points) > 10_000
    intrinsics, frames = make_sequence(frames=3, width=48, height=36)
    assert len(frames) == 3
    assert frames[0].rgb.shape == (36, 48, 3)
    assert np.count_nonzero(frames[1].depth) > 100
    with pytest.raises(ValueError, match="three"):
        make_sequence(frames=2)
    with pytest.raises(ValueError, match="colors"):
        render_point_cloud_rgbd(points, colors[:3], intrinsics, np.eye(4))


def test_cli_demo_inspect_query_and_render(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "demo"
    assert main(["demo", "--output", str(output), "--frames", "3"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["gaussians"] > 100
    assert summary["space_counts"]["free"] > 0
    native = output / "room.splatguard.npz"
    assert native.is_file()
    assert main(["inspect", str(native)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["gaussians"] == summary["gaussians"]
    assert main(["query", str(native), "--point", "0", "0", "1"]) == 0
    query = json.loads(capsys.readouterr().out)
    assert query[0]["state"] in {"free", "occupied", "unknown"}
    rendered = tmp_path / "render.png"
    assert main(["render", str(native), "--output", str(rendered)]) == 0
    assert rendered.is_file()


def test_cli_fuse_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    intrinsics, frames = make_sequence(frames=3, width=48, height=36)
    sequence = tmp_path / "sequence.npz"
    np.savez_compressed(
        sequence,
        rgb=np.stack([frame.rgb for frame in frames]),
        depth=np.stack([frame.depth for frame in frames]),
        poses=np.stack([frame.pose_world_camera for frame in frames]),
        intrinsics=np.asarray(
            [
                intrinsics.width,
                intrinsics.height,
                intrinsics.fx,
                intrinsics.fy,
                intrinsics.cx,
                intrinsics.cy,
            ]
        ),
    )
    output = tmp_path / "map.npz"
    assert main(["fuse", str(sequence), "-o", str(output), "--stride", "3"]) == 0
    assert output.is_file()
    capsys.readouterr()
    bad = tmp_path / "bad.npz"
    np.savez(bad, rgb=np.zeros((1, 2, 2, 3)))
    with pytest.raises(SystemExit) as caught:
        main(["fuse", str(bad)])
    assert caught.value.code == 1
    assert "missing" in capsys.readouterr().err.lower()


def test_cli_doctor(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["backend"] == "cpu-reference"
