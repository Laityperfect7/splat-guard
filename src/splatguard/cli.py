"""SplatGuard command-line demo and map utilities."""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from splatguard import __version__
from splatguard.context import VLAContextBuilder
from splatguard.geometry import CameraIntrinsics, yaw_pose
from splatguard.map import SplatMap, SplatMapConfig
from splatguard.model import SpaceState
from splatguard.synthetic import make_sequence


def _state_label(value: object) -> str:
    return value.value if isinstance(value, SpaceState) else str(value)


def _map_summary(splat_map: SplatMap) -> dict[str, Any]:
    bounds = splat_map.bounds
    return {
        "schema_version": splat_map.schema_version,
        "revision": splat_map.step,
        "gaussians": splat_map.cloud.count,
        "evidence_voxels": len(splat_map.evidence.cells),
        "bounds_min": bounds[0].tolist() if bounds is not None else None,
        "bounds_max": bounds[1].tolist() if bounds is not None else None,
        "mean_confidence": (
            float(np.mean(splat_map.cloud.confidences)) if splat_map.cloud.count else 0.0
        ),
        "mean_opacity": (
            float(np.mean(splat_map.cloud.opacities)) if splat_map.cloud.count else 0.0
        ),
        "warning": "Perception/research map; not a collision or safety guarantee.",
    }


def _save_depth(path: Path, depth: np.ndarray) -> None:
    millimeters = np.where(np.isfinite(depth) & (depth > 0), depth * 1000, 0)
    Image.fromarray(np.clip(np.rint(millimeters), 0, 65535).astype(np.uint16)).save(path)


def _save_space_grid(path: Path, state: np.ndarray, scale: int = 5) -> None:
    image = np.empty((*state.shape, 3), dtype=np.uint8)
    image[:] = (25, 34, 45)
    image[state == SpaceState.FREE.value] = (67, 180, 128)
    image[state == SpaceState.OCCUPIED.value] = (238, 79, 91)
    rendered = Image.fromarray(image)
    rendered.resize(
        (image.shape[1] * scale, image.shape[0] * scale), Image.Resampling.NEAREST
    ).save(path)


def _demo(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    intrinsics, frames = make_sequence(frames=args.frames)
    splat_map = SplatMap(
        SplatMapConfig(
            voxel_size=0.055,
            sample_stride=2,
            evidence_voxel_size=0.10,
            max_gaussians=20_000,
        )
    )
    started = time.perf_counter()
    integration = []
    for index, frame in enumerate(frames, start=1):
        stats = splat_map.integrate(
            frame.rgb,
            frame.depth,
            intrinsics,
            frame.pose_world_camera,
            step=index,
        )
        integration.append(
            {
                "step": stats.step,
                "valid_pixels": stats.valid_pixels,
                "created": stats.created,
                "merged": stats.merged,
                "total": stats.total,
            }
        )
    fusion_seconds = time.perf_counter() - started

    novel_pose = yaw_pose(yaw_radians=np.deg2rad(4.0))
    render_started = time.perf_counter()
    rendered = splat_map.render(intrinsics, novel_pose)
    render_seconds = time.perf_counter() - render_started
    Image.fromarray(rendered.rgb).save(output / "novel_rgb.png")
    _save_depth(output / "novel_depth_mm.png", rendered.depth)
    Image.fromarray(np.clip(rendered.alpha * 255, 0, 255).astype(np.uint8)).save(
        output / "novel_alpha.png"
    )

    xs = np.arange(-1.5, 1.5 + 0.05, 0.05)
    zs = np.arange(0.2, 3.5 + 0.05, 0.05)
    zz, xx = np.meshgrid(zs, xs, indexing="ij")
    grid_points = np.column_stack((xx.ravel(), np.full(xx.size, 0.65), zz.ravel()))
    space = splat_map.query_space(grid_points)
    space_state = space.state.reshape(zz.shape)
    _save_space_grid(output / "space_evidence.png", space_state)

    query_points = np.asarray(
        [[0.0, 0.65, 1.75], [0.0, 0.0, 1.0], [0.0, -2.0, 4.5]], dtype=np.float64
    )
    queries = splat_map.query_space(query_points)
    query_payload = [
        {
            "point": point.tolist(),
            "state": _state_label(state),
            "surface_score": float(surface),
            "log_odds": float(log_odds),
            "observed": bool(observed),
        }
        for point, state, surface, log_odds, observed in zip(
            query_points,
            queries.state,
            queries.surface_score,
            queries.log_odds,
            queries.observed,
            strict=True,
        )
    ]

    splat_map.save(output / "room.splatguard.npz")
    splat_map.export_ply(output / "room.ply")
    context = VLAContextBuilder(splat_map, intrinsics).build(
        novel_pose,
        current_rgb=frames[len(frames) // 2].rgb,
        instruction="move around the red obstacle",
    )
    context_dir = output / "vla_context"
    context_dir.mkdir(exist_ok=True)
    for name, image in context.images.items():
        Image.fromarray(image).save(context_dir / f"{name}.png")
    (context_dir / "context.json").write_text(
        json.dumps(context.summary(), indent=2) + "\n", encoding="utf-8"
    )

    summary = {
        **_map_summary(splat_map),
        "fusion_seconds": fusion_seconds,
        "cpu_render_seconds": render_seconds,
        "novel_view_coverage": rendered.coverage,
        "space_counts": {
            state.value: int(np.count_nonzero(space_state == state.value)) for state in SpaceState
        },
        "queries": query_payload,
        "integration": integration,
        "intrinsics": intrinsics.to_dict(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _inspect(args: argparse.Namespace) -> int:
    splat_map = SplatMap.load(args.map)
    print(json.dumps(_map_summary(splat_map), indent=2))
    return 0


def _query(args: argparse.Namespace) -> int:
    splat_map = SplatMap.load(args.map)
    points = np.asarray(args.point, dtype=np.float64).reshape(-1, 3)
    query = splat_map.query_space(points)
    payload = [
        {
            "point": point.tolist(),
            "state": _state_label(state),
            "surface_score": float(surface),
            "log_odds": float(log_odds),
            "observed": bool(observed),
        }
        for point, state, surface, log_odds, observed in zip(
            points,
            query.state,
            query.surface_score,
            query.log_odds,
            query.observed,
            strict=True,
        )
    ]
    print(json.dumps(payload, indent=2))
    return 0


def _render(args: argparse.Namespace) -> int:
    splat_map = SplatMap.load(args.map)
    intrinsics = CameraIntrinsics(
        args.width,
        args.height,
        args.fx,
        args.fx,
        (args.width - 1) / 2,
        (args.height - 1) / 2,
    )
    pose = yaw_pose(x=args.x, y=args.y, z=args.z, yaw_radians=np.deg2rad(args.yaw))
    result = splat_map.render(intrinsics, pose)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result.rgb).save(output)
    print(json.dumps({"output": str(output), "coverage": result.coverage}, indent=2))
    return 0


def _fuse(args: argparse.Namespace) -> int:
    source = Path(args.sequence)
    with np.load(source, allow_pickle=False) as archive:
        required = {"rgb", "depth", "poses", "intrinsics"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Sequence NPZ is missing: {sorted(missing)}")
        rgb = np.asarray(archive["rgb"], dtype=np.uint8)
        depth = np.asarray(archive["depth"], dtype=np.float32)
        poses = np.asarray(archive["poses"], dtype=np.float64)
        raw_intrinsics = np.asarray(archive["intrinsics"], dtype=np.float64).reshape(-1)
    if raw_intrinsics.shape != (6,):
        raise ValueError("intrinsics must be [width, height, fx, fy, cx, cy].")
    intrinsics = CameraIntrinsics(
        int(raw_intrinsics[0]),
        int(raw_intrinsics[1]),
        *[float(value) for value in raw_intrinsics[2:]],
    )
    if rgb.ndim != 4 or depth.ndim != 3 or poses.shape != (len(rgb), 4, 4):
        raise ValueError("Sequence arrays must be rgb[T,H,W,3], depth[T,H,W], poses[T,4,4].")
    if len(rgb) != len(depth):
        raise ValueError("RGB and depth sequence lengths differ.")
    splat_map = SplatMap(SplatMapConfig(sample_stride=args.stride))
    for index in range(len(rgb)):
        splat_map.integrate(rgb[index], depth[index], intrinsics, poses[index], step=index + 1)
    splat_map.save(args.output)
    print(json.dumps(_map_summary(splat_map), indent=2))
    return 0


def _doctor(_: argparse.Namespace) -> int:
    print(
        json.dumps(
            {
                "splatguard": __version__,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "backend": "cpu-reference",
                "network": "not used",
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splatguard",
        description="A safety-aware Gaussian scene memory that keeps unknown space unknown.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run the hardware-free synthetic room demo.")
    demo.add_argument("--output", default="outputs/demo")
    demo.add_argument("--frames", type=int, default=7)
    demo.set_defaults(handler=_demo)

    inspect = subparsers.add_parser("inspect", help="Inspect a native SplatGuard map.")
    inspect.add_argument("map")
    inspect.set_defaults(handler=_inspect)

    query = subparsers.add_parser("query", help="Query occupied/free/unknown evidence.")
    query.add_argument("map")
    query.add_argument("--point", nargs=3, action="append", type=float, required=True)
    query.set_defaults(handler=_query)

    render = subparsers.add_parser("render", help="Render a CPU reference view.")
    render.add_argument("map")
    render.add_argument("--output", default="render.png")
    render.add_argument("--width", type=int, default=96)
    render.add_argument("--height", type=int, default=72)
    render.add_argument("--fx", type=float, default=88.0)
    render.add_argument("--x", type=float, default=0.0)
    render.add_argument("--y", type=float, default=0.0)
    render.add_argument("--z", type=float, default=0.0)
    render.add_argument("--yaw", type=float, default=0.0, help="Yaw in degrees.")
    render.set_defaults(handler=_render)

    fuse = subparsers.add_parser("fuse", help="Fuse a portable posed RGB-D NPZ sequence.")
    fuse.add_argument("sequence")
    fuse.add_argument("--output", "-o", default="map.splatguard.npz")
    fuse.add_argument("--stride", type=int, default=3)
    fuse.set_defaults(handler=_fuse)

    doctor = subparsers.add_parser("doctor", help="Inspect runtime and offline mode.")
    doctor.set_defaults(handler=_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(1, f"splatguard: error: {exc}\n")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
