<p align="center"><img src="assets/banner.svg" alt="SplatGuard" width="100%"></p>

<p align="center">
  <a href="https://github.com/Laityperfect7/splat-guard/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Laityperfect7/splat-guard/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10–3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3b82f6.svg">
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-22c55e.svg"></a>
  <img alt="CPU first" src="https://img.shields.io/badge/backend-CPU%20reference-14b8a6.svg">
  <img alt="Offline" src="https://img.shields.io/badge/data-local--only-3b82f6.svg">
</p>

**SplatGuard turns posed RGB-D into a bounded Gaussian scene memory for embodied vision—without pretending unseen space is free.** Fuse observations, render approximate context views, query surface/free/unknown evidence, raycast, age dynamic memory, export PLY, and prepare framework-neutral VLA image context with NumPy and Pillow.

> **The name is a guardrail, not a guarantee.** SplatGuard is not safety-certified, not a collision system, and not a substitute for robot-side safety controls.

## Thirty-second demo

```bash
git clone https://github.com/Laityperfect7/splat-guard.git
cd splat-guard
python -m pip install -e .
splatguard demo --output outputs/demo
```

No camera, GPU, ROS, model weights, data download, or network access is required. The synthetic demo fuses a colored room and obstacle, renders a novel view, builds a three-state evidence slice, exports PLY/native maps, and prepares VLA context views.

<p align="center">
  <img src="assets/demo_novel_rgb.png" alt="CPU reference Gaussian render" width="44%">
  <img src="assets/demo_space_evidence.png" alt="Free occupied and unknown evidence slice" width="44%">
</p>

Green is explicit ray-based free evidence, red is surface/occupied evidence, and dark space is still unknown.

## Why SplatGuard?

Gaussian maps are excellent appearance representations, but robot decisions need contracts that rendering alone cannot provide:

- an opacity value is not a calibrated collision probability;
- no visible surface does not prove free space;
- a beautiful map can still have the wrong metric scale or coordinate frame;
- online maps need bounded memory and explicit stale-data behavior;
- VLA pipelines need stable context keys, units, poses, and provenance—not another hidden preprocessing notebook.

<p align="center"><img src="assets/unknown-is-not-free.svg" alt="Unknown is not free" width="100%"></p>

SplatGuard therefore stores two separate signals:

1. **Gaussian surface influence** for compact appearance/geometry queries.
2. **Sparse ray evidence** for observed free and occupied voxels.

Unobserved cells remain `UNKNOWN` by construction.

## What v0.1 actually implements

| Capability | v0.1 |
| --- | :---: |
| Posed RGB-D backprojection in meters | ✅ |
| Incremental voxel-hashed Gaussian fusion | ✅ |
| Confidence updates, aging, pruning, and hard map budget | ✅ |
| Explicit free / occupied / unknown ray evidence | ✅ |
| Surface influence, grid slice, and raycast queries | ✅ |
| CPU approximate Gaussian renderer | ✅ |
| Safe NPZ round-trip and robot-attribute PLY export | ✅ |
| Framework-neutral multi-view VLA context | ✅ |
| Camera tracking, loop closure, or SLAM | ❌ |
| Differentiable/photo-realistic 3DGS training | ❌ |
| Semantic/VLM feature extraction | ❌ |
| Planner, controller, or collision guarantee | ❌ |

## Small public API

```python
import numpy as np

from splatguard import CameraIntrinsics, SplatMap, SplatMapConfig

intrinsics = CameraIntrinsics(
    width=640,
    height=480,
    fx=615.0,
    fy=615.0,
    cx=319.5,
    cy=239.5,
)

memory = SplatMap(
    SplatMapConfig(
        voxel_size=0.05,
        sample_stride=3,
        max_gaussians=50_000,
    )
)

# T_world_camera maps camera points into the world frame.
report = memory.integrate(
    rgb_uint8,
    depth_meters,
    intrinsics,
    T_world_camera,
)

query = memory.query_space(
    np.asarray(
        [
            [0.0, 0.5, 1.0],
            [0.0, 0.5, 2.0],
        ]
    )
)
print(query.state)  # free / occupied / unknown

render = memory.render(intrinsics, novel_T_world_camera)
memory.save("room.splatguard.npz")
memory.export_ply("room.ply")
```

## Coordinate and input contract

The v0.1 core uses one explicit convention:

- camera coordinates: `+x right`, `+y down`, `+z forward`;
- depth is optical-axis Z in **meters**, not ray distance;
- `T_world_camera` is a 4×4 right-handed rigid transform;
- `p_world = R_world_camera @ p_camera + t_world_camera`;
- RGB is HWC `uint8`; depth is HW floating point;
- intrinsics and image dimensions must match exactly;
- rotations are checked for finite values, orthonormality, and positive determinant.

Invalid pose, dtype, shape, depth range, or backward integration step fails closed. See [coordinate conventions](docs/conventions.md).

## Three-state spatial queries

```python
space = memory.query_space(points_world)

space.surface_score  # Gaussian influence proxy, [0, 1]
space.log_odds  # sparse ray evidence
space.observed  # whether a voxel has explicit evidence
space.state  # "occupied", "free", or "unknown"
```

The classification is conservative:

```text
OCCUPIED = strong surface influence OR positive endpoint evidence
FREE     = explicit negative ray evidence AND no strong surface
UNKNOWN  = everything else
```

The surface score is not a probability. The log-odds grid is not a certified occupancy map. Do not use either as the sole collision-avoidance signal.

## Bounded online memory

Every integration returns visible maintenance statistics:

```python
IntegrationStats(
    step=12,
    valid_pixels=1470,
    created=188,
    merged=1214,
    pruned=0,
    total=4821,
)
```

The map has independent caps for Gaussian primitives, ray steps, and evidence voxels. Confidence aging and pruning are explicit calls; SplatGuard never silently turns stale content into free space.

```python
affected = memory.decay(current_step=120)
removed = memory.prune(min_confidence=0.08, max_age=90)
```

## VLA visual context

```python
from splatguard import VLAContextBuilder

builder = VLAContextBuilder(memory, intrinsics)
context = builder.build(
    current_T_world_camera,
    current_rgb=current_rgb,
    instruction="move around the red obstacle",
)

observation = builder.as_observation(context)
# observation.images.current
# observation.images.memory_center
# observation.images.memory_left
# observation.images.memory_right
# prompt
```

This adapter only prepares perception arrays. It does not load a VLA, call a remote model, predict actions, or command a robot.

## CLI

```bash
# Hardware-free end-to-end demo
splatguard demo --output outputs/demo

# Fuse a portable sequence NPZ
splatguard fuse sequence.npz --stride 3 -o room.splatguard.npz

# Inspect native map bounds and budget
splatguard inspect room.splatguard.npz

# Query world points
splatguard query room.splatguard.npz \
  --point 0.0 0.5 1.0 \
  --point 0.0 0.5 2.0

# Approximate CPU view for debugging
splatguard render room.splatguard.npz --yaw 10 --output render.png
```

The portable sequence NPZ contains:

```text
rgb         uint8  [T, H, W, 3]
depth       float  [T, H, W]       meters
poses       float  [T, 4, 4]       T_world_camera
intrinsics  float  [6]             width, height, fx, fy, cx, cy
```

Pickle loading is disabled for native maps and sequence inputs.

## Reproducible reference run

The checked-in images above come from the real CLI on this development host, not a mockup:

| Input | Result |
| --- | ---: |
| 5 synthetic RGB-D frames | 96×72 pixels each |
| Fusion output | 2,818 Gaussians |
| Sparse evidence | 11,951 voxels |
| Fusion wall time | 1.36 s |
| CPU reference render | 0.11 s |
| Novel-view coverage | 99.96% |

Environment: Windows, Python 3.12, NumPy 2.4.6. These are a tiny synthetic reference, not a cross-machine performance claim. CI validates structure and numerical behavior rather than brittle image hashes.

## Honest comparison

| Project | Primary goal | SplatGuard boundary |
| --- | --- | --- |
| [gsplat](https://github.com/nerfstudio-project/gsplat) / Nerfstudio | GPU training and high-quality differentiable rendering | CPU geometric/query reference; no training claim |
| [SplaTAM](https://github.com/spla-tam/SplaTAM) / MonoGS | Tracking plus Gaussian mapping | Consumes externally supplied poses; no SLAM claim |
| [Splat-Nav](https://github.com/chengine/splatnav) / GaussNav | Localization, planning, and navigation | Supplies conservative map evidence; no planner/controller |
| GSMem / GaussMemory | Semantic or task-driven long-horizon memory | Deterministic, model-free spatial middleware |
| [SplatTransform](https://github.com/playcanvas/splat-transform) | Broad splat conversion, processing, and collision export | Online RGB-D fusion plus robot-side evidence/query API |

## Limitations

- The renderer is an approximate axis-aligned CPU debugger, not differentiable or photo-realistic.
- Poses are supplied; tracking and loop closure are outside the project.
- Voxel hashing can merge nearby surfaces at coarse resolutions.
- Calibration error, moving objects, reflective depth, and sparse views can create false geometry.
- v0.1 does not ingest arbitrary trained 3DGS PLY/SPZ/GLB assets; robot-readiness inspection and packing are roadmap features.
- Colors are averaged in sRGB in v0.1; linear-color fusion is planned.
- Ray evidence uses bounded sampling, not exact continuous occupancy integration.

## Development

```bash
python -m pip install -e ".[dev]"
pytest --cov=splatguard --cov-report=term-missing
ruff check .
ruff format --check .
mypy src
```

Tests are generated, offline, and hardware-independent. The release gate covers geometry, fusion, map budgets, evidence, rendering, raycasts, serialization, VLA context, CLI, and corrupted inputs.

## Roadmap

1. INRIA/Nerfstudio PLY inspection and explicit metric/frame manifest.
2. Memory-mapped `.splatguard` bundle with Morton spatial index.
3. Frustum/ROI/nearest queries and time/version delta layers.
4. Geometry-backed evidence grades using independent RGB-D/LiDAR/mesh data.
5. Nav2 unknown/free/occupied slice and PointCloud2 adapters.
6. SPZ and `KHR_gaussian_splatting` import after conformance fixtures exist.
7. Optional semantic/instance sidecars without a mandatory embedding model.

See [ROADMAP.md](ROADMAP.md) for acceptance criteria.

## Privacy and safety

- No telemetry, network calls, model downloads, or remote inference.
- RGB, maps, and VLA context can contain private spatial information; keep outputs protected.
- Source arrays are not modified in place.
- Unknown space never degrades to free by default.
- This software is for perception research and prototyping, not safety-critical control.

Read [SECURITY.md](SECURITY.md) and [docs/safety.md](docs/safety.md) before integrating with a physical robot.

## Contributing

Contributions are welcome when they preserve explicit units, coordinate frames, bounded memory, and unknown-space semantics. Read [CONTRIBUTING.md](CONTRIBUTING.md) before adding an importer or backend.

## License

[MIT](LICENSE) © 2026 SplatGuard contributors.

