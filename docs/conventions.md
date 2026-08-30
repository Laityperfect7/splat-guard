# Coordinate and Data Conventions

SplatGuard chooses one explicit boundary rather than trying to infer conventions from array values.

## Camera frame

The camera frame follows the common optical convention:

- `+x`: image right;
- `+y`: image down;
- `+z`: optical axis forward.

Depth values are optical-axis Z in meters. They are not Euclidean range along a normalized ray.

For pixel `(u, v)` and depth `z`:

```text
x = (u - cx) z / fx
y = (v - cy) z / fy
z = depth
```

## Pose

`T_world_camera` maps camera points to world points:

```text
p_world = R_world_camera p_camera + t_world_camera
```

Public pose inputs are checked for:

- shape `[4, 4]`;
- finite values;
- bottom row `[0, 0, 0, 1]`;
- orthonormal rotation;
- positive determinant/right-handedness.

The world axes are application-defined. A project should record the world frame name, gravity axis, and transform provenance next to every persisted map. The current native format fixes numeric geometry but does not yet carry a TF frame manifest; that is roadmap work.

## Images

- RGB: `[H, W, 3]`, `uint8`, sRGB.
- Depth: `[H, W]`, floating point, meters.
- Invalid depth: zero, negative, NaN, or outside configured range.
- Intrinsics dimensions must equal RGB/depth dimensions.

The v0.1 fusion averages colors in sRGB. Linear-light fusion is planned and will require a format version note.

## Gaussian fields

The native reference stores:

- `means [N, 3]` in world meters;
- `scales [N, 3]` as positive axis-aligned standard deviations in meters;
- `colors [N, 3]` as sRGB `uint8`;
- `opacities [N]` in `[0, 1]`;
- `confidences [N]` as bounded observation confidence;
- `last_seen [N]` as integration step.

This is a robot-side Gaussian-surfel representation. It does not claim binary compatibility with INRIA 3DGS PLY, spherical harmonics, or arbitrary trained renderer formats.

