# File Formats

## Native map

`*.splatguard.npz` is a compressed, pickle-free v0.1 reference bundle containing:

- JSON scalar metadata with schema version, revision, and configuration;
- Gaussian means, colors, scales, opacity, confidence, and last-seen step;
- sparse evidence voxel keys and log-odds.

The loader uses `allow_pickle=False` and rejects unknown schema versions. The format is intended for examples, tests, and small maps. It is not memory-mapped and should not be used for untrusted multi-gigabyte input.

## PLY export

The ASCII PLY exporter writes one vertex per Gaussian with:

```text
x y z
red green blue
scale_x scale_y scale_z
opacity confidence last_seen
```

This is a transparent robot-memory export, not an INRIA/Nerfstudio 3DGS model with quaternion rotation and spherical harmonics.

## Portable RGB-D sequence

The CLI `fuse` command accepts an NPZ with:

```text
rgb         [T,H,W,3] uint8
depth       [T,H,W]   float meters
poses       [T,4,4]   T_world_camera
intrinsics  [6]       width,height,fx,fy,cx,cy
```

Object arrays and pickle are disabled.

## Roadmap imports

Native inspection/packing for INRIA/Nerfstudio PLY is planned first. SPZ and `KHR_gaussian_splatting` will follow only with conformance fixtures that make coordinate axes, linear scale, opacity, and node transforms explicit.

