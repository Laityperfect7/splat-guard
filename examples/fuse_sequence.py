"""Fuse a portable posed RGB-D sequence into a SplatGuard map."""

import numpy as np

from splatguard import CameraIntrinsics, SplatMap, SplatMapConfig


def main() -> None:
    with np.load("sequence.npz", allow_pickle=False) as archive:
        rgb = archive["rgb"]
        depth = archive["depth"]
        poses = archive["poses"]
        raw = archive["intrinsics"]
    intrinsics = CameraIntrinsics(int(raw[0]), int(raw[1]), *map(float, raw[2:]))
    memory = SplatMap(SplatMapConfig(max_gaussians=100_000))
    for step, (color, depth_m, pose) in enumerate(zip(rgb, depth, poses, strict=True), start=1):
        stats = memory.integrate(color, depth_m, intrinsics, pose, step=step)
        print(stats)
    memory.save("map.splatguard.npz")
    memory.export_ply("map.ply")


if __name__ == "__main__":
    main()
