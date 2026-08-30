"""Render framework-neutral memory views for a VLA processor."""

import numpy as np

from splatguard import CameraIntrinsics, SplatMap, VLAContextBuilder


def main() -> None:
    memory = SplatMap.load("map.splatguard.npz")
    intrinsics = CameraIntrinsics(224, 224, 210, 210, 111.5, 111.5)
    builder = VLAContextBuilder(memory, intrinsics)
    context = builder.build(np.eye(4), instruction="move around the obstacle")
    observation = builder.as_observation(context)
    for key, value in observation.items():
        print(key, getattr(value, "shape", value))


if __name__ == "__main__":
    main()
