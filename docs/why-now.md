# Why Now

Gaussian splatting robotics has strong mapping, SLAM, rendering, and navigation research code, but reusable robot-side query middleware remains fragmented.

## Public signals

- [SplaTAM](https://github.com/spla-tam/SplaTAM) and [MonoGS](https://github.com/muskie82/MonoGS) demonstrate Gaussian mapping and SLAM, but they are research stacks with CUDA-heavy environments. SplatGuard consumes externally supplied poses and does not compete on tracking or photometric optimization.
- [Splat-Nav](https://github.com/chengine/splatnav) demonstrates that planning/localization computation can live on CPU while GPU resources remain available for splat training, but its loader and pipeline are purpose-built for that project.
- [Semantic-SplatBridge](https://github.com/StanfordMSL/Semantic-SplatBridge) splits work between a GPU ground station and robot-side hardware and pins a specific ROS/CUDA stack, showing a need for lighter framework-neutral boundaries.
- [SPZ](https://github.com/nianticlabs/spz) documents different coordinate conventions across PLY, SPZ, GLB, and Unity. A robot cannot safely guess scale or axes from appearance.
- The Khronos [`KHR_gaussian_splatting`](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md) extension is approaching standardization, creating a timely path for interoperable scene-memory import.
- [SplatTransform](https://github.com/playcanvas/splat-transform) is already a broad and capable conversion/processing tool. SplatGuard therefore focuses on incremental posed RGB-D memory and conservative spatial evidence rather than duplicating conversion features.

## Product thesis

The useful open-source boundary is:

```text
posed perception → bounded Gaussian memory → typed spatial/VLA context queries
```

It should work without a GPU, model download, ROS installation, or simulator. GPU renderers, SLAM frontends, semantic encoders, and robot frameworks can connect through optional adapters.

