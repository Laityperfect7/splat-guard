# Algorithm Notes

SplatGuard v0.1 is a deterministic CPU reference for geometric scene memory. It intentionally avoids a hidden optimizer or learned model.

## RGB-D integration

1. Validate image, depth, intrinsics, and `T_world_camera`.
2. Sample every configured pixel stride.
3. Reject invalid or out-of-range depth.
4. Backproject pixels into camera points and transform them to world coordinates.
5. Estimate a conservative isotropic splat scale from pixel footprint:

```text
scale ≈ depth × stride / mean(fx, fy) × scale_multiplier
```

6. Group observations by world-space voxel.
7. Merge an existing Gaussian with confidence-weighted mean, color, and scale updates, or create a new Gaussian.
8. Increase opacity through bounded evidence accumulation.
9. Update sparse free/occupied ray evidence.
10. Enforce the hard Gaussian budget and report created/merged/pruned counts.

The merge is deliberately simple. It does not estimate full covariance, surface normals, or photometric gradients.

## Evidence grid

For each sampled surface endpoint:

- traversed voxels before the endpoint receive negative free log-odds;
- the endpoint voxel receives positive occupied log-odds;
- updates are clipped to fixed limits;
- ray steps and total cells are bounded;
- weak cells are removed first if the evidence budget is exceeded.

The grid distinguishes “not observed” from “observed as free.” It is not a calibrated Bayesian occupancy estimator.

## Surface score

The surface influence proxy at query point `x` is the maximum contribution from any map Gaussian:

```text
score(x) = max_i confidence_i opacity_i exp(-0.5 ||(x - mean_i) / scale_i||²)
```

The maximum is efficient and conservative around known surfaces. It is not a probability and does not combine independent events.

## Three-state classification

```text
occupied = surface score is high OR endpoint log-odds is high
free     = voxel has explicit negative evidence AND surface score is low
unknown  = otherwise
```

Thresholds are application-tunable. Unknown never becomes free because the map lacks a Gaussian.

## CPU renderer

The renderer projects Gaussian centers, estimates screen-space X/Y sigma from world scale and focal length, bounds each splat to `3σ`, sorts far to near, and alpha-composites local patches.

It returns RGB, expected depth, and accumulated alpha. It is intended for debugging, context generation, and CI—not for 3DGS rendering benchmarks.

## Complexity

- Fusion grouping: approximately `O(P log P)` for `P` sampled valid pixels because of unique voxel grouping.
- Spatial query: `O(QN)` in the v0.1 reference for `Q` points and `N` Gaussians, processed in bounded chunks.
- Rendering: proportional to visible splats times bounded screen footprint.
- Evidence: bounded by sampled endpoints and `max_ray_steps`.

A Morton/chunk index is the main planned scalability upgrade.

