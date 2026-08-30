# Safety and Integration Boundaries

SplatGuard is not safety-certified and must not be the only source used for collision avoidance or motion authorization.

## Required independent controls

- hardware emergency stop;
- robot controller joint, velocity, force, and workspace limits;
- certified or independently validated collision sensing where required;
- watchdogs for stale pose, camera, depth, and command streams;
- application-specific human exclusion and operating procedures.

## Known failure modes

- depth noise, holes, multipath, and reflective/transparent surfaces;
- incorrect intrinsics, extrinsics, scale, or pose convention;
- moving objects fused into a static map;
- voxel merging across thin or nearby surfaces;
- sparse views and occlusion producing unknown regions;
- renderer alpha that looks plausible despite wrong geometry;
- stale splats retained longer than the real object;
- free-ray evidence passing through a missed obstacle.

## Fail-closed expectations

- reject malformed or non-finite poses;
- reject mismatched image/depth/intrinsics contracts;
- keep unobserved cells `UNKNOWN`;
- expose every budget-driven prune count;
- bound map size, evidence cells, ray steps, render radius, and query chunks;
- use `allow_pickle=False` for NPZ input;
- never execute VLA actions from the context adapter.

## Privacy

Gaussian maps can reconstruct homes, workplaces, screens, people, and object layouts. SplatGuard is offline by default and has no upload or telemetry feature, but users remain responsible for storage encryption, retention, access control, and consent.

