# Roadmap

SplatGuard will remain a bounded, queryable scene-memory layer. It will not expand into a full SLAM, planner, controller, or photometric training framework.

## 0.2 — Robot-readiness inspection

- INRIA/Nerfstudio PLY reader with explicit property mapping.
- NaN/Inf, invalid quaternion, scale domain, opacity, giant/degenerate splat, floater, bounds, and memory-risk findings.
- Metric/frame manifest that refuses to guess scale.
- Terminal, JSON, SARIF, and self-contained HTML inspection reports.
- Evidence grade: `visual-only` versus `geometry-backed`.

Acceptance criteria: every finding has a stable ID, corrupted fixture, valid control, evidence, remediation, and false-positive boundary.

## 0.3 — Scalable scene store

- Chunked `.splatguard` bundle and memory-mapped arrays.
- Morton spatial index.
- ROI, nearest, frustum, and confidence/time queries.
- Deterministic cold-open and query benchmark.
- Versioned map manifest and content hashes.

Acceptance criteria: open a one-million-splat synthetic fixture without duplicating the full array in memory and report p50/p95 query latency.

## 0.4 — Versions, deltas, and semantics

- Map revision and provenance graph.
- Local invalidation and delta layers.
- Semantic/instance/affordance sidecars without a mandatory encoder.
- Multi-robot merge contracts with explicit frame transforms.
- Confidence aging based on timestamps rather than integration steps.

## 0.5 — Robot ecosystem adapters

- Nav2 three-state PGM/YAML export that preserves unknown.
- ROS 2 PointCloud2/query service package as an optional distribution.
- EmbodiedLens RGB-D source adapter.
- LeRobot/VLA context presets tied to upstream releases.
- Independent RGB-D/LiDAR geometry verification.

## 0.6 — Standard asset ingestion

- SPZ adapter with explicit RUB/RDF transform.
- `KHR_gaussian_splatting` GLB importer and conformance fixtures.
- Linear color, quaternion rotation, covariance, and spherical-harmonic metadata.
- Round-trip integrity report.

## 1.0 — Stable embodied scene-memory boundary

- Stable native bundle, coordinate manifest, query results, and maintenance reports.
- Performance/memory support policy.
- Input-hardening and privacy review.
- At least two independent robot integrations.
- Published corruption and coordinate-convention benchmark.

