# Security Policy

## Supported versions

The latest 0.x release receives fixes while SplatGuard is pre-1.0.

## Reporting

Use GitHub's private **Report a vulnerability** flow for crafted NPZ/PLY input, decompression or memory exhaustion, path traversal, report injection, unintended network access, credential exposure, or unsafe resource limits. Do not attach private maps or imagery.

## Input and privacy model

- Native NPZ readers use `allow_pickle=False`.
- Poses, dimensions, dtypes, finite values, and resource limits fail closed.
- The base package has no telemetry, remote inference, or download path.
- Maps can reveal sensitive physical spaces even without original images.
- Callers choose output paths; source observations are not rewritten.

SplatGuard is not a safety boundary for robot motion.

