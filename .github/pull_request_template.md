## Embodied need

<!-- What robot-side scene-memory problem does this solve? -->

## Geometry contract

<!-- State axes, handedness, units, scale, shapes, dtypes, and transform semantics. -->

## Conservative behavior

<!-- Explain unknown-space handling, limits, pruning, and failure modes. -->

## Validation

- [ ] Synthetic fixture proves the numerical behavior.
- [ ] Invalid input fails closed.
- [ ] Unknown space never silently becomes free.
- [ ] Caller arrays are not modified.
- [ ] Resource limits are explicit.
- [ ] No safety, SLAM, or rendering-performance overclaim is introduced.
- [ ] Tests, Ruff, and Mypy pass.

