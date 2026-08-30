# Contributing

SplatGuard values explicit geometry contracts, bounded resource use, conservative unknown-space semantics, and reproducible CPU tests.

## Development setup

```bash
git clone https://github.com/Laityperfect7/splat-guard.git
cd splat-guard
python -m venv .venv
python -m pip install -e ".[dev]"
```

Run the complete gate:

```bash
pytest --cov=splatguard --cov-report=term-missing
ruff check .
ruff format --check .
mypy src
splatguard demo --output outputs/demo
```

## Design rules

- Every public array documents shape, dtype, coordinate frame, and units.
- `UNKNOWN` must never silently become `FREE`.
- Keep Gaussian surface influence separate from free/occupied ray evidence.
- Return explicit statistics when pruning or enforcing a budget.
- Keep base dependencies small; CUDA, ROS, and model frameworks are optional adapters.
- Disable pickle and arbitrary code execution in file readers.
- Do not mutate caller arrays.
- Do not call CPU debugging output photo-realistic or differentiable rendering.
- Do not imply safety certification, collision guarantees, or autonomous control.

## Importer requirements

Every asset importer must include:

- an upstream format/version reference;
- axis, handedness, units, scale, opacity, and rotation handling;
- a tiny permissively licensed fixture;
- malformed and resource-exhaustion tests;
- round-trip or independent geometry evidence;
- a refusal path when metric scale cannot be established.

## Pull requests

Use focused imperative commits. Include numerical expectations rather than screenshots alone. Do not submit private robot recordings, proprietary maps, secrets, or identifying spatial data.

By contributing, you agree that your contribution is licensed under the MIT License.

