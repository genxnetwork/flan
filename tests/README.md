# Regression tests

[Project overview](../README.md) · [Runtime evidence](../docs/validation.md)

## Run from source

Use the dependency environment installed from the committed lockfile:

```bash
poetry run python -m unittest discover -s tests -v
poetry check
poetry build --format wheel
poetry run python scripts/smoke_test.py --output-dir "$(mktemp -d)/synthetic run"
```

The regression suite needs the runtime dependencies; it does not download the reference dataset. POSIX-specific executable/permission checks declare platform skips. The smoke scenario requires a compatible PLINK executable and uses CPU training.

## Coverage boundaries

| Area | Contracts exercised |
| --- | --- |
| CLI and packaging API | Lightweight imports, argument errors, missing input, default configuration groups, public server export |
| Process launch | Literal executable/argv, shell metacharacters, exit status, private new output files, visible successful stderr |
| Data/model | Shared label vocabulary, named PC columns, finite scaling, separate phase metrics, retained partial batches |
| Splitting | Fold-count validation, rare-population errors, complete/disjoint three-fold partitions |
| Sources | Interrupted copies, remote timeouts/short responses, expected digests, cached corruption, Windows path classification, atomic panel normalization |
| Cache lifecycle | Private legacy cache permissions, root-symlink rejection, shared/exclusive locks, invalidated preparation, workflow ownership, active/stale workspace leases |

Some focused tests use controlled transfer/listener failures and lightweight stage doubles. The separate [smoke test](../scripts/README.md) runs the actual global workflow without stage mocks. Windows path classification does not establish a full Windows run. The separate federated script exercises real loopback RPCs with two clients; remote/tunnel deployment is outside that trial.

## Installed-wheel checks

Source tests alone can hide missing package data or console scripts. For packaging changes, build/install the wheel in a clean dependency environment, change to a directory outside the checkout, and run this suite with an absolute `-s` path plus the smoke script. Also check `flan --help` and `plink2 --version` in a separate wheel installation without training dependencies. The recorded trial does this explicitly; see [versions, results and limits](../docs/validation.md).

The reproducible [installed-wheel compatibility check](../scripts/README.md#installed-wheel-compatibility) separately verifies module provenance, the legacy Hydra target and packaged report configuration. Cache-contract tests reject legacy/future versions before fit/predict and prevent partial preparation from blessing incompatible artifacts.

The federation suite also checks bounded participant waits, stable cohorts, cleanup and failure propagation over real RPCs, finite model schemas, sample-weighted aggregation, checkpoint loading, shared label encoding, equivalent P-STACK/P-COV subspaces, ALT-row selection and standard/legacy client inputs.

Keep assertions tied to observable behavior and failure recovery. Update the relevant guide when input contracts, CLI commands or lifecycle requirements change. Keep generated environments, logs, fixtures and wheels outside version control.
