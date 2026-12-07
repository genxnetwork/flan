# Smoke-test script

[Getting started](../README.md#getting-started) · [Validation results](../docs/validation.md)

`smoke_test.py` exercises the installed `flan` and `plink2` commands from outside the source working directory. It is a source-checkout verification tool, not an installed console command.

## Run

Install the project dependencies with Python 3.10 and Poetry, then run from the checkout on Linux x86-64:

```bash
poetry run python scripts/smoke_test.py --output-dir "$(mktemp -d)/synthetic run"
```

A compatible `FLAN_PLINK2` override is required on other platforms; the full trial was validated on Linux. `--output-dir` must be new or empty. An existing nonempty directory is rejected to prevent accidental reference-cache reuse. Omitting the option creates a temporary output directory and prints its path.

## What runs

The fixture contains 128 synthetic reference samples, 512 biallelic variants and balanced `GBR`/`YRI` labels. Settings select one fold, two PCs, batch size four, one CPU epoch and a dedicated MLflow location.

The ten CLI subprocesses cover help, configuration validation, preparation, fitting, conversion/prediction of six samples with plain PVAR, conversion/prediction of one sample with compressed PVAR, and both prediction requests running concurrently against one cache.

Production preparation, PLINK QC/PCA, model training/checkpoint loading and prediction run without workflow mocks. Assertions check exit statuses, checkpoint presence, report row counts, exact sample IDs, labels within the training vocabulary, private POSIX cache permissions and removal of prediction workspaces. A command timeout prevents a stalled smoke run from waiting indefinitely.

## Outputs

| Output | Purpose |
| --- | --- |
| Reference/prediction VCFs and panel | Deterministic local fixtures; no reference download required |
| `cache/` | Prepared data, model, integrity/readiness metadata |
| `report-*`, `concurrent-*` | Prediction reports from separate requests |
| Per-command `.log` files | Captured stdout/stderr for diagnosis |
| `mlruns/` | Trial-local tracking output |
| `summary.json` | Commands, durations, statuses, verified outputs and final `passed` value |

A final `PASS` requires every assertion to succeed. These synthetic results test execution and file contracts; they do not measure ancestry accuracy. The [validation report](../docs/validation.md) records the actual environment and limits of the latest trial.

Add `--missing-variant-ids` to exercise missing IDs, including distinct alleles at the same position. This variant of the trial also checks unique allele-qualified IDs and preservation of an existing named variant before fitting and prediction.

Add `--monomorphic-variants` to retain two fixed reference variants through initial QC (`--maf 0`). The trial asserts they are present after QC and absent from the training PCA variant list, proving exclusion occurs during PCA fitting. Both options can be combined; inference still uses training frequencies and includes the single-sample case.

`--duplicate-variants` adds an identical record to each input and checks deduplication. It also runs one additional preparation that must reject a conflicting duplicate and leave its cache unprepared: ten successful CLI commands and one expected failure. Combine all three options for the full edge-case trial. The standard fixture also exercises literal `NA`/`null` sample IDs alongside the leading-zero ID.

## Federated trial

`federated_smoke_test.py` runs a real loopback server and two separate client processes through local reference ingestion, variant intersection, frequency aggregation, shared PCA, FedAvg and local prediction:

```bash
poetry run python scripts/federated_smoke_test.py --output-dir "$(mktemp -d)/federated pstack"
poetry run python scripts/federated_smoke_test.py --pca-method pcov --rounds 1 \
  --disjoint-labels --output-dir "$(mktemp -d)/federated pcov"
```

The default fixture has two clients with 64 samples each and 512 variants, two shared population labels, two PCs, two communication rounds and one local CPU epoch per round. `--disjoint-labels` gives each client only one of the shared populations to exercise a missing local class. `--pca-method` selects P-STACK or P-COV; `--rounds` changes communication rounds.

Fourteen CLI subprocesses cover two input conversions, server/client configuration checks, three preparation processes, three fitting processes and conversion/prediction on both clients. Inputs include plain and compressed variant metadata. Output directories must be new/empty. The script chooses unused local ports, captures per-process logs, applies finite deadlines and terminates its own children after a failure.

Assertions verify matching final server/client weights, one shared PCA fingerprint/run ID/vocabulary, completion markers, absence of individual genotype/sample files in the server cache, exact prediction IDs (including a leading-zero ID), allowed labels, private POSIX cache permissions and removed prediction workspaces. MLflow output is isolated per subprocess. Everything uses local fixtures and loopback RPCs; no stage is mocked and no external reference download is needed.

These are execution/protocol tests. They do not validate a remote SSH deployment, ancestry accuracy, privacy against malicious participants or the paper's full experiments.

## Installed-wheel compatibility

Build the wheel, then run this check using the locked runtime dependency environment:

```bash
poetry build --format wheel
poetry run python scripts/check_wheel.py dist/flan-0.1.0-py3-none-any.whl
```

The checker creates a temporary virtual environment, installs the wheel without downloads, and runs outside the checkout. It borrows the caller's installed dependency directory without processing its editable-package path files. Assertions verify that FLAN, `deep_ancestry` and the resolved legacy Hydra class come from the new installation, then check CLI help and the report profile. This detects an omitted compatibility package even when source imports work. The temporary environment is removed afterward; dependency resolution itself is outside this check.

The input is a trusted local build: importing it intentionally executes its Python code. The checker runs internally constructed argument lists with explicit `shell=False`, bounded timeouts and checked exit codes. Its single generic dynamic-subprocess audit annotation is scoped to that reviewed launcher; regression tests verify literal metacharacters and failure propagation. The installed profile check asserts `predict.report_dir == 'output'`.
