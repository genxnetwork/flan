# Runtime validation

Validated on 2026-12-07 (Asia/Yerevan).

Runtime revision: [`cc20b9d99dd5edca79e2e859ea5614464d8f885e`](https://github.com/genxnetwork/flan/commit/cc20b9d99dd5edca79e2e859ea5614464d8f885e).
The subsequent README and report changes do not change executable code.

**Result: PASS** for the installed global ancestry workflow on synthetic data.

## Environment

| Component | Recorded environment |
| --- | --- |
| End-to-end operating system | Ubuntu 22.04.5 LTS, Linux x86-64, Docker |
| Container resources | 2 CPUs, 4 GiB memory limit |
| Python | 3.10.12 |
| PyTorch | 2.0.0+cpu |
| PyTorch Lightning | 2.0.2 |
| Hydra / OmegaConf | 1.3.2 / 2.3.0 |
| PLINK 2 | Bundled v2.00a4LM, 64-bit Intel, 26 Apr 2023 |
| Source-install check | macOS arm64, Python 3.10.22, Poetry 2.5.2 |
| Wheel build backend | poetry-core 2.5.0 |

The Linux runtime used the versions exported from `poetry.lock`, with the official PyTorch 2.0.0 CPU wheel in place of the CUDA build; CUDA-only dependencies were omitted. No dependency versions in the repository lockfile were changed. The final Linux regression and end-to-end checks ran with the container network disconnected.

## Checks and results

| Check | Result |
| --- | --- |
| `poetry check` | PASS; legacy Poetry metadata produces deprecation warnings |
| Source installation with the committed lockfile and Python 3.10 | PASS |
| Build and install a wheel outside the source checkout | PASS |
| Wheel includes CLI, YAML configuration and bundled PLINK 2 | PASS |
| `flan --help` and `plink2 --version` in a separate environment without training dependencies | PASS |
| `pip check` in the Linux runtime | PASS |
| Instantiate the global, server and client default configurations | PASS |
| Regression tests | 32 passed |
| PLINK process launch | PASS; arguments and executable path are literal, shell metacharacters are not evaluated, child exit status is preserved |
| Concurrent prediction requests | PASS; six-sample and single-sample requests share a reference cache, preserve their own IDs/counts and remove private workspaces |
| Cache permissions | PASS; every surviving cache directory/file has no group or other permissions on POSIX |
| Reference transfer failures | PASS in regression tests; interrupted copies, truncated responses and timeouts leave no completed cache entry |
| Cache lifecycle | PASS; exclusive writers/shared readers, interrupted-prepare invalidation, generation checks, active-workspace retention and crash-workspace reclamation |
| Source integrity | PASS; fingerprints reject modified cached sources, lengthless responses require an expected SHA-256 digest, and panel rewrites publish atomically |
| Public API compatibility | PASS; package-root `FedPCAServer` import and successful PLINK stderr forwarding |
| Training batches | PASS; training, validation and test keep incomplete batches, including a training partition smaller than its batch size |
| Split validation | PASS; invalid fold counts and undersized populations fail clearly, valid three-fold splits retain every population |
| Federated bind configuration | PASS in regression tests; QC/PCA use validated loopback addresses and reject external/wildcard hosts |
| Complete synthetic `prepare → fit → predict` workflow | PASS; all 10 subprocesses exited with status 0 |
| README citation and BibTeX metadata | Matched the publisher's article and BibTeX export |

The regression suite covers CLI import without training dependencies, argument errors, missing prediction input without creating a cache, default configuration loading, shared fold-count overrides, consistent label encoding, PC column selection with family IDs, single-sample/constant-component scaling, complete validation/test batches, separate training/validation metric accumulation, literal process invocation, private cache permissions, interrupted/short transfers, download timeouts, Windows source-path classification, missing `HOME`, fold/population validation and loopback-only server bindings, cache generation/lifecycle guards, crash recovery, source integrity, atomic panel writes and public API compatibility. Remote-response and listener behavior are tested with controlled doubles; these checks do not establish a production federated transport or Windows runtime.

PLINK is launched with a list of arguments and explicit `shell=False`. `FLAN_PLINK2` is the caller's trusted local executable selection, not a value derived from reference files, prediction inputs or remote metadata. Process-launch tests exercise executable paths with spaces, argument whitespace/quotes, semicolons, command substitutions, backticks, pipes and nonzero exit status. The two generic dynamic-subprocess audit rules are annotated only at this audited call; there is no file-wide or repository-wide scanner exclusion.

## Synthetic workflow

The [smoke-test script](../scripts/smoke_test.py) generates 128 synthetic reference samples, 512 biallelic variants and a two-population panel with balanced `GBR` and `YRI` labels. It invokes the installed console commands from a separate output directory whose path contains a space. Production preparation, QC, PCA, training, checkpoint loading and prediction code are used; no workflow stage is mocked.

| Stage | Observed result |
| --- | --- |
| CLI help and configuration validation | Successful; configuration validation does not start preparation |
| Reference preparation | Local VCF/panel ingestion, variant/sample QC, stratified splitting and PCA completed |
| Prepared fold | 94 training, 12 validation and 12 test samples; 2 PCs |
| Training | 1 CPU epoch, batch size 4; `best_model.ckpt` written |
| Prediction with uncompressed `.pvar` | 6 report rows; sample IDs preserved; all labels belong to the training vocabulary |
| Prediction with compressed `.pvar.zst` | 1 report row; sample ID preserved; label belongs to the training vocabulary |
| Concurrent requests | Six-sample and single-sample reports independently retain the expected IDs, row counts and class vocabulary; temporary workspaces removed |
| Prediction outputs | `predictions.tsv` in each requested report directory |

Predictions use separate private temporary directories with OS leases while holding shared read locks on the trained reference cache. Preparation and fitting hold exclusive locks; completion markers bind trained checkpoints to a successful preparation generation. Unlocked workspaces left by a crashed process are reclaimed on the next cache open. A single Python workflow instance permits one prediction lifecycle on its owning thread. Concurrent requests must use distinct report directories; reference preparation/training must not modify the cache during prediction. POSIX cache directories are owner-only, the CLI uses a private umask, and existing cache data permissions are tightened without following symbolic links.

The script writes per-command logs and `summary.json`, including exit codes, output row counts, sample-ID checks and checkpoint presence, into its output directory. The output directory must be empty so an earlier reference cache cannot affect a new run.

## Reproduce

From a source checkout on Linux x86-64 with Python 3.10 and Poetry:

```bash
poetry env use python3.10
poetry install
poetry check
poetry build --format wheel
poetry run python -m unittest discover -s tests -v
poetry run python scripts/smoke_test.py --output-dir /absolute/path/to/empty-output-directory
```

A standard Linux `poetry install` may install CUDA libraries from the lockfile even when the smoke test selects CPU execution. The recorded CPU-only environment is identified explicitly above.

## Validation limits

- The full 1000 Genomes VCF was not downloaded or used for training. Its HTTPS endpoint was reachable and reported a 782,884,333-byte VCF; the reference population panel header was inspected.
- The end-to-end trial used one fold and one epoch. The default five-fold, 1,024-epoch training run was not executed.
- Federated server/client configurations were instantiated; a networked federated preparation or training session was not run. The experimental Flower implementation has no native peer authentication; server binds are restricted to loopback, with remote peers requiring separately authenticated encrypted tunnels on a trusted host. Federated `fit` and `predict` are not implemented by the current CLI.
- The trial establishes executable workflow and file-format compatibility. It does not benchmark ancestry accuracy or reproduce the paper's scientific results.
- Other Python versions, operating systems, GPU execution and large-cohort resource requirements were not validated by the Linux end-to-end run.
