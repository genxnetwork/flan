# Runtime validation

Validation date: **2026-12-06 UTC / 2026-12-07 Asia/Yerevan (UTC+04:00)**.

Runtime revision: [`b4695a7b4da89913317de0c67ecbdc465a2c569d`](https://github.com/genxnetwork/flan/commit/b4695a7b4da89913317de0c67ecbdc465a2c569d).
Subsequent documentation changes do not change executable code.

**Result: PASS** for installed global and federated ancestry workflows on synthetic data.

Subsequent pipeline checks are recorded in the [PR #4 validation](#pipeline-edge-case-validation-pr-4).

## Environment

| Component | Recorded environment |
| --- | --- |
| End-to-end operating system | Ubuntu 22.04.5 LTS, Linux x86-64, Docker |
| Container resources | 2 CPUs, 4 GiB memory limit |
| Python | 3.10.12 |
| PyTorch / Lightning | 2.0.0+cpu / 2.0.2 |
| Flower | 1.4.0 |
| Hydra / OmegaConf | 1.3.2 / 2.3.0 |
| NumPy / pandas | 1.24.3 / 2.0.1 |
| PLINK 2 | Bundled v2.00a4LM, 64-bit Intel, 26 Apr 2023 |
| Source-install check | macOS arm64, Python 3.10.22, Poetry 2.5.2 |
| Wheel build backend | poetry-core 2.5.0 |

The Linux environment used the dependency versions exported from `poetry.lock`, with the official PyTorch 2.0.0 CPU wheel in place of its CUDA build and CUDA-only dependencies omitted. The lockfile was unchanged. Tests ran from outside the checkout against the installed wheel. The final Linux regression and end-to-end checks ran with the container's external network disconnected; federated processes communicated over loopback.

## Checks and results

| Check | Result |
| --- | --- |
| `poetry check` | PASS; existing Poetry metadata emits deprecation warnings |
| Source dependency installation with the committed lockfile and Python 3.10 | PASS |
| Wheel build/install; packaged CLI, YAML, federated runtime and bundled PLINK | PASS |
| `flan --help` / `plink2 --version` without training dependencies | PASS in a separate wheel environment |
| Linux `pip check` | PASS |
| Regression suite | **52 passed** on Linux; also passed on macOS with loopback access |
| Default global/server/client configuration; documented typed optimizer override | PASS |
| Global `prepare → fit → predict` | PASS; **10 CLI subprocesses**, including concurrent inference |
| Federated P-STACK `prepare → fit → predict` | PASS; **14 CLI subprocesses**, server and two clients, two FedAvg rounds |
| Federated P-COV with disjoint local classes | PASS; **14 CLI subprocesses**, server and two clients, one FedAvg round |
| Documentation | Local links/anchors and Bash syntax checked; citation/BibTeX matched the publisher |

Regression coverage includes literal PLINK argument handling and exit status, visible successful stderr, shared class encoding, named PC columns, finite scaling, sample-weighted phase metrics, retained partial batches, fold/population validation, string-preserved sample/family IDs, source timeouts/digests/structure, paired global inputs, private cache permissions, unrelated-directory rejection, workflow roles, generation markers, shared/exclusive locks and workspace lease recovery.

Federation tests cover model tensor shape/dtype/finite-value validation before mutation, weighted aggregation, checkpoint loading, a shared vocabulary with a missing local class, fixed cohorts, bounded waits, equivalent P-STACK/P-COV subspaces, ALT-coded PLINK weight selection and standard/legacy client inputs. A real three-process RPC failure test makes final server evaluation fail after clients have evaluated: clients receive failure rather than successful completion. Listener cleanup is tested on failure too. Controlled doubles are used for selected transfer and listener errors; the end-to-end workflows below use actual PLINK, Lightning and Flower stages.

PLINK receives an executable and argument list with explicit `shell=False`. `FLAN_PLINK2` is trusted local program selection. Process tests include spaces, quotes, semicolons, command substitutions, backticks, pipes and nonzero exit codes. Scanner annotations apply only to two generic dynamic-subprocess audit rules at this reviewed call.

## Global trial

The [global script](../scripts/smoke_test.py) generated **128 reference samples, 512 variants and balanced GBR/YRI labels**. It used one fold, two PCs, batch size four and one CPU epoch. After QC, the prepared fold contained 94 training, 12 validation and 12 test samples. A best-model checkpoint was written and loaded for prediction.

| Prediction input | Verified output |
| --- | --- |
| Six samples with plain `.pvar` | Six report rows, exact IDs and labels in the training vocabulary |
| One sample with `.pvar.zst` | One report row; leading-zero ID `0001` preserved |
| Both requests concurrently against one reference cache | Independent correct reports and removed private workspaces |

Paths containing spaces were exercised. Every surviving cache entry had no group/other permissions on POSIX.

## Federated trials

The [federated script](../scripts/federated_smoke_test.py) generated two local datasets of **64 samples each and 512 variants**. Each trial started a server and two independent clients for preparation and fitting, then stopped the server before client prediction. Fourteen CLI subprocesses covered input conversions, configuration checks, three preparation processes, three fitting processes and two conversion/prediction pairs.

| Scenario | Shared PCA | Labels on clients | Training |
| --- | --- | --- | --- |
| P-STACK | Two PCs | Both GBR/YRI on each client | Two FedAvg rounds, one local CPU epoch per round |
| P-COV | Two PCs | Client 0: GBR only; client 1: YRI only | One FedAvg round, one local CPU epoch |

Both trials verified byte-identical final model tensors on the server and both clients; matching PCA fingerprints, federation run IDs and shared two-class vocabularies; and successful preparation/fitting markers. The server cache contained no individual PGEN or PSAM files. Client predictions produced six and one rows with exact IDs, including `0001`, and labels from the shared fitted vocabulary. Plain/compressed variant inputs, private cache permissions and prediction-workspace cleanup passed.

These runs exercised local input normalization, variant intersection, aggregate training frequencies, ALT-aligned shared PCA, local training, sample-weighted FedAvg, checkpoint publication/loading and local inference without workflow mocks.

## Reproduce

From a source checkout on Linux x86-64 with Python 3.10 and Poetry:

```bash
poetry env use python3.10
poetry run python --version
poetry install
poetry check
poetry build --format wheel
poetry run python -m unittest discover -s tests -v
poetry run python scripts/smoke_test.py --output-dir "$(mktemp -d)/global trial"
poetry run python scripts/federated_smoke_test.py --output-dir "$(mktemp -d)/pstack trial"
poetry run python scripts/federated_smoke_test.py --pca-method pcov --rounds 1 \
  --disjoint-labels --output-dir "$(mktemp -d)/pcov trial"
```

Each script requires a new/empty output directory and records commands, exit statuses, logs and a `summary.json` whose final `passed` field is true only after all assertions succeed. See the [script guide](../scripts/README.md) for output contracts. Generated data, logs, environments and working PR-management tools are kept outside version control.

A standard Linux lockfile installation can include CUDA libraries even for CPU execution. The recorded CPU-only environment is identified above.

## Validation limits

- The full 1000 Genomes reference and default five-fold, 1,024-epoch training run were not executed. The default HTTPS endpoint was checked separately; its VCF was approximately 783 MB.
- The trials establish execution, protocol and file compatibility. They do not benchmark ancestry accuracy or reproduce the paper's scientific results.
- Federation was tested on one Linux host over real loopback RPCs. Multi-host/SSH deployment, untrusted participants, native peer authentication, differential privacy and secure aggregation were not validated. See the [transport assumptions](federated.md#ports-transport-and-failure-handling).
- GPU execution, other Python versions, a full Windows runtime and large-cohort memory/performance requirements were not validated. macOS source/test checks do not establish bundled-binary compatibility there.

## Pipeline edge-case validation (PR #4)

Validation date: 2026-12-07 (UTC and Asia/Yerevan). Runtime revision: [`ad8f60292434da7d71d057bed8b5eca216f48bf1`](https://github.com/TheVidz/flan/commit/ad8f60292434da7d71d057bed8b5eca216f48bf1).

Python/model/RPC processes ran on macOS 27.2.1 arm64 with Python 3.10.22, PyTorch 2.0.0, Lightning 2.0.2 and Flower 1.4.0. The unchanged bundled Linux x86-64 PLINK binary ran in a networkless Ubuntu container through a local executable wrapper, with only the checkout and trial directory mounted. This is a mixed-host source-runtime check, distinct from the installed-wheel Linux baseline above. Native `pip check` reports unsupported platform tags for the legacy torch/grpcio wheels: their WHEEL metadata declares x86-64 while the installed binaries are arm64/universal2. The corresponding cached wheel archives contain the same platform-tag discrepancy. The execution checks below passed; a clean native dependency-platform check is not claimed.

| Check | Observed result |
| --- | --- |
| Regression suite | 76 passed, including exact IID alignment, numeric labels, literal NA-like IDs, partition-specific data, portable profiles and legacy targets |
| Global edge-case trial | 10 successful CLI processes plus one expected failure; 128 samples, 513 input records / 512 distinct variants, one fold, two PCs and one CPU epoch |
| Missing IDs at the same position | Unique chromosome/position/REF/ALT IDs generated; an existing named ID retained |
| Identical/conflicting duplicate records | Exact prepared count equals 512 distinct variants; identical records collapsed and conflicting genotype data rejected before readiness |
| Fixed reference variants retained through QC | Both verified present after initial QC, then excluded from the training PCA variant list; projection used training frequencies and variants |
| Single/concurrent predictions | Correct six-/one-sample reports, exact IDs including `null` and `0001`, private cache permissions and workspace cleanup |
| Federated regression | Real server/two-client P-STACK preparation, two FedAvg rounds and local predictions passed; final models/reference metadata matched |
| Cache upgrades | Unversioned/older/future preparation contracts rejected before fit/predict; partial preparation requires an explicit unchanged cohort ID, rejects changed QC/PCA configurations or source-file contents at the same path and cannot certify legacy artifacts; current contract accepted |
| Source-copy consistency | A controlled source change between fingerprinting and copying is rejected before the copy is published |
| Configuration | Node/server roots stable across working directories, environment overrides resolved, report profile instantiated |
| Process audit | Wheel-checker arguments remain literal without shell evaluation; nonzero child status is propagated |
| Packaging | Built wheel installed in a temporary environment outside the checkout; module provenance, legacy Hydra target, help and report profile passed. A controlled wheel omitting the compatibility namespace failed the check |

Run the global case from the checkout with a compatible PLINK executable:

```bash
poetry run python scripts/smoke_test.py --missing-variant-ids --monomorphic-variants --duplicate-variants \
  --output-dir "$(mktemp -d)/pipeline edge cases"
```

`--monomorphic-variants` sets initial QC to `--maf 0` for this fixture; training PCA still excludes fixed variants with `--mac 1`. It does not apply target-cohort allele-count filtering during projection. The scripts write per-command logs and checked `summary.json` outputs outside the repository. These trials retain the scientific and deployment limits stated above.
