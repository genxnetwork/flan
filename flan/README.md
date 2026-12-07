# Package guide

[Project overview](../README.md) · [Documentation index](../docs/README.md)

## Runtime map

| Module | Responsibility |
| --- | --- |
| `cli.py` | Argument parsing, Hydra composition and console entry points for `flan` and `plink2` |
| `glbl.py` | Global preparation, training, inference and report lifecycle |
| `node.py`, `server.py` | Federated preparation, FedAvg fitting and client-side prediction |
| [configs](configs/README.md) | Packaged YAML defaults and mode-specific configuration groups |
| [preprocess](preprocess/README.md) | Reference acquisition, QC and sample partitions |
| [pca](pca/README.md) | PLINK PCA training/projection and federated reference aggregation |
| [nn](nn/README.md) | Feature/label loading, Lightning data modules, classifier and metrics |
| [utils](utils/README.md) | Cache paths, locks, readiness markers and PLINK execution |
| [fl_engine](fl_engine/README.md) | Bounded Flower stages and ancestry FedAvg; separate historical experiment adapters |

The installed console entry points live in `flan.cli`. Configuration and the bundled executable are package data. Source-checkout helper scripts live in `scripts/`; they are not application entry points.

`flan.__init__` exposes an explicit lazy API through `__all__`. Importing the CLI or printing help does not load training dependencies. Accessing a public workflow class imports its implementation on demand. Configuration `_target_` values name the relevant classes directly or use these public exports.

The installed `deep_ancestry` compatibility package forwards public root names lazily, so older targets such as `deep_ancestry.GlobalArgs` resolve to the canonical FLAN class. New configurations should use `flan`; the compatibility package does not alias submodules.

## Python workflow contract

Build `GlobalArgs` from the [packaged configuration](configs/README.md) or the corresponding dataclasses, then construct `GlobalAncestry(args)`.

- `prepare()` acquires an exclusive cache lock and publishes preparation readiness only after all stages succeed.
- `fit()` requires a completed preparation and holds an exclusive lock. A successful fit records the preparation generation used by its checkpoints.
- Global or client prediction is one lifecycle: `prepare_for_prediction()`, `predict()`, then `close()` in a `finally` block. All three calls belong to the same thread. Setup retains a shared cache lock and a private workspace until `close()`.
- Use separate workflow instances for concurrent requests and separate report directories. Overlapping prediction setup or cleanup from another thread raises a clear error.

`AncestryServer.prepare()/fit()` coordinate reference/model aggregation; `NodeAncestry.prepare()/fit()/predict()` keep local genotype processing and inference on the data node. FedAvg checks the shared class order, PCA fingerprint, round settings and model tensor shapes before accepting updates.

The CLI manages prediction cleanup automatically. Direct library callers are responsible for `close()`. Cache locking is designed for a local filesystem on one host; it is not distributed coordination.

Partial server/client preparation requires an explicit `federation.cohort_id` saved during full preparation and validates the saved processing-configuration fingerprint before reusing prerequisites. Assign a new cohort ID whenever the participating data nodes change, then prepare fully with all participants. The default null ID permits full preparation only. Changing processing settings also requires full preparation; training/prediction settings and transport retries can change independently. See the [cohort contract](configs/README.md#federated-groups).

For the actual operating environment and supported checks, see [runtime validation](../docs/validation.md). For server/client operation and transport boundaries, see the [federated guide](../docs/federated.md).
