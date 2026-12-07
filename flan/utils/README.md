# Cache and process utilities

[Package guide](../README.md) · [Troubleshooting](../../docs/troubleshooting.md)

## Private cache

`FileCache` owns a dedicated directory, defaulting to `~/.cache/deep_ancestry`. Home resolution works when `HOME` is absent. Choose a fresh directory when changing references; use the same cache and fold/PC settings for a complete workflow.

On POSIX, the root and subdirectories are owner-only (`0700`), and existing cache files are tightened to `0600`. Cache symlinks are rejected before changing their target permissions. A root containing unrelated entries is rejected before permission migration; use a dedicated empty or recognized FLAN cache directory. The CLI and standalone PLINK wrapper use umask `077` for new files. External input/output files that already exist are outside the cache permission migration; keep their directories private.

Typical global cache contents:

```text
reference-cache/
  .operation.lock
  .workflow.json              # global/client/server artifact role
  .prepared.json
  .fitted.json
  .federation.json            # Federated class/reference/run metadata, when fitted
  affymetrix.vcf.gz
  affymetrix.vcf.gz.verified.json
  source.panel.tsv
  source.panel.tsv.verified.json
  keep.samples
  genotypes/                  # Full PGEN set and per-fold genotypes/PCA/scores
  ids/fold_0/                 # train/val/test sample lists
  phenotypes/                 # Normalized panel and per-fold labels
  plots/
  checkpoints/fold_0/best_model.ckpt
```

The actual fold directories follow `cache.num_folds`. Temporary prediction directories and their lease files appear only while requests are active or awaiting crash cleanup.

## Locks and generations

Global, server and client preparation/training are exclusive cache operations. Prediction holds a shared read lock from setup through cleanup, so independent predictions can coexist and writers wait. The downloader also serializes its full transform when called directly. Nested operations on the same cache/thread are reentrant; upgrading a shared operation to a writer is rejected.

Each workflow claims its cache as `global`, `client` or `server`; another CLI mode cannot reinterpret its class/PCA artifacts. An older untyped cache must complete preparation/fitting under its claimed role before use.

Preparation first invalidates readiness, then publishes `.prepared.json` only after all source, QC, split and PCA stages succeed. Fit invalidates model readiness before training and publishes `.fitted.json` after every fold completes. These markers bind the model to the preparation generation. Fit rejects incomplete preparation; prediction rejects an incomplete fit or a model from another generation.

Caches created before completion markers must successfully complete preparation and fitting once. Existing cache files are retained; a location change is not performed automatically. Do not edit markers manually to bypass a failure.

`.prepared.json` also records `pipeline_version=2`, binding the artifacts to allele-qualified variant IDs and the retained training PCA basis. Missing/different versions are rejected by both fitting and prediction, regardless of matching fold/PC settings. Rerun full preparation and fitting to upgrade. Partial server/client preparation requires a completed compatible cache; it cannot certify legacy or interrupted artifacts by skipping earlier stages. [Existing deployment paths](../configs/README.md#existing-deployments) can be preserved explicitly.

Server/client preparations also record a canonical fingerprint of their processing configuration. Client fingerprints include streamed SHA-256 digests of the selected PGEN, PSAM and PVAR/PVAR.ZST input files, so replacing their contents at the same prefix also requires full preparation. Each temporary source copy is checked against the recorded digest before publication. Inputs must remain readable and stable during preparation, including partial reruns; verification reads each file with bounded memory. Matching fold/PC counts alone do not suffice. Changed processing settings or a missing fingerprint require full preparation. Partial preparation also requires an explicit unchanged [cohort ID](../configs/README.md#federated-groups) saved during full preparation. Transport addresses/retry timeouts, prediction destinations and training hyperparameters do not enter this preparation fingerprint.

Locks coordinate processes on one host/local filesystem. They are not a protocol for a cache shared across federation hosts.

## Atomic files and source integrity

`atomic_path()` writes a private temporary file beside its destination and replaces the destination after success. Reference copies/downloads, verification manifests, normalized panels and completion markers use this pattern.

Raw source reuse requires a matching source identity and SHA-256 fingerprint. Unverified or modified cached sources are acquired again. Gzip/VCF and panel structure are validated; a remote response without `Content-Length` additionally requires the caller's expected digest. See [source settings](../configs/README.md#local-reference).

## Prediction leases and cleanup

Each request creates a unique private workspace after acquiring its OS-lock lease. Inputs, filtered genotypes and score tables stay inside that workspace. Normal CLI cleanup removes the directory and lease. After abrupt process death, the OS releases the lease; the next cache opening reclaims a workspace only if its lease can be acquired without blocking. Active requests are preserved. If workspace removal fails, its unlocked lease remains so a later cache opening can retry cleanup.

Library callers must close their workflow in a `finally` block. One workflow instance supports one prediction lifecycle on its owning thread; separate instances are required for concurrent requests. See the [Python lifecycle contract](../README.md#python-workflow-contract).

## PLINK invocation

`run_plink()` expands list-valued options into separate arguments and forwards successful stdout/stderr. Nonzero exit status becomes an error. The console wrapper selects the bundled binary or trusted `FLAN_PLINK2` path, passes an argument list with `shell=False`, and preserves the child's exit status. Shell quoting functions must not be applied to individual argv values.
