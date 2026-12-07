# Training, batches and metrics

[Package guide](../README.md) · [Configuration](../configs/README.md)

## Features and labels

`loader.py` reads named PLINK PC score columns and aligns reference rows to their phenotype IDs. Training population labels define the class vocabulary; validation/test labels are encoded against that same vocabulary. Unknown labels fail explicitly. Global prediction maps classifier indices through the fold-0 training vocabulary. Federated clients instead encode against `federation.classes`, so a local class subset retains the same indices on every node. Federated prediction uses the shared vocabulary saved alongside the aggregated checkpoint.

The global MLP has hidden widths 800 and 200 with SELU activations and one output per training class. Training uses cross-entropy, SGD and an exponential learning-rate schedule. The configured global workflow fits each fold and saves its best validation-loss checkpoint; inference currently loads fold 0. In federated mode, each client trains the same architecture locally and the server aggregates parameters weighted by training sample count; the final aggregated weights are saved on the server and participating clients. See [configuration defaults](../configs/README.md#global-defaults).

Sample IIDs must be present and unique. PCA scores must match the phenotype IID set exactly and are reordered to phenotype order; missing/extra samples and non-finite scores fail explicitly. Missing phenotype labels fail before class encoding. `load_phenotype(..., keep_iids=[...])` permits an explicit subset/order, but every requested IID must exist.

IIDs are literal strings, including `NA`, `null` and leading-zero values. Requested IIDs are checked for duplicates after string conversion. Label vocabularies retain the raw label type, so library callers using numeric classes get consistent encoding too; the ancestry CLI still requires its supported population labels.

### Sequence diagram for IID-aligned phenotype and PCA loading

Adapted from the [Sourcery sequence diagram on PR #4](https://github.com/genxnetwork/flan/pull/4#issuecomment-4707290630), updated to the validated loading contract. The global vocabulary comes from training labels; federated callers supply the shared vocabulary.

```mermaid
sequenceDiagram
    participant Caller
    participant Loader as LocalDataLoader
    participant Cache as FileCache
    participant Labels as Phenotype loading and validation
    participant PCs as load_plink_pcs

    Caller->>Loader: load(cache, fold, classes)
    Loader->>Labels: Read training labels if classes not supplied
    Labels->>Labels: Validate IIDs and labels before encoding
    Labels-->>Loader: Training vocabulary
    loop train, val, test
        Loader->>Cache: phenotype_path(fold, part)
        Cache-->>Loader: Label table path
        Loader->>Labels: Load labels with the same vocabulary
        Labels->>Labels: Reject missing labels, invalid IIDs, unknown classes
        Labels-->>Loader: y_part in phenotype row order
    end
    loop train, val, test
        Loader->>Cache: pca_path(fold, part, sscore)
        Cache-->>Loader: PCA score path
        Loader->>PCs: Load PCs ordered by phenotype table
        PCs->>PCs: Validate unique IIDs and finite PC columns
        alt PCA and phenotype IID sets match exactly
            PCs->>PCs: Reorder PC rows to phenotype order
            PCs-->>Loader: X_part
        else Missing or unexpected IIDs
            PCs-->>Caller: ValueError with mismatch counts
        end
    end
    Loader-->>Caller: X and Y with matching sample order
```

## `batch_size` and `drop_last`

`train.batch_size` controls training batch size. In the Python `DataModule(x, y, batch_size, drop_last=False)` API, `drop_last` applies only to the final incomplete **training** batch.

| Training samples / batch size | `drop_last=False` (default) | `drop_last=True` |
| --- | --- | --- |
| 12 / 16 | One batch of 12 | No training batches |
| 35 / 16 | Batches of 16, 16, 3 | Batches of 16, 16 |

The default retains every sample and lets small valid partitions train. Setting `True` is an explicit library-level choice to discard the remainder; it is not a global YAML option. Validation, test and prediction loaders always retain incomplete batches.

## Metrics and completion

Training and validation accumulate metrics separately. Epoch metrics use batch sample counts as weights, which matters when the last batch is smaller. Validation loss selects the checkpoint. A successful fit publishes a marker for the current prepared generation; a failed fit cannot authorize prediction from partial or older checkpoints.

MLflow tracks global runs and local federated training rounds; `MLFLOW_TRACKING_URI` can select a separate tracking location. Training closes its run even when a stage fails. The [smoke script](../../scripts/README.md) keeps its tracking output inside its own output directory.

The [validation report](../../docs/validation.md) records execution results. It does not benchmark ancestry accuracy or reproduce the paper's scientific experiment.
