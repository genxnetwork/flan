# Training, batches and metrics

[Package guide](../README.md) · [Configuration](../configs/README.md)

## Features and labels

`loader.py` reads named PLINK PC score columns and aligns reference rows to their phenotype IDs. Training population labels define the class vocabulary; validation/test labels are encoded against that same vocabulary. Unknown labels fail explicitly. Global prediction maps classifier indices through the fold-0 training vocabulary. Federated clients instead encode against `federation.classes`, so a local class subset retains the same indices on every node. Federated prediction uses the shared vocabulary saved alongside the aggregated checkpoint.

The global MLP has hidden widths 800 and 200 with SELU activations and one output per training class. Training uses cross-entropy, SGD and an exponential learning-rate schedule. The configured global workflow fits each fold and saves its best validation-loss checkpoint; inference currently loads fold 0. In federated mode, each client trains the same architecture locally and the server aggregates parameters weighted by training sample count; the final aggregated weights are saved on the server and participating clients. See [configuration defaults](../configs/README.md#global-defaults).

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
