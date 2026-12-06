# Documentation

Start with the [project README](../README.md) to install FLAN and run a small offline trial.

## Using FLAN

- [Configuration](../flan/configs/README.md): defaults, Hydra overrides, local references and CPU training.
- [Input preparation](../flan/preprocess/README.md): VCF/panel contracts, QC, splits and transfer integrity.
- [Troubleshooting](troubleshooting.md): errors and recovery actions.
- [Cache lifecycle](../flan/utils/README.md): private storage, locking, generation markers and crash recovery.
- [Federated scope](federated.md): server/client preparation, FedAvg fitting, local prediction and transport requirements.

## Understanding or changing FLAN

- [Package map and Python API lifecycle](../flan/README.md).
- [PCA and projection](../flan/pca/README.md).
- [Neural model, batches and metrics](../flan/nn/README.md).
- [Federation module status](../flan/fl_engine/README.md).
- [Bundled PLINK](../flan/bin/README.md).
- [Smoke script](../scripts/README.md) and [regression suite](../tests/README.md).

## Evidence

The [runtime validation report](validation.md) is the single record of tested versions, commands, results and limits. Module guides describe behavior and contracts; they do not imply that every platform or federated experiment has been validated.
