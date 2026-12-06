# PCA and projection

[Package guide](../README.md) · [Training](../nn/README.md)

The validated global path uses PLINK 2 through `local_plink.PCA`.

- `fit()` computes PCs and allele weights separately for each training fold, writes allele counts and the training variant list.
- `transform()` projects that fold's training, validation and test genotypes using the training weights/frequencies and writes score tables and available PC1/PC2 plots.
- `predict()` projects the current request using fold-0 training weights and frequencies. The request's input and score prefix belong to its isolated workspace; reference artifacts stay in the shared cache.

Each global training fold applies `--mac 1` before writing its PCA weights, frequencies and variant list, excluding variants fixed in that training partition. Every projection uses that training variant list and its saved frequencies. Validation/test/prediction data are not filtered by their own minor allele counts: a variant can be fixed in a small target cohort while remaining informative in the reference. See the [PLINK PCA projection protocol](https://www.cog-genomics.org/plink/2.0/score#pca_project).

The score loader selects named `PC<number>_AVG` columns, so an optional family-ID column cannot be mistaken for a feature. `pca.n_components` must match the prepared cache; completion markers detect fold/PC setting changes. The current inference path uses fold 0, not an ensemble across fitted folds.

The global workflow rescales validation/test/prediction component spread relative to training spread. Constant or single-sample components keep a finite scale. This behavior is part of the current implementation; the synthetic execution trial is not evidence of scientific accuracy on a new cohort.

## Federated reference

`federated_plink.py` aggregates allele counts from training samples, verifies common variant/allele ordering, and constructs a shared PCA coordinate system. Local PLINK output contains both REF and ALT allele-weight rows; one ALT-coded row per variant defines the matrix coordinates. Components are aligned by variant ID before aggregation.

`pstack` stacks weighted local components before SVD. `pcov` sums local feature covariance matrices before eigendecomposition; its dense variant-by-variant matrices require substantially more memory as variant count grows. Both methods publish the same common ALT-coded weight table to all participants, rather than retaining a different local scale on each node.

Frequency aggregation and PCA use separate ports. Clients project training/validation/test data through the shared weights and frequencies; model fitting verifies the resulting reference fingerprint. See the [federated workflow](../../docs/federated.md) and [recorded loopback trials](../../docs/validation.md).
