# Federated Learning ANcestry (FLAN)

FLAN is a research Python package for genetic ancestry inference. Its global workflow prepares reference genotypes, computes PLINK principal components, trains an MLP classifier and predicts population labels for new samples. Its federated workflow keeps individual genotype files on clients while aggregating variant/frequency summaries, a common PCA basis and model updates on a server. Clients train with a shared population vocabulary and predict locally from the aggregated model.

The [runtime validation report](docs/validation.md) records the environment, executed checks, observed results and scientific limits. A successful synthetic run establishes execution and file compatibility; it does not reproduce the paper's accuracy results.

| Workflow | CLI status | Validation |
| --- | --- | --- |
| Global `prepare → fit → predict` | Available | Installed-wheel Linux CPU workflow, including concurrent predictions |
| Federated server `prepare → fit` | Available | Real loopback server and two clients; common PCA and FedAvg aggregation |
| Federated client `prepare → fit → predict` | Available | Matching aggregated checkpoints and local prediction reports |

## Getting started

### 1. Install from source

Use Python **3.10** and Poetry. The committed dependency set was installed with Python 3.10; other Python versions have not been validated. The bundled PLINK 2 executable requires **Linux x86-64**.

```bash
git clone https://github.com/genxnetwork/flan.git
cd flan
poetry env use python3.10
poetry run python --version
poetry install
poetry run flan --help
poetry run plink2 --version
```

On another platform, select a compatible executable from the [PLINK 2 project](https://www.cog-genomics.org/plink/2.0/):

```bash
export FLAN_PLINK2="/absolute/path/to/plink2"
```

`FLAN_PLINK2` is trusted local configuration selecting a program, not a shell command. Arguments reach that program literally. See [binary and platform requirements](flan/bin/README.md). A Linux lockfile installation can include CUDA libraries even when execution selects CPU; the validation report identifies its CPU-only environment explicitly.

For an existing Poetry project, FLAN can also be added as a dependency with `poetry add git+https://github.com/genxnetwork/flan.git`. The repository's smoke script and tests require a source checkout.

### 2. Try the small offline workflow

From the checkout:

```bash
poetry run python scripts/smoke_test.py --output-dir "$(mktemp -d)/synthetic run"
```

This creates synthetic reference and prediction data, prepares one fold, trains for one CPU epoch, and verifies single and concurrent predictions. It downloads no reference data. Logs and `summary.json` are written to the printed output directory. See the [script guide](scripts/README.md) for its checks and output contract.

For the complete server/two-client workflow, also from the checkout:

```bash
poetry run python scripts/federated_smoke_test.py --output-dir "$(mktemp -d)/federated run"
```

This runs real local RPCs for reference preparation, two rounds of FedAvg, and client-side prediction. See the [federated guide](docs/federated.md) to run your own nodes and the [script guide](scripts/README.md#federated-trial) for alternative PCA/label scenarios.

### 3. Prepare a real reference and fit

Review the [configuration guide](flan/configs/README.md), then inspect the composed defaults:

```bash
poetry run flan global prepare --check-config
poetry run flan global prepare
poetry run flan global fit train.accelerator=cpu
```

The default source is the 1000 Genomes Affymetrix VCF and population panel. The VCF alone is about **783 MB**. Defaults use **five folds, ten PCs and 1,024 epochs**, so this is substantially larger than the synthetic trial. Reference data and trained models are not bundled.

To supply local reference files, set `source.link` to a **gzip-compressed VCF** and `source.panel` to its tab-separated population panel. Use a fresh `cache.path` when changing reference data. [Input formats and population requirements](flan/preprocess/README.md) and [override examples](flan/configs/README.md#local-reference) describe the contract.

`fit` consumes a successfully prepared cache. Keep the same cache, fold count and PC settings throughout preparation, fitting and prediction. Completion markers prevent an interrupted preparation or fit from being treated as ready.

### 4. Predict new samples

Prediction takes a PLINK 2 prefix with `.pgen`, `.psam` and either `.pvar` or `.pvar.zst`. Convert a VCF first if necessary:

```bash
poetry run plink2 --vcf /absolute/path/to/sample.vcf.gz --make-pgen --out /absolute/path/to/sample
poetry run flan global predict predict.pfile=/absolute/path/to/sample predict.report_dir=/absolute/path/to/report train.accelerator=cpu
```

Replace the example paths. `predict.pfile` has **no extension**; it is not a VCF filename. `predictions.tsv` contains the input sample metadata and an `Ancestry` label per sample. The current prediction implementation uses **fold 0** of the trained reference, rather than ensembling all folds.

Concurrent predictions use private workspaces and shared read locks. Give them different report directories. Preparation and fitting take exclusive locks and wait for active readers. See [cache lifecycle and privacy](flan/utils/README.md).

## Configuration and operation

Pass Hydra overrides as `key=value`, without a leading `--`; `--check-config` composes and instantiates configuration without starting a workflow. Values with spaces should be quoted as shown in the [configuration guide](flan/configs/README.md).

The cache defaults to `~/.cache/deep_ancestry`, resolved through the platform home-directory API. Existing default locations are preserved. An older cache without current workflow/completion metadata must successfully complete `prepare` and `fit` once before prediction. A cache belongs to one CLI role; use distinct global, server and client caches. Use a dedicated cache directory on a local filesystem on one host.

`train.batch_size` defaults to 16. The last incomplete training batch is retained, including when the whole training partition is smaller than the batch size. In the Python `DataModule` API this is `drop_last=False`; an explicit `True` discards that final training batch. Validation and test always retain all samples. See [training and metrics](flan/nn/README.md).

The CLI uses a private umask for new files. Cached genomic files and directories are owner-only on POSIX; existing cache permissions are tightened and cache symlinks are rejected. Keep external inputs and report directories private too: a umask does not change permissions of pre-existing external files.

## Documentation

| Task | Guide |
| --- | --- |
| Change defaults, use local data or shorten training | [Configuration](flan/configs/README.md) |
| Understand input formats, QC and splitting | [Preprocessing](flan/preprocess/README.md) |
| Understand PCA and prediction projection | [PCA](flan/pca/README.md) |
| Understand batches, labels and model metrics | [Training](flan/nn/README.md) |
| Manage cache integrity, locks and recovery | [Cache and process utilities](flan/utils/README.md) |
| Resolve an execution error | [Troubleshooting](docs/troubleshooting.md) |
| Run a server and federated data clients | [Federated workflow and transport](docs/federated.md) |
| Find modules and Python lifecycle contracts | [Package guide](flan/README.md) |
| Run verification or contribute a change | [Tests](tests/README.md), [validation report](docs/validation.md) |

The [documentation index](docs/README.md) links these guides by audience.

## License

FLAN is licensed under the [GNU General Public License v3.0 (GPLv3)](LICENSE).

Third-party software retains its own license terms. The bundled [PLINK 2 executable is licensed under GPLv3](https://github.com/chrchang/plink-ng/blob/master/2.0/COPYING).

The related research article is separately published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated on its [publication page](https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2024.1266031/full).

## Citation

If you use `flan` in your research, please cite the related paper:

Kolobkov, D., Mishra Sharma, S., Medvedev, A., Lebedev, M., Kosaretskiy, E., and Vakhitov, R. (2024). [Efficacy of federated learning on genomic data: a study on the UK Biobank and the 1000 Genomes Project](https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2024.1266031/full). *Frontiers in Big Data*, **7**, 1266031. [doi:10.3389/fdata.2024.1266031](https://doi.org/10.3389/fdata.2024.1266031).

BibTeX:

```bibtex
@article{kolobkov2024efficacy,
  author = {Kolobkov, Dmitry and Mishra Sharma, Satyarth and Medvedev, Aleksandr and Lebedev, Mikhail and Kosaretskiy, Egor and Vakhitov, Ruslan},
  title = {Efficacy of federated learning on genomic data: a study on the {UK Biobank} and the {1000 Genomes Project}},
  journal = {Frontiers in Big Data},
  volume = {7},
  pages = {1266031},
  year = {2024},
  doi = {10.3389/fdata.2024.1266031},
  url = {https://doi.org/10.3389/fdata.2024.1266031}
}
```

## Contributing

Open an issue or pull request at [genxnetwork/flan](https://github.com/genxnetwork/flan). For runtime changes, run the regression suite and the synthetic workflow, update the affected guide, and report the tested scope and limits. See the [test guide](tests/README.md).
