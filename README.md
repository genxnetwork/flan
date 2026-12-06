# Federated Learning ANcestry

This Python package provides a robust and efficient solution to predict an individual's genetic ancestry using genomic data. The tool leverages federated learning to train a single model on separate datasets from different nodes.

See the [runtime validation report](docs/validation.md) for the tested environment, reproducible checks and validation limits.

## Features
- Federated Prediction of Ancestry: It can train a federated model using separated datasets on the different nodes. Individual genotypes are not shared between nodes.   
- Global Ancestry Prediction: It uses global ancestry data to provide a broad overview of an individual's ancestral roots.
- High Performance: Designed to handle large genomic datasets effectively.
- User-Friendly: It provides a straightforward command-line interface, making it easy to use for both bioinformaticians and geneticists.

## Installation

You can install the Ancestry Prediction tool using Poetry. Use Python 3.10 for the workflow below; this is the Python version exercised with the committed lockfile by the validation run.

```bash
poetry add git+https://github.com/genxnetwork/flan.git
```

## Getting Started

The workflow below uses a source checkout on Linux x86-64, where the bundled PLINK 2 executable can run. On another platform, set `FLAN_PLINK2` to a compatible PLINK 2 executable. Reference data, prepared datasets and trained models are not included in this repository.

`FLAN_PLINK2` is trusted local configuration that selects a program to execute; it must not come from remote input or dataset metadata. PLINK arguments are passed literally, without shell expansion.

1. Verify the prerequisites:

   ```bash
   python3.10 --version
   poetry --version
   ```

2. Clone the repository and install its dependencies:

   ```bash
   git clone https://github.com/genxnetwork/flan.git
   cd flan
   poetry env use python3.10
   poetry install
   ```

   All commands below use `poetry run` to select the project environment.

3. Review the configuration in `flan/configs/`, including the reference data source and cache paths. Validate the configuration without starting a workflow:

   ```bash
   poetry run flan --help
   poetry run flan global prepare --check-config
   ```

   The default source is the 1000 Genomes Affymetrix reference VCF and population panel. To use local reference data, override `source.link=/absolute/path/to/reference.vcf.gz` and `source.panel=/absolute/path/to/panel.tsv` together. The tab-separated panel must have `sample`/`pop` (or `IID`/`ancestry`) columns and supported 1000 Genomes population labels. Use a fresh `cache.path` when changing reference data; reuse that same cache for subsequent preparation, fitting and prediction.

4. Prepare the reference data before fitting the global model:

   ```bash
   poetry run flan global prepare
   poetry run flan global fit
   ```

   `prepare` obtains the reference data, performs quality control, creates stratified training/validation/test splits and computes PCA. `fit` uses these cached results; it does not prepare them automatically. The default VCF download alone is about 783 MB, before cached genotypes and per-fold outputs. Preparation and training can take substantial time and disk space.

5. Supply your own prediction data as a PLINK 2 file set: `sample.pgen`, `sample.pvar` (or `sample.pvar.zst`) and `sample.psam`. If your data is in VCF format, first convert it with PLINK 2:

   ```bash
   poetry run plink2 --vcf /absolute/path/to/sample.vcf.gz --make-pgen --out /absolute/path/to/sample
   poetry run flan global predict predict.pfile=/absolute/path/to/sample predict.report_dir=/absolute/path/to/report
   ```

   Replace the example paths with your own. `predict.pfile` is the shared file prefix without an extension, not a VCF filename. Predictions are written to `predictions.tsv` inside `predict.report_dir`. Reuse the same cache configuration as preparation and fitting, since prediction loads the trained model and PCA from that cache.

For a small offline trial using synthetic data and one CPU training epoch:

```bash
poetry run python scripts/smoke_test.py --output-dir /absolute/path/to/empty-output-directory
```

The script creates its own reference VCF and population panel, prepares the data, fits a model, and checks predictions for six samples and for one sample. It does not download the reference dataset. See [Runtime validation](docs/validation.md) for the observed result and exact scope.

## Usage

The global CLI supports `prepare`, `fit` and `predict`, in that order for a new cache. Pass configuration overrides using Hydra's `key=value` syntax, without a leading `--`. For example:

```bash
poetry run flan global predict predict.pfile=/absolute/path/to/sample predict.report_dir=/absolute/path/to/report
```

See [Getting Started](#getting-started) for the required preparation and input file formats.

For the client-server federated architecture, the current CLI dispatches only `prepare` in server and client modes:

```bash
poetry run flan server prepare
poetry run flan client prepare
```

Configure these modes through `flan/configs/server.yaml` and `flan/configs/node.yaml` respectively. Federated `fit` and `predict` commands are not currently dispatched by the CLI.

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

## Contribute

Contributions to improve this tool are welcome! You can contribute in several ways:

1. Report bugs or suggest new features by opening an issue on our GitHub page.
2. Improve the code: If you have a bug fix or a new feature you'd like to add, please open a pull request.
3. Improve the documentation: If you find any mistake or ambiguity in the documentation, please make a pull request to help us improve it.
