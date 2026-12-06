# Federated Learning ANcestry

This Python package provides a robust and efficient solution to predict an individual's genetic ancestry using genomic data. The tool leverages federated learning to train a single model on separate datasets from different nodes.

## Features
- Federated Prediction of Ancestry: It can train a federated model using separated datasets on the different nodes. Individual genotypes are not shared between nodes.   
- Global Ancestry Prediction: It uses global ancestry data to provide a broad overview of an individual's ancestral roots.
- High Performance: Designed to handle large genomic datasets effectively.
- User-Friendly: It provides a straightforward command-line interface, making it easy to use for both bioinformaticians and geneticists.

## Installation

You can install the Ancestry Prediction tool using Poetry. Make sure that you have Python 3.9 or later and Poetry installed on your system.

```bash
poetry add git+https://github.com/genxnetwork/flan.git
```

## Getting Started

The workflow below uses a source checkout on Linux, where the bundled PLINK 2 executable can run. Reference data, prepared datasets and trained models are not included in this repository.

1. Verify the prerequisites:

   ```bash
   python3 --version
   poetry --version
   ```

2. Clone the repository and install its dependencies:

   ```bash
   git clone https://github.com/genxnetwork/flan.git
   cd flan
   poetry install
   ```

   All commands below use `poetry run` to select the project environment; activating a separate `poetry shell` is optional.

3. Review the configuration in `scripts/configs/`, including the reference data source and cache paths, before preparing data. The current configuration still contains legacy `deep_ancestry.*` Hydra targets; these must be updated to the corresponding `flan.*` targets before running the pipeline.

4. Prepare the reference data before fitting the global model:

   ```bash
   poetry run flan global prepare
   poetry run flan global fit
   ```

   `prepare` downloads the configured reference data, performs quality control, creates the training/validation/test splits and computes PCA. `fit` uses these cached results; it does not prepare them automatically. Preparation and training can take substantial time and disk space.

5. Supply your own prediction data as a PLINK 2 file set: `sample.pgen`, `sample.pvar` (or `sample.pvar.zst`) and `sample.psam`. If your data is in VCF format, first convert it with PLINK 2:

   ```bash
   poetry run plink2 --vcf /absolute/path/to/sample.vcf.gz --make-pgen --out /absolute/path/to/sample
   poetry run flan global predict predict.pfile=/absolute/path/to/sample predict.report_dir=/absolute/path/to/report
   ```

   Replace the example paths with your own. `predict.pfile` is the shared file prefix without an extension, not a VCF filename. Predictions are written to `predictions.tsv` inside `predict.report_dir`. Reuse the same cache configuration as preparation and fitting, since prediction loads the trained model and PCA from that cache.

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

Configure these modes through `scripts/configs/server.yaml` and `scripts/configs/node.yaml` respectively. Federated `fit` and `predict` commands are not currently dispatched by the CLI.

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
