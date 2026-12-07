# Configuration

[Project overview](../../README.md) · [Package guide](../README.md)

The CLI selects `config.yaml` for global mode, `server.yaml` for server mode and `node.yaml` for client mode. Hydra composes the selected YAML groups and instantiates their dataclasses.

```bash
poetry run flan global prepare --check-config
poetry run flan server prepare --check-config
poetry run flan client prepare --check-config
```

`--check-config` validates composition/instantiation without creating the workflow cache or running any data/network stage. It cannot establish that input files, checkpoints or remote peers exist.

## Overrides

Use `key=value`, without a leading `--`. Fields absent from YAML but available on a target dataclass use `+key=value`. Quote the complete argument and the string value when paths contain spaces:

```bash
poetry run flan global prepare --check-config \
  'cache.path="/absolute/path with spaces/reference cache"' \
  cache.num_folds=1 pca.n_components=2 train.accelerator=cpu
```

See the [Hydra 1.3 override grammar](https://hydra.cc/docs/1.3/advanced/override_grammar/basic/) for quoting, lists and dictionaries. FLAN has its own argument parser; arbitrary Hydra command-line flags are not forwarded.

## Global defaults

| Key | Default | Meaning |
| --- | --- | --- |
| `cache.path` | `~/.cache/deep_ancestry` | Dedicated private reference/model cache |
| `cache.num_folds` | `5` | `1` gives an 80/10/10 split; cross-validation requires at least `3` |
| `split.num_folds` | `${cache.num_folds}` | Kept aligned with the cache |
| `pca.n_components` | `10` | Number of training PCs and projected score columns |
| `train.batch_size` | `16` | Training batch size; incomplete batches are retained |
| `train.accelerator` | `auto` | Lightning device selection; use `cpu` for the validated CPU workflow |
| `scheduler.epochs_in_round` | `1024` | Global training epochs per fold |
| `scheduler.gamma` | `0.9999` | Exponential learning-rate factor |
| `source.link`, `source.panel` | `null` | Default HTTPS 1000 Genomes reference VCF/panel |
| `predict.pfile` | `null` | Required PLINK prefix for prediction |
| `predict.report_dir` | `reports` | Directory containing `predictions.tsv` |

The optimizer dataclass defaults to SGD with learning rate `0.01` and weight decay `0`. Because the optimizer is not listed in global YAML, supply its typed target when overriding it:

```bash
poetry run flan global fit --check-config \
  '+optimizer={_target_:flan.nn.models.OptimizerArgs,lr:0.005}'
```

`--check-config` validates this configuration without fitting.

Variant QC defaults are `--maf 0.15`, `--geno 0.02`, and `--hwe 0.000001 midp keep-fewhet`. Sample QC uses `--mind 0.06` and `--king-cutoff 0.0884`. [Preprocessing](../preprocess/README.md) describes the stages; changing QC may affect whether population counts remain sufficient.

## Local reference

Set both source paths and use a fresh cache:

```bash
poetry run flan global prepare \
  'source.link="/absolute/path/to/reference.vcf.gz"' \
  'source.panel="/absolute/path/to/panel.tsv"' \
  'cache.path="/absolute/path/to/new-cache"'
poetry run flan global fit \
  'cache.path="/absolute/path/to/new-cache"' train.accelerator=cpu
```

Reuse the same cache/fold/PC settings for later commands. A source change requires a new cache or a successful new preparation and fit; an old model cannot be used with a new prepared generation.

Transfers default to a 30-second socket timeout; `+source.timeout=60` changes it. An HTTP response without `Content-Length` requires the expected 64-character SHA-256 digest via `+source.reference_sha256=...` or `+source.panel_sha256=...`. These optional digests are also useful when the caller has trusted reference checksums. [Integrity and recovery](../utils/README.md) explains source fingerprints and completion markers.

For a short run, `cache.num_folds=1`, `pca.n_components=2`, `train.accelerator=cpu` and `scheduler.epochs_in_round=1` reduce work, provided the reference is large enough for the selected PCs and stratified partitions. The [smoke script](../../scripts/README.md) supplies a validated fixture and these settings automatically.

## Federated groups

Server/client modes compose `federation/default.yaml`. Shared fields must match across the server and clients:

| Key | Default | Meaning |
| --- | --- | --- |
| `federation.host` | `localhost` | Loopback endpoint, or the local endpoint of an authenticated encrypted tunnel |
| `federation.qc_port` | `7501` | Variant intersection |
| `federation.pca_port` | `7502` | Allele-frequency aggregation; PCA uses the next port (`7503`) |
| `federation.port` | `7504` | FedAvg model training |
| `federation.pca_method` | `pstack` | `pstack` or `pcov` |
| `federation.n_components` | `10` | Shared reference feature count |
| `federation.classes` | Sorted supported population codes | One common class order; a client may contain only a subset |
| `federation.min_clients` | `2` | Set to the intended participant count; late joining/substitution is rejected after a stage starts |
| `federation.cohort_id` | `null` | Operator-assigned identity of the participating data nodes; required for partial preparation |
| `federation.rounds` | `10` | FedAvg communication rounds |
| `federation.local_epochs` | `1` | Local training epochs per round |
| `federation.timeout` | `120` seconds | Bounded participant/RPC waits; increase for longer local computations |
| `federation.seed` | `34` | Model initialization seed |

The four ports must be distinct. QC/PCA group values refer to these shared fields through interpolation. Each client has one data fold and a separate cache; the server keeps aggregate reference/model artifacts in its own cache. Prediction uses the saved model's shared class vocabulary.

To reuse preparation prerequisites with `start_stage`, set the same nonempty `federation.cohort_id`, such as `study-v1`, on the server and every client **during full preparation**, and retain it on partial reruns. Change it and rerun full preparation on all participants whenever a data node joins, leaves or is replaced, even if the participant count stays the same. With the default `null`, partial preparation fails before modifying readiness. The ID is a deployment declaration; the program does not discover participant identities across separate preparation processes. It does not provide peer authentication. Source-file hashes and QC/PCA settings are checked separately, including the server's configured QC strategy and strategy arguments.

Client preparation takes an existing local PLINK prefix, not the global VCF/panel source. Standard headered PSAM input can carry `ancestry`, `Population` or `pop` labels; the legacy six-column form remains supported. See the [complete federated workflow](../../docs/federated.md) for commands, compatible input requirements and tunnel setup.

The node1/node2/server cache profiles default to separate directories under `~/.cache/flan`, apart from the legacy global cache. Set `FLAN_CACHE_DIR` to an absolute base directory to relocate them. Example client sources use `~/data/flan/node1_50` and `node2_50`; set absolute `FLAN_DATA_DIR` to relocate those inputs. These defaults are stable across working directories. Explicit relative `cache.path`/`source.link` overrides remain relative to the caller's directory.

The optional `+output=report` profile sets `predict.report_dir=output` using the existing prediction dataclass. For example, `poetry run flan global prepare --check-config +output=report` validates the profile without running preparation.

### Existing deployments

To keep the former `/data/flan` locations, set these in each participating terminal before using the node/server profiles:

```bash
export FLAN_CACHE_DIR=/data/flan/.cache/deep_ancestry
export FLAN_DATA_DIR=/data/flan
```

This retains node1/node2/server cache paths and the example input prefixes in place. For a previously relative layout, use its absolute base directories instead. Explicit `cache.path` and `source.link` overrides are also supported. No files are moved automatically.

Prepared-cache contract version 2 changes variant naming and training-PCA filtering. Older preparations must complete full `prepare` and `fit` again before use, even when their cache location is preserved. For federation, rerun preparation/fitting with all participants; do not use `start_stage` to skip this upgrade. Repeat the original source, fold/PC and QC overrides when rerunning. Raw inputs and cached source files can stay in place. See [cache compatibility](../utils/README.md#locks-and-generations).
