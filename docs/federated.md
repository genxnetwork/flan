# Federated ancestry workflow

[Project overview](../README.md) · [Configuration](../flan/configs/README.md) · [Validation](validation.md)

The server and clients implement reference preparation, sample-weighted FedAvg training and client-side prediction. Individual PGEN/sample files stay on clients. The server receives variant/allele metadata, aggregate allele counts, local PCA components, model updates, example counts and metrics.

```mermaid
flowchart LR
  subgraph c1[Client 1]
    d1[Local genotypes and labels] --> w1[QC, PCA and local MLP]
    w1 --> r1[Local prediction report]
  end
  subgraph c2[Client 2]
    d2[Local genotypes and labels] --> w2[QC, PCA and local MLP]
    w2 --> r2[Local prediction report]
  end
  w1 -->|Variant summaries, PCA components, model updates| s[Server aggregation]
  w2 -->|Variant summaries, PCA components, model updates| s
  s -->|Shared PCA basis and model parameters| w1
  s -->|Shared PCA basis and model parameters| w2
```

## Inputs and shared settings

Each client needs a complete, stable PLINK prefix with `.pgen`, `.psam` and `.pvar` or `.pvar.zst`. Variants must be biallelic and use compatible IDs, genome build and REF/ALT orientation across nodes. The protocol intersects variant IDs and rejects mismatched allele coordinates; it does not perform genome-build conversion or allele harmonization.

Use a headered PSAM with `#IID`/`IID` and `ancestry`, `Population` or `pop` labels. For example:

```text
#IID	SEX	Population
sample_001	1	GBR
sample_002	2	YRI
```

IDs must be unique within each client. The legacy six-column headerless form (`IID`, `PAT`, `MAT`, `SEX`, `SuperPop`, `Population`) is also accepted and normalized. Supply enough samples per local population for training/validation/test splitting. A node may contain only a subset of the shared population vocabulary.

All participants need the same FLAN revision and compatible dependency/PLINK versions. Configure one shared vocabulary, PCA method/component count, round count and local epoch count. `federation.classes` is normalized to sorted population codes and defines the shared model vocabulary; it must include every participating local label. For a two-population trial, define these overrides **in each terminal**:

```bash
COMMON=('federation.classes=[GBR,YRI]' federation.n_components=2 \
        federation.rounds=2 federation.local_epochs=1 federation.min_clients=2)
```

The default vocabulary contains the supported 1000 Genomes population codes. Use separate caches for the server and every client. Set `federation.min_clients` to the intended number of participants: a stage freezes its initial cohort, and a late or replacement client cannot silently enter it.

Full preparation works with the default `federation.cohort_id=null`. If you intend to resume at a later `start_stage`, also set an explicit shared `federation.cohort_id=study-v1` in `COMMON` during full preparation. Keep it on partial reruns; assign a new ID and prepare fully on all nodes whenever the participating data nodes change, including replacements with the same participant count. Without an explicit ID, partial preparation is rejected. This is an operator-declared identity, separate from transport authentication; see the [configuration contract](../flan/configs/README.md#federated-groups).

## 1. Prepare the reference

Start the server, then both clients in separate terminals. Replace the paths with your own:

```bash
# Server
poetry run flan server prepare "${COMMON[@]}" \
  'cache.path="/absolute/path/to/server-cache"'
```

```bash
# Client 1
poetry run flan client prepare "${COMMON[@]}" name=node1 \
  'source.link="/absolute/path/to/node1"' \
  'cache.path="/absolute/path/to/node1-cache"'
```

```bash
# Client 2
poetry run flan client prepare "${COMMON[@]}" name=node2 \
  'source.link="/absolute/path/to/node2"' \
  'cache.path="/absolute/path/to/node2-cache"'
```

Client stages copy/normalize inputs, run local variant QC and LD pruning, intersect variants through the server, split local samples, aggregate training allele frequencies and construct/project a common PCA basis. `pstack` is the default; `federation.pca_method=pcov` selects covariance aggregation. P-COV uses dense variant-by-variant matrices and requires more memory for large variant sets.

Each client has one fold. All stages must finish before training. `start_stage` can begin at a later stage only from a completed compatible preparation with the same processing configuration; it does not produce skipped artifacts. Changed source/QC/pruning/PCA or participant settings, older markers and interrupted preparation require a full rerun. Completion markers are invalidated before any modification and published only after success. See the [upgrade instructions](../flan/configs/README.md#existing-deployments).

## 2. Fit the shared model

After preparation exits successfully on all participants, start the server and then the same clients:

```bash
# Server
poetry run flan server fit "${COMMON[@]}" \
  'cache.path="/absolute/path/to/server-cache"'
```

```bash
# Client 1; repeat for client 2 with its name and cache
poetry run flan client fit "${COMMON[@]}" name=node1 train.accelerator=cpu \
  'cache.path="/absolute/path/to/node1-cache"'
```

Each round sends one global model to clients. Clients train locally and return parameters with their training sample counts; the server computes the weighted average and distributes it for evaluation. Peers check the shared class order, PCA fingerprint, round settings, tensor dimensions/dtypes and finite values. Failures or a changed participant cohort abort the stage instead of accepting partial aggregation.

The final aggregated checkpoint and vocabulary/reference metadata are saved in the server and client caches. Fit completion is tied to each cache's prepared generation; an interrupted fit cannot authorize prediction from an older model. See [training semantics](../flan/nn/README.md) and [cache recovery](../flan/utils/README.md).

## 3. Predict on a client

Prediction needs the client's prepared cache and aggregated checkpoint. The server does not need to remain running:

```bash
poetry run flan client predict "${COMMON[@]}" train.accelerator=cpu \
  'cache.path="/absolute/path/to/node1-cache"' \
  'predict.pfile="/absolute/path/to/prediction-prefix"' \
  'predict.report_dir="/absolute/path/to/report"'
```

Prediction input is a PLINK prefix; use `poetry run plink2 --vcf ... --make-pgen --out ...` to convert a VCF first. Reports retain sample metadata/IDs, including leading zeros, and use the **shared fitted vocabulary**, even when the local training set contained fewer classes. Server mode aggregates models; inference is a client operation.

## Ports, transport and failure handling

| Default port | Stage |
| --- | --- |
| `7501` | Variant intersection (`federation.qc_port`) |
| `7502` | Allele frequencies (`federation.pca_port`) |
| `7503` | PCA (the next port) |
| `7504` | FedAvg (`federation.port`) |

The four ports must differ. Servers bind only to literal loopback addresses or `localhost`. For remote clients, forward all four ports through a separately authenticated, encrypted tunnel, for example:

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:7501:127.0.0.1:7501 -L 127.0.0.1:7502:127.0.0.1:7502 \
  -L 127.0.0.1:7503:127.0.0.1:7503 -L 127.0.0.1:7504:127.0.0.1:7504 user@server-host
```

The local forwards bind explicitly to loopback; see the [OpenSSH forwarding reference](https://man.openbsd.org/ssh#L). Keep `federation.host=localhost` on the client side of the tunnel. Use controlled SSH keys and verify the server host key. A co-located server/two-client trial needs no SSH tunnel.

The Flower transport here has no native peer authentication. It assumes trusted participants and a host trusted by its local users; loopback alone does not authenticate mutually untrusted local processes. Parameter sharing is not a differential-privacy or secure-aggregation guarantee.

Participant/RPC waits are bounded by `federation.timeout` (120 seconds by default); increase it for longer local work. Initial connections use `node.connect_iters`/`node.connect_timeout` retries. An interrupted active stage fails clearly, leaves readiness invalid and requires a successful rerun. Listeners are stopped on success and failure.

The [synthetic federated script](../scripts/README.md#federated-trial) validates real RPCs on one Linux host. The [report](validation.md) distinguishes these loopback trials from an untested multi-host/tunnel deployment and from scientific accuracy evaluation.
