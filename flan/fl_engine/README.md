# Federation engine

[Package guide](../README.md) · [End-to-end commands](../../docs/federated.md)

| Module | Current responsibility |
| --- | --- |
| `ancestry.py` | `FederationArgs`, ancestry FedAvg server/client, parameter validation, checkpoint metadata and shared-vocabulary prediction |
| `strategy.py` | Fixed participant cohorts, bounded waits, all-participant completion checks and listener cleanup |
| `utils.py` | Endpoint/configuration dataclasses and bounded client connection retries |

Reference variant/frequency/PCA strategies live beside the preprocessing and PCA implementations. The CLI workflows are orchestrated by `flan.server.AncestryServer` and `flan.node.NodeAncestry`.

## Model protocol

Peers agree on the population order, PCA fingerprint, component count and round settings. Updates must match the configured model's tensor shapes/dtypes and contain finite values. FedAvg weights updates by local training sample count. Clients can lack some global classes; encoding and saved predictions retain the shared vocabulary.

An update/evaluation failure or a changed cohort fails the stage. A successful final model is saved on all participating clients and the server, with metadata binding it to that cache's prepared generation. [Cache locks and markers](../utils/README.md) prevent partial local preparation/fitting from being consumed.

The other historical runner/callback files are retained experiment scaffolding and are not used by the current ancestry CLI. The working server/client path is `ancestry.py` and is exercised by the [real two-client trial](../../scripts/README.md#federated-trial).

See the [federated guide](../../docs/federated.md#ports-transport-and-failure-handling) for the loopback/tunnel trust boundary. This protocol does not provide Byzantine-robust training, native peer authentication, differential privacy or encrypted aggregation.
