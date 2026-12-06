# Troubleshooting

[Getting started](../README.md#getting-started) · [Configuration](../flan/configs/README.md)

| Symptom | Action |
| --- | --- |
| Bundled PLINK requires Linux x86-64 | Use the validated platform or set trusted `FLAN_PLINK2` to a compatible executable for your platform. Check `poetry run plink2 --version`. |
| Python/dependency installation fails on a newer interpreter | Select Python 3.10 with `poetry env use python3.10`, then install the committed dependency set. Other Python versions were not validated. |
| Poetry still selects an active Conda/virtualenv interpreter | Leave that environment or open a fresh shell, select Python 3.10, and confirm `poetry run python --version` before installation. |
| `--file` or another `--key` is rejected | Use Hydra `key=value`: prediction takes `predict.pfile=/path/to/prefix`, not a VCF filename. |
| Global reference overrides require both files | Set `source.link` and `source.panel` together for global preparation. Client mode instead uses a local PLINK prefix. |
| Missing prediction input/variants | Supply `.pgen`, `.psam` and `.pvar` or `.pvar.zst` with the same prefix. Convert a VCF with PLINK first. |
| Reference cache is not prepared | Run `prepare` successfully with this cache and fold/PC settings. An interrupted run or an older unmarked cache cannot authorize fitting. |
| Reference model is not fitted / belongs to another preparation | Complete `fit` after the latest successful preparation. An old checkpoint file alone is insufficient. |
| Cache belongs to another workflow | Use its original `global`/`client`/`server` mode or a separate cache. Modes cannot reinterpret another role’s model/class metadata. |
| Prepared cache configuration differs | Reuse the preparation's fold/PC values, or complete preparation and fitting for the new settings. |
| `num_folds` is invalid | Use `1` for 80/10/10 or an integer at least `3`; two-fold train/validation/test splitting is unsupported. |
| Population counts cannot be stratified | Inspect counts after QC, provide more samples per supported population or choose a compatible fold count. FLAN does not silently drop stratification. |
| Lengthless reference response requires SHA-256 | Supply the trusted expected digest through `+source.reference_sha256` or `+source.panel_sha256`, or use a complete local reference. |
| Source digest/structure validation fails | Check the source file and expected digest. Unverified/modified cached source files are fetched again; do not edit verification manifests to bypass the error. |
| Cache root contains unrelated entries | Choose a dedicated empty or recognized FLAN cache directory; initialization will not migrate permissions of an unrelated directory. |
| Cache symbolic link is rejected | Choose a dedicated real cache directory. Cache initialization tightens owner permissions and deliberately rejects symlinks. |
| A command waits while another job uses the cache | Preparation/fitting need an exclusive lock; predictions retain shared locks through cleanup. Finish or stop the owning operation. Do not delete an active lock file. |
| Prediction lifecycle is already active | In Python, finish/close that workflow on its owning thread, or create a separate instance and report directory for another request. |
| Smoke output directory is not empty | Choose a new/empty directory; reuse could hide stale data or model artifacts. |
| Federated mode rejects a host or command | Use validated loopback/tunnel endpoints. Server supports `prepare`/`fit`; clients support `prepare`/`fit`/`predict`. See the [workflow and transport guide](federated.md). |
| Federated settings/reference differ | Align class order, PCA method/count, round settings and the prepared reference across participants; rerun preparation/fitting if the reference changed. |
| A federation times out or a participant disconnects | Start every intended node, check its stage log and shared ports/settings, adjust `federation.timeout` for long local work, then rerun successfully. Partial aggregation is rejected. |

## Inspect a failed trial

The [smoke script](../scripts/README.md) records one log per command and updates `summary.json` with command statuses. Open the failing stage's log first. A final `passed: true` is written only after all output checks succeed.

For a real workflow, preserve the failing command, overrides and stderr. Re-run only after correcting the cause; an incomplete cache must finish preparation/fitting before its consumers can proceed. Cache-owned prediction workspaces from a crashed process are reclaimed on a later cache opening, while active leased workspaces are preserved.

Report reproducible issues with the Python/PLINK versions, command, relevant configuration and a minimal synthetic example. Do not include private genomic data or credentials in an issue.
