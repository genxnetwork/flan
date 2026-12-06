# PLINK executable

[Installation](../../README.md#getting-started) · [Process invocation](../utils/README.md#plink-invocation)

`linux/plink2` is the bundled Linux x86-64 binary. Its observed version is **PLINK v2.00a4LM 64-bit Intel (26 Apr 2023)**; the validation report records the binary actually exercised.

The installed `plink2` console command calls `flan.cli.plink2`. On Linux x86-64 it selects the bundled file by package-relative path. Other platforms require `FLAN_PLINK2` to name a compatible local executable. Use the [official PLINK 2 project](https://www.cog-genomics.org/plink/2.0/) for platform builds and command documentation; an arbitrary newer build is not automatically covered by this repository's trial.

The override is trusted executable selection, not a shell command string. Arguments remain literal and the child's exit status is preserved. The wrapper sets a private umask for new outputs. Reference processing still requires all FLAN runtime dependencies, even though command help and the executable wrapper can start without importing the training stack.
