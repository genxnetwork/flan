# Reference preparation

[Configuration](../configs/README.md) · [Troubleshooting](../../docs/troubleshooting.md)

## Input contract

The global reference source is a gzip-compressed VCF with sample IDs and a tab-separated population panel. The default URLs select the 1000 Genomes Affymetrix data; local paths can replace both files.

The panel must contain `sample`/`pop` or `IID`/`ancestry` columns. For example:

```text
sample	pop
reference_001	GBR
reference_002	YRI
```

This illustrates the schema, not a sufficiently large training dataset. Supported labels are the 1000 Genomes population codes in `TG_SUPERPOP_DICT`; rows outside that vocabulary are filtered. Sample IDs must match the VCF. Use distinct sample IDs and enough samples from every population for training, validation and test partitions after QC. The global classifier is intended for multiple populations.

Empty or whitespace-only sample IDs are rejected in VCF/panel and client PSAM validation, before preparation readiness can be published. Literal IDs such as `NA` remain valid; identifiers are not silently trimmed or recoded.

## Stages

1. `TGDownloader` obtains the VCF and raw panel. Downloads/copies publish atomically; remote transfers have a finite timeout. Gzip/VCF and panel structure are validated before publication.
2. The raw panel is normalized to `IID`/`ancestry`. Normalization atomically publishes a separate phenotype file; it does not overwrite the verified raw source. A PLINK keep file selects supported reference samples.
3. PLINK converts the VCF to a PGEN set. Variant and sample QC then operate on cached genotypes using the [configured thresholds](../configs/README.md#global-defaults).
4. `FoldSplitter` aligns ancestry labels to prepared sample IDs and creates stratified training, validation and test partitions. Every partition must contain every population. Invalid counts or an omitted population fail with counts and fold settings before split files are written.
5. Each partition receives a PLINK file set and phenotype table; [PCA](../pca/README.md) then fits training weights and projects all partitions.

`cache.num_folds=1` gives an 80/10/10 split. Cross-validation requires at least three folds, with approximately one fold each for validation and test. Two folds and nonpositive counts are rejected. There is no silent fallback to unstratified sampling.

The global workflow holds an exclusive cache lock for the complete preparation and publishes readiness only when all stages finish. A failed preparation must be rerun before fitting. See [cache lifecycle](../utils/README.md).

QC assigns missing variant IDs using `@:#:$r:$a` (chromosome, position, REF and ALT), preserving existing IDs. Distinct alleles at the same position therefore receive different IDs. After assignment, duplicate IDs are checked with PLINK's `--rm-dup error`: matching records collapse to one, while conflicting genotype/variant records stop preparation. Arbitrary per-file suffixes would prevent reliable reference/prediction matching. See the [variant-ID template](https://www.cog-genomics.org/plink/2.0/data#set_all_var_ids) and [deduplication rules](https://www.cog-genomics.org/plink/2.0/filter#rm_dup).

## Source integrity

Each completed raw source has a source/SHA-256 manifest. Reuse requires the bytes and source identity to match it; legacy unverified or changed cached sources are fetched again. Lengthless remote responses require an expected SHA-256 digest from the caller. A structurally valid panel alone cannot prove that a remote server sent every intended sample.

## Prediction inputs

Global prediction uses an already converted PLINK prefix: `.pgen`, `.psam`, and `.pvar` or `.pvar.zst`. Its files are copied into a private per-request workspace. Variant QC extracts the fold-0 training variant list before PCA projection. The final report retains sample metadata/IDs from that request's PLINK sample file.

Federated client preparation uses `PgenCopy`/`PhenotypeExtractor` instead of the global VCF/panel downloader. It accepts plain/compressed variant metadata and labeled headered PSAM files, while preserving the legacy six-column input form. The [federated guide](../../docs/federated.md) describes the shared-reference contract and training workflow.

Preparation fingerprints the selected client input files and verifies each temporary copy against those SHA-256 hashes before publication. A source changed between fingerprinting and copying stops preparation without publishing readiness; rerun with stable inputs. Partial preparation also requires the unchanged, explicitly declared [cohort identity](../configs/README.md#federated-groups).
