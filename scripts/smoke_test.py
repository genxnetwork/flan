"""Exercise installed console commands using small, deterministic synthetic data."""
import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock


def write_vcf(path, sample_names, seed, missing_variant_ids=False, monomorphic_variants=False,
              duplicate_variant_records=False):
    rng = random.Random(seed)
    with gzip.open(path, "wt") as output:
        output.write("##fileformat=VCFv4.2\n##contig=<ID=1,length=1000000>\n")
        output.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        output.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t")
        output.write("\t".join(sample_names) + "\n")
        for variant in range(512):
            frequency = 0.35 + 0.3 * (variant % 17) / 16
            genotypes = [
                f"{int(rng.random() < frequency)}/{int(rng.random() < frequency)}"
                for _ in sample_names
            ]
            if monomorphic_variants and variant >= 510:
                genotypes = ['0/0' if variant == 510 else '1/1'] * len(sample_names)
            position = 1000 if missing_variant_ids and variant == 1 else 1000 + variant * 100
            alternate = 'C' if missing_variant_ids and variant == 1 else 'G'
            identifier = '.' if missing_variant_ids and variant < 3 else f'rs{variant}'
            record = f"1\t{position}\t{identifier}\tA\t{alternate}\t.\tPASS\t.\tGT\t" + "\t".join(genotypes) + "\n"
            output.write(record)
            if duplicate_variant_records and variant == 0:
                output.write(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument('--missing-variant-ids', action='store_true',
                        help='exercise missing IDs, including distinct alleles at the same position')
    parser.add_argument('--monomorphic-variants', action='store_true',
                        help='retain monomorphic reference variants through QC to test training PCA filtering')
    parser.add_argument('--duplicate-variants', action='store_true',
                        help='include an identical duplicate record in reference and prediction inputs')
    options = parser.parse_args()
    root = (options.output_dir or Path(tempfile.mkdtemp(prefix="flan-smoke-"))).resolve()
    if root.exists() and any(root.iterdir()):
        parser.error("--output-dir must be empty to avoid reusing cached reference data")
    root.mkdir(parents=True, exist_ok=True)
    samples = [f"synthetic_{index:03}" for index in range(128)]
    samples[0] = 'NA'
    write_vcf(root / "reference.vcf.gz", samples, 17, options.missing_variant_ids,
              options.monomorphic_variants, options.duplicate_variants)
    prediction_ids = ['null', *[f"prediction_{i}" for i in range(1, 6)]]
    write_vcf(root / "prediction.vcf.gz", prediction_ids, 23,
              options.missing_variant_ids, duplicate_variant_records=options.duplicate_variants)
    write_vcf(root / "single.vcf.gz", ["0001"], 29, options.missing_variant_ids,
              duplicate_variant_records=options.duplicate_variants)
    with (root / "panel.tsv").open("w") as output:
        output.write("sample\tpop\tin phase 3\n")
        for index, sample in enumerate(samples):
            output.write(f"{sample}\t{'GBR' if index % 2 else 'YRI'}\t1\n")

    env = os.environ.copy()
    env.update({"MLFLOW_TRACKING_URI": (root / "mlruns").as_uri(),
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    binary_dir = Path(sys.executable).parent
    env["PATH"] = str(binary_dir) + os.pathsep + env.get("PATH", "")
    results = {"python": platform.python_version(), "platform": platform.platform(),
               "training_samples": 128, "variants": 512, "epochs": 1,
               "missing_variant_ids": options.missing_variant_ids,
               "input_variant_records": 513 if options.duplicate_variants else 512,
               "duplicate_variants": options.duplicate_variants,
               "monomorphic_variants": options.monomorphic_variants, "checks": [], "outputs": {}}
    results_lock = Lock()

    def execute(name, command, expected_failure=False):
        start = time.monotonic()
        print(f"Running {name}", flush=True)
        with (root / f"{name}.log").open("w") as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=300, check=False)
        with results_lock:
            results["checks"].append({"name": name, "command": command,
                                      "exit_code": result.returncode,
                                      "expected_failure": expected_failure,
                                      "seconds": round(time.monotonic() - start, 2)})
            (root / "summary.json").write_text(json.dumps(results, indent=2))
        if bool(result.returncode) != expected_failure:
            raise RuntimeError(f"{name} failed; see {root / (name + '.log')}")

    def setting(key, value):
        return f"{key}={json.dumps(str(value))}"

    common = [setting("cache.path", root / "cache"), "cache.num_folds=1",
              "pca.n_components=2", "train.batch_size=4", "train.accelerator=cpu",
              "scheduler.epochs_in_round=1", setting("source.link", root / "reference.vcf.gz"),
              setting("source.panel", root / "panel.tsv")]
    if options.monomorphic_variants:
        common.append('qc.variant={--maf:"0"}')
    flan = str(binary_dir / "flan")
    plink = str(binary_dir / "plink2")
    execute("cli-help", [flan, "--help"])
    execute("check-config", [flan, "global", "prepare", "--check-config", *common])
    execute("prepare", [flan, "global", "prepare", *common])
    if options.missing_variant_ids or options.duplicate_variants or options.monomorphic_variants:
        with (root / 'cache/genotypes/genotype.pvar').open() as source:
            variants = list(csv.DictReader((line for line in source if not line.startswith('##')), delimiter='\t'))
        ids = [row['ID'] for row in variants]
        assert '.' not in ids and len(set(ids)) == len(ids)
        if options.duplicate_variants:
            assert len(ids) == results['variants'], 'matching duplicates must collapse, not receive new IDs'
            results['duplicate_records_collapsed'] = True
        if options.missing_variant_ids:
            assert {'1:1000:A:G', '1:1000:A:C', '1:1200:A:G'}.issubset(ids)
        assert 'rs3' in ids, 'existing variant IDs must remain unchanged'
        results['variant_ids_unique'] = True
        results['allele_qualified_variant_ids'] = options.missing_variant_ids
    if options.monomorphic_variants:
        assert {'rs510', 'rs511'}.issubset(ids), 'fixed variants must reach PCA after initial QC'
        training_ids = (root / 'cache/genotypes/fold_0/train_genotype.snplist').read_text().splitlines()
        assert 'rs510' not in training_ids and 'rs511' not in training_ids
        results['monomorphic_training_variants_excluded'] = True
    if options.duplicate_variants:
        conflicting = root / 'conflicting.vcf.gz'
        with gzip.open(root / 'reference.vcf.gz', 'rt') as source:
            lines = source.readlines()
        positions = [index for index, line in enumerate(lines) if not line.startswith('#')]
        fields = lines[positions[1]].rstrip('\n').split('\t')
        fields[9] = '1/1' if fields[9] != '1/1' else '0/0'
        lines[positions[1]] = '\t'.join(fields) + '\n'
        with gzip.open(conflicting, 'wt') as output:
            output.writelines(lines)
        negative_cache = root / 'conflicting-cache'
        negative = [item for item in common if not item.startswith(('source.link=', 'cache.path='))]
        negative += [setting('source.link', conflicting), setting('cache.path', negative_cache)]
        execute('reject-conflicting-duplicates', [flan, 'global', 'prepare', *negative], expected_failure=True)
        failure_log = (root / 'reject-conflicting-duplicates.log').read_text()
        assert '--rm-dup' in failure_log and 'inconsistent genotype data' in failure_log
        assert not (negative_cache / '.prepared.json').exists()
        results['conflicting_duplicates_rejected'] = True
    execute("fit", [flan, "global", "fit", *common])
    def check_report(name, expected_rows, report_dir):
        with (report_dir / "predictions.tsv").open() as report:
            rows = list(csv.DictReader(report, delimiter="\t"))
        assert len(rows) == expected_rows, (name, len(rows))
        assert all(row["Ancestry"] in {"GBR", "YRI"} for row in rows), rows
        expected_ids = prediction_ids if name == "prediction" else ["0001"]
        assert [row.get("#IID", row.get("IID")) for row in rows] == expected_ids, rows
        return {"rows": len(rows), "sample_ids_match": True, "labels_in_training_classes": True}

    for name, expected_rows in (("prediction", 6), ("single", 1)):
        prefix = root / name
        format_options = ["--make-pgen", "vzs"] if name == "single" else ["--make-pgen"]
        execute(f"convert-{name}", [plink, "--vcf", str(root / f"{name}.vcf.gz"),
                                    *format_options, "--out", str(prefix),
                                    "--memory", "640", "--threads", "1"])
        report_dir = root / f"report-{name}"
        execute(f"predict-{name}", [flan, "global", "predict", *common,
                                     setting("predict.pfile", prefix),
                                     setting("predict.report_dir", report_dir)])
        results["outputs"][name] = check_report(name, expected_rows, report_dir)

    def concurrent_prediction(name):
        execute(f"concurrent-{name}", [flan, "global", "predict", *common,
                setting("predict.pfile", root / name), setting("predict.report_dir", root / f"concurrent-{name}")])

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(concurrent_prediction, ("prediction", "single")))
    for name, count in (("prediction", 6), ("single", 1)):
        results["outputs"][f"concurrent-{name}"] = check_report(name, count, root / f"concurrent-{name}")
    assert not list((root / 'cache').glob('prediction-*')), 'prediction workspaces must be cleaned up'
    results['prediction_workspaces_removed'] = True
    if os.name == 'posix':
        assert all(path.stat().st_mode & 0o077 == 0 for path in (root / 'cache').rglob('*'))
        results['cache_permissions_private'] = True
    assert (root / "cache/checkpoints/fold_0/best_model.ckpt").is_file()
    results["checkpoint_exists"] = True
    results["passed"] = True
    (root / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"PASS: synthetic prepare, fit and prediction; results: {root}", flush=True)


if __name__ == "__main__":
    main()
