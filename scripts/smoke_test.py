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


def write_vcf(path, sample_names, seed, missing_variant_ids=False):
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
            position = 1000 if missing_variant_ids and variant == 1 else 1000 + variant * 100
            alternate = 'C' if missing_variant_ids and variant == 1 else 'G'
            identifier = '.' if missing_variant_ids and variant < 3 else f'rs{variant}'
            output.write(f"1\t{position}\t{identifier}\tA\t{alternate}\t.\tPASS\t.\tGT\t")
            output.write("\t".join(genotypes) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument('--missing-variant-ids', action='store_true',
                        help='exercise missing IDs, including distinct alleles at the same position')
    options = parser.parse_args()
    root = (options.output_dir or Path(tempfile.mkdtemp(prefix="flan-smoke-"))).resolve()
    if root.exists() and any(root.iterdir()):
        parser.error("--output-dir must be empty to avoid reusing cached reference data")
    root.mkdir(parents=True, exist_ok=True)
    samples = [f"synthetic_{index:03}" for index in range(128)]
    write_vcf(root / "reference.vcf.gz", samples, 17, options.missing_variant_ids)
    write_vcf(root / "prediction.vcf.gz", [f"prediction_{i}" for i in range(6)], 23, options.missing_variant_ids)
    write_vcf(root / "single.vcf.gz", ["0001"], 29, options.missing_variant_ids)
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
               "missing_variant_ids": options.missing_variant_ids, "checks": [], "outputs": {}}
    results_lock = Lock()

    def execute(name, command):
        start = time.monotonic()
        print(f"Running {name}", flush=True)
        with (root / f"{name}.log").open("w") as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=300, check=False)
        with results_lock:
            results["checks"].append({"name": name, "command": command,
                                      "exit_code": result.returncode,
                                      "seconds": round(time.monotonic() - start, 2)})
            (root / "summary.json").write_text(json.dumps(results, indent=2))
        if result.returncode:
            raise RuntimeError(f"{name} failed; see {root / (name + '.log')}")

    def setting(key, value):
        return f"{key}={json.dumps(str(value))}"

    common = [setting("cache.path", root / "cache"), "cache.num_folds=1",
              "pca.n_components=2", "train.batch_size=4", "train.accelerator=cpu",
              "scheduler.epochs_in_round=1", setting("source.link", root / "reference.vcf.gz"),
              setting("source.panel", root / "panel.tsv")]
    flan = str(binary_dir / "flan")
    plink = str(binary_dir / "plink2")
    execute("cli-help", [flan, "--help"])
    execute("check-config", [flan, "global", "prepare", "--check-config", *common])
    execute("prepare", [flan, "global", "prepare", *common])
    if options.missing_variant_ids:
        with (root / 'cache/genotypes/genotype.pvar').open() as source:
            variants = list(csv.DictReader((line for line in source if not line.startswith('##')), delimiter='\t'))
        ids = [row['ID'] for row in variants]
        assert '.' not in ids and len(set(ids)) == len(ids)
        assert {'1:1000:A:G', '1:1000:A:C', '1:1200:A:G'}.issubset(ids)
        assert 'rs3' in ids, 'existing variant IDs must remain unchanged'
        results['allele_qualified_variant_ids'] = True
    execute("fit", [flan, "global", "fit", *common])
    def check_report(name, expected_rows, report_dir):
        with (report_dir / "predictions.tsv").open() as report:
            rows = list(csv.DictReader(report, delimiter="\t"))
        assert len(rows) == expected_rows, (name, len(rows))
        assert all(row["Ancestry"] in {"GBR", "YRI"} for row in rows), rows
        expected_ids = [f"prediction_{i}" for i in range(6)] if name == "prediction" else ["0001"]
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
