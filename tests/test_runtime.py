import importlib.resources
from pathlib import Path
import subprocess
import sys
import unittest
import tempfile
import os
import json

import numpy

import hydra
from hydra.utils import instantiate


class RuntimeTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "the executable probe uses a POSIX shebang")
    def test_plink_preserves_literal_arguments_and_exit_status(self):
        with tempfile.TemporaryDirectory() as root:
            probe = Path(root) / "plink probe"
            probe.write_text(
                f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(7)\n"
            )
            probe.chmod(0o755)
            marker = Path(root) / "must-not-exist"
            arguments = ["--vcf", "sample with spaces.vcf.gz", f"; touch {marker}",
                         f"$(touch {marker})", f"`touch {marker}`", "single' and double\" quotes", "| cat"]
            environment = os.environ.copy()
            environment["FLAN_PLINK2"] = str(probe)
            result = subprocess.run(
                [str(Path(sys.executable).with_name("plink2")), *arguments],
                cwd=root, env=environment, capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 7, result.stderr)
            self.assertEqual(json.loads(result.stdout), arguments)
            self.assertFalse(marker.exists())

    def test_plink_treats_executable_override_as_a_literal_path(self):
        with tempfile.TemporaryDirectory() as root:
            marker = Path(root) / "must-not-exist"
            environment = os.environ.copy()
            environment["FLAN_PLINK2"] = f"/not/a/program; touch {marker}"
            result = subprocess.run(
                [str(Path(sys.executable).with_name("plink2")), "--version"],
                cwd=root, env=environment, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Cannot run PLINK 2", result.stderr)
            self.assertFalse(marker.exists())

    def test_cli_import_does_not_load_training_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-c", "import sys; import flan.cli; assert 'torch' not in sys.modules; assert 'mlflow' not in sys.modules"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_missing_prediction_input_does_not_create_cache(self):
        with tempfile.TemporaryDirectory() as root:
            cache = Path(root) / "cache"
            result = subprocess.run(
                [str(Path(sys.executable).with_name("flan")), "global", "predict", f"cache.path={cache}"],
                env=os.environ.copy(), capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("predict.pfile", result.stderr)
            self.assertFalse(cache.exists())

    def test_single_sample_and_constant_components_remain_finite(self):
        from flan.glbl import GlobalAncestry
        for values in (numpy.array([[2., -3.]]), numpy.array([[1., 4.], [1., 4.]])):
            with self.subTest(values=values.tolist()):
                result = GlobalAncestry._rescale_components(values, numpy.array([1., 2.]))
                self.assertTrue(numpy.isfinite(result).all())
                numpy.testing.assert_array_equal(result, values)

    def test_label_encoding_uses_training_classes(self):
        from flan.nn.loader import load_phenotype
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "labels.tsv"
            path.write_text("IID\tancestry\na\tYRI\nb\tYRI\n")
            encoded = load_phenotype(path, encode=True, classes=numpy.array(["GBR", "YRI"]))
            numpy.testing.assert_array_equal(encoded, [1, 1])
            with self.assertRaisesRegex(ValueError, "absent from the training fold"):
                load_phenotype(path, encode=True, classes=numpy.array(["GBR"]))

    def test_score_loader_selects_pc_columns_with_family_ids(self):
        from flan.nn.loader import load_plink_pcs
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "scores.sscore"
            path.write_text("#FID\tIID\tALLELE_CT\tNAMED_ALLELE_DOSAGE_SUM\tPC1_AVG\tPC2_AVG\nf\ta\t20\t10\t0.1\t0.2\n")
            scores = load_plink_pcs(path)
            self.assertEqual(list(scores.columns), ["PC1_AVG", "PC2_AVG"])
            numpy.testing.assert_allclose(scores.to_numpy(), [[0.1, 0.2]])

    def test_validation_keeps_partial_batches(self):
        from flan.nn.lightning import DataModule, X, Y
        x = numpy.zeros((3, 2), dtype=numpy.float32)
        y = numpy.zeros(3, dtype=numpy.int64)
        data = DataModule(X(x, x, x), Y(y, y, y), batch_size=4)
        self.assertEqual(sum(len(batch[0]) for batch in data.val_dataloader()), 3)
        self.assertEqual(sum(len(batch[0]) for batch in data.test_dataloader()), 3)

    def test_training_and_validation_metrics_are_separate(self):
        import torch
        from flan.nn.models import MLPClassifier, OptimizerArgs, SchedulerArgs
        model = MLPClassifier(2, 2, OptimizerArgs(), SchedulerArgs(), torch.nn.functional.cross_entropy)
        batch = (torch.zeros((2, 2)), torch.tensor([0, 1]))
        model.training_step(batch, 0)
        model.validation_step(batch, 0)
        self.assertEqual(len(model.epoch_history), 1)
        self.assertEqual(len(model.validation_epoch_history), 1)

    def test_all_default_configurations_instantiate(self):
        configs = str(importlib.resources.files("flan") / "configs")
        for name in ("config", "server", "node"):
            with self.subTest(config=name):
                with hydra.initialize_config_dir(version_base="1.3", config_dir=configs):
                    args = instantiate(hydra.compose(config_name=name))
                self.assertIsNotNone(args)

    def test_fold_override_is_shared_by_splitter_and_cache(self):
        configs = str(importlib.resources.files("flan") / "configs")
        with hydra.initialize_config_dir(version_base="1.3", config_dir=configs):
            args = instantiate(hydra.compose(config_name="config", overrides=["cache.num_folds=1"]))
        self.assertEqual(args.cache.num_folds, args.split.num_folds)

    def test_cli_rejects_double_dash_configuration_syntax(self):
        result = subprocess.run(
            [str(Path(sys.executable).with_name("flan")), "global", "predict", "--file=sample.vcf.gz"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("key=value", result.stderr)

    def test_cli_rejects_unsupported_federated_training(self):
        result = subprocess.run(
            [str(Path(sys.executable).with_name("flan")), "client", "fit"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("supports only prepare", result.stderr)


if __name__ == "__main__":
    unittest.main()
