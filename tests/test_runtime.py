import importlib.resources
from pathlib import Path
import subprocess
import sys
import unittest
import tempfile
import os
import json
import io
from unittest.mock import patch

import numpy

import hydra
from hydra.utils import instantiate


class RuntimeTests(unittest.TestCase):
    def test_cache_is_private_and_tightens_existing_permissions(self):
        from flan.utils.cache import CacheArgs, FileCache
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'cache'
            path.mkdir(mode=0o755)
            legacy = path / 'genotypes'
            legacy.mkdir(mode=0o755)
            data = legacy / 'old.pgen'
            data.write_bytes(b'private data')
            data.chmod(0o644)
            cache = FileCache(CacheArgs(path=path, num_folds=1))
            if os.name == 'posix':
                self.assertEqual(path.stat().st_mode & 0o777, 0o700)
                self.assertEqual(data.stat().st_mode & 0o777, 0o600)
                self.assertTrue(all(p.stat().st_mode & 0o077 == 0 for p in path.rglob('*')))
            self.assertEqual(cache.root, path)

    def test_invalid_fold_counts_are_rejected(self):
        from flan.utils.cache import CacheArgs
        from flan.preprocess.sample_splitter import SplitArgs
        for constructor in (CacheArgs, SplitArgs):
            for count in (-1, 0, 2):
                with self.subTest(constructor=constructor, count=count):
                    with self.assertRaisesRegex(ValueError, 'num_folds must be 1.*at least 3'):
                        constructor(num_folds=count)

    def test_small_populations_fail_before_writing_splits(self):
        import pandas
        from flan.utils.cache import CacheArgs, FileCache
        from flan.preprocess.sample_splitter import SplitArgs, FoldSplitter
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=1))
            ids = [f'sample_{i}' for i in range(40)]
            pandas.DataFrame({'IID': ids}).to_csv(cache.ids_path(), sep='\t', index=False)
            y = pandas.Series(['GBR'] * 39 + ['YRI'], index=ids)
            with self.assertRaisesRegex(ValueError, "Cannot split.*population counts=.*YRI.*Provide more samples"):
                FoldSplitter(SplitArgs(num_folds=1))._split_ids(cache, y)
            self.assertFalse(cache.ids_path(0, 'train').exists())

    def test_three_fold_splits_keep_every_population(self):
        import pandas
        from flan.utils.cache import CacheArgs, FileCache
        from flan.preprocess.sample_splitter import SplitArgs, FoldSplitter
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=3))
            ids = [f'sample_{i}' for i in range(120)]
            pandas.DataFrame({'IID': ids}).to_csv(cache.ids_path(), sep='\t', index=False)
            y = pandas.Series(['GBR', 'YRI'] * 60, index=ids)
            FoldSplitter(SplitArgs(num_folds=3))._split_ids(cache, y)
            for fold in range(3):
                partitions = [set(pandas.read_table(cache.ids_path(fold, part))['IID'])
                              for part in ('train', 'val', 'test')]
                self.assertEqual(set.union(*partitions), set(ids))
                self.assertFalse(partitions[0] & partitions[1] or partitions[0] & partitions[2] or partitions[1] & partitions[2])
                for values in partitions:
                    self.assertEqual(set(y.loc[list(values)]), {'GBR', 'YRI'})

    def test_interrupted_local_copy_is_not_cached_and_can_be_retried(self):
        from flan.preprocess.downloader import SourceArgs, TGDownloader
        with tempfile.TemporaryDirectory() as root:
            source, target = Path(root) / 'input.vcf', Path(root) / 'cached.vcf'
            source.write_bytes(b'complete reference')
            def interrupt(input_file, output_file):
                output_file.write(input_file.read(3))
                raise OSError('interrupted')
            downloader = TGDownloader(SourceArgs())
            with patch('flan.preprocess.downloader.shutil.copyfileobj', side_effect=interrupt):
                with self.assertRaisesRegex(OSError, 'interrupted'):
                    downloader._download_file(str(source), target)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(root).glob('*.part')), [])
            downloader._download_file(str(source), target)
            self.assertEqual(target.read_bytes(), source.read_bytes())

    def test_remote_timeout_and_truncated_response_are_not_cached(self):
        from flan.preprocess.downloader import SourceArgs, TGDownloader
        downloader = TGDownloader(SourceArgs(timeout=0.1))
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / 'reference.vcf'
            with patch('flan.preprocess.downloader.urlopen', side_effect=TimeoutError('stalled')) as fetch:
                with self.assertRaisesRegex(TimeoutError, 'stalled'):
                    downloader._download_file('https://example.invalid/reference', target)
                fetch.assert_called_once_with('https://example.invalid/reference', timeout=0.1)
            response = io.BytesIO(b'partial')
            response.headers = {'Content-Length': '100'}
            with patch('flan.preprocess.downloader.urlopen', return_value=response):
                with self.assertRaisesRegex(OSError, 'Incomplete download'):
                    downloader._download_file('https://example.invalid/reference', target)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_windows_source_is_opened_as_a_local_file(self):
        from flan.preprocess.downloader import SourceArgs, TGDownloader
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / 'reference.vcf'
            with patch('flan.preprocess.downloader.Path.open', return_value=io.BytesIO(b'local data')) as opened:
                with patch('flan.preprocess.downloader.urlopen') as fetch:
                    TGDownloader(SourceArgs())._download_file(r'C:\data\reference.vcf', target)
            opened.assert_called_once_with('rb')
            fetch.assert_not_called()
            self.assertEqual(target.read_bytes(), b'local data')

    def test_default_configuration_does_not_require_home_environment(self):
        environment = os.environ.copy()
        environment.pop('HOME', None)
        result = subprocess.run(
            [str(Path(sys.executable).with_name('flan')), 'global', 'prepare', '--check-config'],
            env=environment, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_federated_servers_bind_only_to_loopback(self):
        from flan.fl_engine.utils import ServerArgs
        from flan.pca.federated_plink import FedPCAServer
        from flan.utils.cache import CacheArgs, FileCache
        for host in ('0.0.0.0', '::', '192.168.1.2', 'public.example'):
            with self.subTest(host=host), self.assertRaisesRegex(ValueError, 'loopback'):
                ServerArgs(host, 7501, 'pstack', 1)
        self.assertEqual(ServerArgs('::1', 7501, 'pstack', 1).listen_address(), '[::1]:7501')
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=1))
            with patch('flan.pca.federated_plink.start_server') as start:
                FedPCAServer(ServerArgs('localhost', 7501, 'pstack', 1)).fit_transform(cache)
            self.assertEqual(start.call_count, 2)
            self.assertTrue(all(call.kwargs['server_address'] == '127.0.0.1:7501' for call in start.call_args_list))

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
