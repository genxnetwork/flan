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
            original_open = Path.open
            def open_source(path, *args, **kwargs):
                if str(path) == r'C:\data\reference.vcf':
                    return io.BytesIO(b'local data')
                return original_open(path, *args, **kwargs)
            with patch('flan.preprocess.downloader.Path.open', new=open_source):
                with patch('flan.preprocess.downloader.urlopen') as fetch:
                    TGDownloader(SourceArgs())._download_file(r'C:\data\reference.vcf', target)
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
        if os.name == 'posix':
            with tempfile.TemporaryDirectory() as root:
                code = "from unittest.mock import patch; from types import SimpleNamespace; from pathlib import Path; import sys; from flan.utils.cache import CacheArgs,FileCache; stub=SimpleNamespace(pw_dir=sys.argv[1]); context=patch('pwd.getpwuid',return_value=stub); context.start(); cache=FileCache(CacheArgs(num_folds=1)); assert cache.root == Path(sys.argv[1])/'.cache'/'deep_ancestry'; assert cache.root.is_dir()"
                result = subprocess.run([sys.executable, '-c', code, root], env=environment,
                                        capture_output=True, text=True, check=False)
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
            import pandas
            metadata = pandas.DataFrame({'#CHROM': ['1'], 'ID': ['rs1'], 'REF': ['A'], 'ALT': ['G']})
            with patch('flan.pca.federated_plink.start_server') as start, patch('flan.pca.federated_plink._read_counts', return_value=metadata):
                FedPCAServer(ServerArgs('localhost', 7501, 'pstack', 1)).fit_transform(cache)
            self.assertEqual(start.call_count, 2)
            self.assertEqual([call.kwargs['server_address'] for call in start.call_args_list],
                             ['127.0.0.1:7501', '127.0.0.1:7502'])

    def test_package_root_exposes_federated_pca_server(self):
        from flan import FedPCAServer
        from flan.pca.federated_plink import FedPCAServer as implementation
        self.assertIs(FedPCAServer, implementation)
        import flan
        from flan.nn import lightning, loader
        for name in ('X', 'Y', 'DataModule', 'PredDataModule'):
            self.assertIs(getattr(flan, name), getattr(lightning, name))
        self.assertIs(flan.LocalDataLoader, loader.LocalDataLoader)

    def test_successful_plink_stderr_is_visible(self):
        from contextlib import redirect_stdout, redirect_stderr
        from flan.utils.plink import run_plink
        result = subprocess.CompletedProcess(['plink2'], 0, b'result', b'important warning')
        output, errors = io.StringIO(), io.StringIO()
        with patch('flan.utils.plink.subprocess.run', return_value=result), redirect_stdout(output), redirect_stderr(errors):
            run_plink(['--version'])
        self.assertIn('result', output.getvalue())
        self.assertIn('important warning', errors.getvalue())

    @unittest.skipUnless(os.name == 'posix', 'POSIX permissions')
    def test_standalone_plink_creates_private_files(self):
        with tempfile.TemporaryDirectory() as root:
            probe = Path(root) / 'probe'
            probe.write_text(f'#!{sys.executable}\nfrom pathlib import Path\nPath("output.pgen").write_text("private")\n')
            probe.chmod(0o755)
            env = os.environ.copy()
            env['FLAN_PLINK2'] = str(probe)
            result = subprocess.run([str(Path(sys.executable).with_name('plink2'))],
                cwd=root, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((Path(root) / 'output.pgen').stat().st_mode & 0o777, 0o600)

    @unittest.skipUnless(os.name == 'posix', 'POSIX symbolic links')
    def test_cache_root_symlink_is_rejected_before_target_permissions_change(self):
        from flan.utils.cache import CacheArgs, FileCache
        with tempfile.TemporaryDirectory() as root:
            target, link = Path(root) / 'shared', Path(root) / 'cache'
            target.mkdir(mode=0o755)
            target.chmod(0o755)
            link.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'symbolic link'):
                FileCache(CacheArgs(path=link, num_folds=1))
            self.assertEqual(target.stat().st_mode & 0o777, 0o755)
            self.assertEqual(list(target.iterdir()), [])

    @unittest.skipUnless(os.name == 'posix', 'POSIX shared/exclusive locks')
    def test_cache_serializes_writers_and_allows_shared_readers(self):
        from flan.utils.cache import CacheArgs, FileCache
        with tempfile.TemporaryDirectory() as root:
            first = FileCache(CacheArgs(path=root, num_folds=1))
            second = FileCache(CacheArgs(path=root, num_folds=1))
            third = FileCache(CacheArgs(path=root, num_folds=1))
            with first.operation():
                with self.assertRaises(BlockingIOError), second.operation(blocking=False):
                    self.fail('second writer entered')
            with first.operation(exclusive=False), second.operation(exclusive=False, blocking=False):
                with self.assertRaises(BlockingIOError), third.operation(blocking=False):
                    self.fail('writer entered during predictions')
            with second.operation(blocking=False):
                pass

    def test_prediction_workspace_lease_preserves_active_and_reclaims_crashed_runs(self):
        from flan.utils.cache import CacheArgs, FileCache, PredictionWorkspace
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=1))
            workspace = PredictionWorkspace(cache.root)
            try:
                original_chmod = Path.chmod
                def finishing_reader(path, *args, **kwargs):
                    if path == workspace.lease_path:
                        raise FileNotFoundError('concurrent reader removed its lease')
                    return original_chmod(path, *args, **kwargs)
                with patch('flan.utils.cache.Path.chmod', new=finishing_reader):
                    FileCache(CacheArgs(path=root, num_folds=1))
                self.assertTrue(workspace.path.exists())
            finally:
                workspace.close()
            code = 'from flan.utils.cache import FileCache,CacheArgs,PredictionWorkspace; import sys,os; c=FileCache(CacheArgs(path=sys.argv[1],num_folds=1)); w=PredictionWorkspace(c.root); print(str(w.path),flush=True); os._exit(0)'
            result = subprocess.run([sys.executable, '-c', code, root], capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            abandoned = Path(result.stdout.strip())
            self.assertTrue(abandoned.exists())
            FileCache(CacheArgs(path=root, num_folds=1))
            self.assertFalse(abandoned.exists())
            self.assertEqual(list(Path(root).glob('.prediction-*.lock')), [])

    def test_lengthless_download_requires_digest_and_cached_corruption_is_detected(self):
        import hashlib
        from flan.preprocess.downloader import SourceArgs, TGDownloader
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / 'data'
            downloader = TGDownloader(SourceArgs())
            response = io.BytesIO(b'complete')
            response.headers = {}
            with patch('flan.preprocess.downloader.urlopen', return_value=response):
                with self.assertRaisesRegex(ValueError, 'requires an expected SHA-256'):
                    downloader._download_file('https://example.invalid/data', target)
            self.assertFalse(target.exists())
            digest = hashlib.sha256(b'complete').hexdigest()
            response = io.BytesIO(b'complete')
            response.headers = {}
            with patch('flan.preprocess.downloader.urlopen', return_value=response):
                downloader._download_file('https://example.invalid/data', target, expected_sha256=digest)
            target.write_bytes(b'corrupt')
            response = io.BytesIO(b'complete')
            response.headers = {}
            with patch('flan.preprocess.downloader.urlopen', return_value=response) as fetch:
                downloader._download_file('https://example.invalid/data', target, expected_sha256=digest)
            fetch.assert_called_once()
            self.assertEqual(target.read_bytes(), b'complete')

    def test_panel_rewrite_is_atomic_on_failure(self):
        from flan.utils.cache import CacheArgs, FileCache
        from flan.preprocess.downloader import SourceArgs, TGDownloader
        import pandas
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=1))
            (cache.root / 'source.panel.tsv').write_text('sample\tpop\na\tGBR\n')
            cache.phenotype_path().write_text('previous complete panel')
            def interrupted(frame, path, **kwargs):
                Path(path).write_text('partial')
                raise OSError('disk full')
            with patch.object(pandas.DataFrame, 'to_csv', new=interrupted):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    TGDownloader(SourceArgs())._create_keep_samples_file(cache)
            self.assertEqual(cache.phenotype_path().read_text(), 'previous complete panel')
            self.assertEqual(list(cache.phenotype_path().parent.glob('*.part')), [])

    @staticmethod
    def workflow(root):
        from flan import GlobalAncestry
        configs = str(importlib.resources.files('flan') / 'configs')
        with hydra.initialize_config_dir(version_base='1.3', config_dir=configs):
            args = instantiate(hydra.compose(config_name='config', overrides=[
                f'cache.path={json.dumps(str(root))}', 'cache.num_folds=1', 'pca.n_components=2']))
        return GlobalAncestry(args)

    def test_interrupted_prepare_invalidates_completion_before_fit(self):
        with tempfile.TemporaryDirectory() as root:
            workflow = self.workflow(root)
            workflow.cache.mark_prepared(2)
            workflow.cache.mark_fitted(2)
            with patch.object(workflow.tg_downloader, 'fit_transform', side_effect=OSError('interrupted')):
                with self.assertRaisesRegex(OSError, 'interrupted'):
                    workflow.prepare()
            with self.assertRaisesRegex(ValueError, 'not prepared'):
                workflow.fit()
            with self.assertRaisesRegex(ValueError, 'not prepared'):
                workflow.prepare_for_prediction()
            self.assertIsNone(workflow._prediction_owner)

    def test_workflow_rejects_overlapping_prediction_lifecycles(self):
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as root:
            workflow = self.workflow(root)
            workflow.cache.mark_prepared(2)
            workflow.cache.mark_fitted(2)
            prefix = Path(root) / 'input'
            for extension in ('.pgen', '.pvar', '.psam'):
                Path(str(prefix) + extension).write_text('test data')
            workflow.args.predict.pfile = str(prefix)
            with patch('flan.glbl.QC'), patch.object(workflow.pca, 'predict'):
                workflow.prepare_for_prediction()
                path = workflow.cache.prediction_root
                try:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        future = pool.submit(workflow.prepare_for_prediction)
                        with self.assertRaisesRegex(RuntimeError, 'already active'):
                            future.result()
                        future = pool.submit(workflow.close)
                        with self.assertRaisesRegex(RuntimeError, 'owning this prediction'):
                            future.result()
                    self.assertEqual(workflow.cache.prediction_root, path)
                    self.assertTrue(path.exists())
                finally:
                    workflow.close()
                self.assertFalse(path.exists())

    def test_reference_overrides_must_be_paired(self):
        from flan.preprocess.downloader import SourceArgs, TGDownloader
        for args in (SourceArgs(link='reference.vcf.gz'), SourceArgs(panel='panel.tsv')):
            with self.assertRaisesRegex(ValueError, 'both source.link and source.panel'):
                TGDownloader(args)

    def test_vcf_validation_requires_samples_and_complete_records(self):
        import gzip
        from flan.preprocess.downloader import TGDownloader
        header = '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT'
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'reference.vcf.gz'
            for contents in (header+'\n', header+'\tsample1\tsample2\n1\t1\trs1\tA\tG\t.\tPASS\t.\tGT\t0/1\n'):
                with gzip.open(path, 'wt') as output:
                    output.write(contents)
                with self.assertRaisesRegex(ValueError, 'sample columns|record/header'):
                    TGDownloader._validate_vcf(path)

    def test_panel_validation_rejects_duplicate_sample_ids(self):
        from flan.preprocess.downloader import TGDownloader
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'panel.tsv'
            path.write_text('sample\tpop\na\tGBR\na\tYRI\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate sample ID.*a'):
                TGDownloader._validate_panel(path)

    def test_unrelated_directory_is_rejected_without_permission_changes(self):
        from flan.utils.cache import CacheArgs, FileCache
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'project'
            path.mkdir(mode=0o755)
            document = path / 'unrelated.txt'
            document.write_text('preserve me')
            document.chmod(0o644)
            before = path.stat().st_mode
            with self.assertRaisesRegex(ValueError, 'unrelated entries'):
                FileCache(CacheArgs(path=path, num_folds=1))
            self.assertEqual(path.stat().st_mode, before)
            self.assertEqual(document.stat().st_mode & 0o777, 0o644)
            self.assertEqual(list(path.iterdir()), [document])

    def test_failed_workspace_cleanup_remains_reclaimable(self):
        from flan.utils.cache import CacheArgs, FileCache, PredictionWorkspace
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=1))
            workspace = PredictionWorkspace(cache.root)
            with patch('flan.utils.cache.shutil.rmtree', side_effect=OSError('temporary failure')):
                with self.assertRaisesRegex(OSError, 'temporary failure'):
                    workspace.close()
            self.assertTrue(workspace.lease_path.exists())
            FileCache(CacheArgs(path=root, num_folds=1))
            self.assertFalse(workspace.path.exists())
            self.assertFalse(workspace.lease_path.exists())

    def test_reference_split_preserves_numeric_sample_and_family_ids(self):
        import pandas
        from flan.utils.cache import CacheArgs, FileCache
        from flan.preprocess.sample_splitter import SplitArgs, FoldSplitter
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=1))
            ids = [f'{index:03}' for index in range(40)]
            pandas.DataFrame({'#FID': ['000']*40, 'IID': ids}).to_csv(cache.ids_path(), sep='\t', index=False)
            y = pandas.Series(['GBR', 'YRI']*20, index=ids)
            FoldSplitter(SplitArgs(1))._split_ids(cache, y)
            parts = [pandas.read_table(cache.ids_path(0, part), dtype=str) for part in ('train', 'val', 'test')]
            self.assertEqual(set(pandas.concat(parts)['IID']), set(ids))
            self.assertTrue(all((part['FID'] == '000').all() for part in parts))

    def test_prediction_report_preserves_numeric_sample_and_family_ids(self):
        import csv
        import torch
        from types import SimpleNamespace
        from flan import GlobalAncestry
        from flan.utils.cache import CacheArgs, FileCache
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=Path(root)/'cache', num_folds=1))
            Path(str(cache.pfile_path(part='pred'))+'.psam').write_text('#FID\tIID\tSEX\n000\t0007\t1\n')
            report = Path(root)/'report'
            workflow = GlobalAncestry.__new__(GlobalAncestry)
            workflow.cache = cache
            workflow.args = SimpleNamespace(predict=SimpleNamespace(report_dir=report))
            workflow.report([torch.tensor([[0., 1.]])], numpy.asarray(['GBR','YRI']))
            with (report/'predictions.tsv').open() as source:
                rows = list(csv.DictReader(source, delimiter='\t'))
            self.assertEqual((rows[0]['#FID'], rows[0]['IID'], rows[0]['Ancestry']), ('000','0007','YRI'))

    def test_cache_workflow_role_rejects_cross_mode_artifacts(self):
        from flan.utils.cache import CacheArgs, FileCache
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=1))
            cache.mark_prepared(2)
            cache.mark_fitted(2)
            cache.claim_role('client')
            with self.assertRaisesRegex(ValueError, 'not prepared'):
                cache.require_prepared(2)
            cache.mark_prepared(2)
            cache.mark_fitted(2)
            cache.claim_role('client')
            cache.require_fitted(2)
            with self.assertRaisesRegex(ValueError, 'another workflow'):
                cache.claim_role('global')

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

    def test_training_validation_and_test_keep_partial_batches(self):
        from flan.nn.lightning import DataModule, X, Y
        x = numpy.zeros((3, 2), dtype=numpy.float32)
        y = numpy.zeros(3, dtype=numpy.int64)
        data = DataModule(X(x, x, x), Y(y, y, y), batch_size=4)
        self.assertEqual(sum(len(batch[0]) for batch in data.train_dataloader()), 3)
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

    def test_cli_rejects_prediction_on_aggregation_server(self):
        result = subprocess.run(
            [str(Path(sys.executable).with_name("flan")), "server", "predict"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("prediction runs on a client", result.stderr)


if __name__ == "__main__":
    unittest.main()
