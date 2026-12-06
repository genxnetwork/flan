"""Protocol, feature-coordinate and checkpoint contracts for federated ancestry."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy
import pandas
import torch
from flwr.common import Code, Status, FitRes, ndarrays_to_parameters, parameters_to_ndarrays

from flan.fl_engine.strategy import AllClientsStrategy, start_server
from flan.fl_engine.ancestry import FederationArgs, AncestryFedAvg, AncestryClient, _model, _arrays, _apply
from flan.nn.models import MLPClassifier
from flan.utils.cache import CacheArgs, FileCache
from flan.pca.federated_plink import FedPCAClient, FedPCAStrategy


def result(cid, arrays, count=1, metrics=None):
    return SimpleNamespace(cid=cid), FitRes(status=Status(Code.OK, ''),
        parameters=ndarrays_to_parameters(arrays), num_examples=count, metrics=metrics or {})


def toy_reference(root):
    cache = FileCache(CacheArgs(path=root, num_folds=1))
    frame = pandas.DataFrame({'#CHROM': ['1'] * 3, 'ID': ['rs1', 'rs2', 'rs3'],
                              'REF': ['A'] * 3, 'ALT': ['G'] * 3})
    counts = frame.copy()
    counts['ALT_CTS'], counts['OBS_CT'] = [4, 3, 2], [8, 8, 8]
    counts.to_csv(cache.pca_path(0, 'train', 'counts'), sep='\t', index=False)
    frame['A1'], frame['PC1'], frame['PC2'] = ['G'] * 3, [1., 0., 1.], [0., 1., 0.]
    frame.to_csv(cache.pca_path(0, 'train', 'allele'), sep='\t', index=False)
    cache.mark_prepared(2)
    return cache


class FederationTests(unittest.TestCase):
    def test_federation_settings_reject_invalid_vocabularies_and_colliding_ports(self):
        for overrides in ({'classes': ['GBR', 'GBR']}, {'classes': ['GBR']},
                          {'classes': ['GBR', 'UNKNOWN']}, {'qc_port': 7502},
                          {'rounds': 0}, {'local_epochs': 0}, {'timeout': float('inf')}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                FederationArgs(**overrides)

    def test_waiting_for_clients_has_a_finite_deadline(self):
        strategy = AllClientsStrategy(stage='test', timeout=0.25)
        manager = SimpleNamespace(wait_for=lambda count, timeout: False)
        with self.assertRaisesRegex(TimeoutError, 'timed out waiting'):
            strategy._clients(manager)

    def test_participant_cohort_is_fixed_and_disconnects_are_rejected(self):
        strategy = AllClientsStrategy(stage='test')
        clients = {name: SimpleNamespace(cid=name) for name in ('a', 'b')}
        manager = SimpleNamespace(wait_for=lambda *args, **kwargs: True, all=lambda: clients)
        self.assertEqual(len(strategy._clients(manager)), 2)
        clients['c'] = SimpleNamespace(cid='c')
        self.assertEqual({client.cid for client in strategy._clients(manager)}, {'a', 'b'})
        del clients['b']
        with self.assertRaisesRegex(RuntimeError, 'disconnected'):
            strategy._clients(manager)

    def test_server_stops_listener_when_training_raises(self):
        strategy = AllClientsStrategy(stage='test')
        with patch('flan.fl_engine.strategy.start_grpc_server') as listen, patch('flan.fl_engine.strategy.Server') as server:
            server.return_value.fit.side_effect = RuntimeError('round failed')
            with self.assertRaisesRegex(RuntimeError, 'round failed'):
                start_server(server_address='127.0.0.1:7504', strategy=strategy)
            server.return_value.disconnect_all_clients.assert_not_called()
            listen.return_value.stop.assert_called_once_with(grace=0)

    def test_model_rejects_nonfinite_or_mismatched_tensors_without_partial_update(self):
        model = _model(FederationArgs(n_components=2, classes=['GBR', 'YRI']))
        original = _arrays(model)
        for invalid in ('nan', 'shape', 'dtype'):
            arrays = [numpy.full_like(value, 1) for value in original]
            if invalid == 'nan':
                arrays[-1][0] = numpy.nan
            elif invalid == 'shape':
                arrays[-1] = numpy.zeros((99,), dtype=numpy.float32)
            else:
                arrays[-1] = arrays[-1].astype(numpy.float64)
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'Invalid federated model tensor'):
                _apply(model, arrays)
            for before, after in zip(original, _arrays(model)):
                numpy.testing.assert_array_equal(before, after)

    def test_fedavg_uses_training_counts_and_writes_a_loadable_aggregated_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            cache = toy_reference(root)
            args = FederationArgs(rounds=1, n_components=2, classes=['GBR', 'YRI'])
            strategy = AncestryFedAvg(args, cache)
            tensors = _arrays(strategy.model)
            metrics = {'pca_hash': strategy.pca_hash, 'run_id': strategy.run_id}
            first = result('a', [numpy.ones_like(value) for value in tensors], 2, metrics)
            second = result('b', [numpy.full_like(value, 4) for value in tensors], 1, metrics)
            parameters, _ = strategy.aggregate_fit(1, [first, second], [])
            for values in parameters_to_ndarrays(parameters):
                numpy.testing.assert_allclose(values, 2)
            loaded = MLPClassifier.load_from_checkpoint(cache.best_model_path(0), optim_params=None,
                scheduler_params=None, loss=torch.nn.functional.cross_entropy)
            for values in _arrays(loaded):
                numpy.testing.assert_allclose(values, 2)
            metadata = json.loads((cache.root / '.federation.json').read_text())
            self.assertEqual(metadata['classes'], ['GBR', 'YRI'])

    def test_pstack_and_pcov_produce_the_same_feature_subspace(self):
        metadata = numpy.array([['1', f'rs{i}', 'A', 'G'] for i in range(3)])
        matrices = [numpy.array([[3., 0., 1.], [0., 2., 0.]]),
                    numpy.array([[2., 0., 0.], [0., 1., 0.5]])]
        vectors = []
        for method in ('pstack', 'pcov'):
            strategy = FedPCAStrategy(method, n_components=2, metadata=metadata)
            payloads = [matrix if method == 'pstack' else matrix.T @ matrix for matrix in matrices]
            replies = [result(str(i), [matrix, metadata], 2, {'method': method}) for i, matrix in enumerate(payloads)]
            parameters, _ = strategy.aggregate_fit(1, replies, [])
            vectors.append(parameters_to_ndarrays(parameters)[0])
        numpy.testing.assert_allclose(vectors[0].T @ vectors[0], vectors[1].T @ vectors[1], atol=1e-10)

    def test_local_pca_selects_alt_rows_from_both_allele_output(self):
        with tempfile.TemporaryDirectory() as root:
            cache = toy_reference(root)
            path = cache.pca_path(0, 'train', 'allele')
            alternate = pandas.read_table(path)
            reference = alternate.copy()
            reference['A1'] = reference['REF']
            reference[['PC1', 'PC2']] *= -1
            pandas.concat([reference, alternate]).to_csv(path, sep='\t', index=False)
            cache.pca_path(0, 'train', 'eigenval').write_text('4\n1\n')
            matrix, metadata = FedPCAClient('pstack', cache, 2).load_pstack_component()
            numpy.testing.assert_allclose(matrix, [[2 ** 0.5, 0., 2 ** 0.5], [0., 1., 0.]])
            self.assertEqual(metadata[:, 1].tolist(), ['rs1', 'rs2', 'rs3'])

    def test_local_single_class_uses_the_shared_federation_vocabulary(self):
        from flan.glbl import TrainArgs
        from flan.nn.models import OptimizerArgs, SchedulerArgs
        with tempfile.TemporaryDirectory() as root:
            cache = toy_reference(root)
            for part in ('train', 'val', 'test'):
                ids = [f'{part}{index}' for index in range(4)]
                pandas.DataFrame({'IID': ids, 'ancestry': ['YRI'] * 4}).to_csv(
                    cache.phenotype_path(0, part), sep='\t', index=False)
                pandas.DataFrame({'#IID': ids, 'PC1_AVG': [0.1, 0.2, 0.3, 0.4],
                                  'PC2_AVG': [0.4, 0.3, 0.2, 0.1]}).to_csv(
                    cache.pca_path(0, part, 'sscore'), sep='\t', index=False)
            args = FederationArgs(n_components=2, classes=['GBR', 'YRI'])
            client = AncestryClient(args, cache, TrainArgs(4, 'cpu'), OptimizerArgs(), SchedulerArgs(), 'test')
            numpy.testing.assert_array_equal(client.y.train, [1, 1, 1, 1])
            config = {'stage': 'ancestry-fit', 'classes': json.dumps(args.classes), 'n_components': 2,
                      'rounds': args.rounds, 'local_epochs': args.local_epochs, 'run_id': 'test',
                      'pca_hash': client.pca_hash}
            with self.assertRaisesRegex(ValueError, 'settings differ'):
                client._check_config({**config, 'pca_hash': 'wrong reference'})
            client._check_config(config)
            with self.assertRaisesRegex(ValueError, 'run changed'):
                client._check_config({**config, 'run_id': 'other'})

    def test_client_pgen_copy_supports_both_variant_formats_without_stale_files(self):
        from flan.preprocess.pgen import PgenCopy
        from flan.preprocess.downloader import SourceArgs
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=Path(root)/'cache', num_folds=1))
            prefix = str(Path(root)/'input')
            for variant in ('.pvar', '.pvar.zst'):
                for suffix in ('.pvar', '.pvar.zst'):
                    Path(prefix+suffix).unlink(missing_ok=True)
                for suffix in ('.pgen', '.psam', variant):
                    Path(prefix+suffix).write_bytes(('data'+suffix).encode())
                PgenCopy(SourceArgs(link=prefix)).fit_transform(cache)
                for suffix in ('.pgen', '.psam', variant):
                    self.assertEqual(Path(str(cache.pfile_path())+suffix).read_bytes(), ('data'+suffix).encode())
                other = '.pvar' if variant == '.pvar.zst' else '.pvar.zst'
                self.assertFalse(Path(str(cache.pfile_path())+other).exists())

    def test_client_phenotypes_support_headered_and_legacy_sample_files(self):
        from flan.preprocess.pgen import PhenotypeExtractor
        with tempfile.TemporaryDirectory() as root:
            cache = FileCache(CacheArgs(path=root, num_folds=1))
            path = cache.pfile_path().with_suffix('.psam')
            path.write_text('#IID\tSEX\tPopulation\na\t1\tGBR\nb\t2\tYRI\n')
            PhenotypeExtractor().fit_transform(cache)
            labels = pandas.read_table(cache.phenotype_path())
            self.assertEqual(labels['ancestry'].tolist(), ['GBR', 'YRI'])
            # A legacy sample named IID must not be mistaken for a header.
            path.write_text('IID\t0\t0\t1\tEUR\tGBR\nb\t0\t0\t2\tAFR\tYRI\n')
            PhenotypeExtractor().fit_transform(cache)
            labels = pandas.read_table(cache.phenotype_path())
            self.assertEqual(labels['IID'].tolist(), ['IID', 'b'])
            self.assertTrue(path.read_text().startswith('#IID\t'))


if __name__ == '__main__':
    unittest.main()
