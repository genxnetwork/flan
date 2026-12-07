"""Portable node/server paths and a resolvable report profile."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


CONFIGS = str(Path(__file__).resolve().parents[1] / 'flan/configs')


def configured(name, overrides=()):
    with initialize_config_dir(config_dir=CONFIGS, version_base='1.2'):
        return instantiate(compose(config_name=name, overrides=list(overrides)))


class ConfigProfileTests(unittest.TestCase):
    def test_partial_preparation_tracks_processing_settings_not_transport(self):
        from flan.node import NodeAncestry
        from flan.server import AncestryServer
        from flan.utils.cache import CacheArgs, FileCache
        with tempfile.TemporaryDirectory() as root:
            node = NodeAncestry.__new__(NodeAncestry)
            node.args = configured('node')
            prefix = Path(root) / 'input'
            for extension in ('.pgen', '.psam', '.pvar'):
                Path(str(prefix) + extension).write_text('stable input')
            node.args.source.link = str(prefix)
            node.cache = FileCache(CacheArgs(Path(root) / 'node', 1))
            node.cache.mark_prepared(10, node._preparation_configuration())
            node.args.node.connect_timeout += 1
            node.cache.require_prepared(10, node._preparation_configuration())
            node.args.qc.variant['--maf'] = '0.25'
            with self.assertRaisesRegex(ValueError, 'Partial preparation configuration differs'):
                node.cache.require_prepared(10, node._preparation_configuration())
            node.args.qc.variant['--maf'] = '0.15'
            node.args.federation.min_clients += 1
            with self.assertRaisesRegex(ValueError, 'Partial preparation configuration differs'):
                node.cache.require_prepared(10, node._preparation_configuration())
            node.args.federation.min_clients -= 1
            Path(str(prefix) + '.pgen').write_text('changed input at the same path')
            with self.assertRaisesRegex(ValueError, 'Partial preparation configuration differs'):
                node.cache.require_prepared(10, node._preparation_configuration())
            server = AncestryServer.__new__(AncestryServer)
            server.args = configured('server')
            server.cache = FileCache(CacheArgs(Path(root) / 'server', 1))
            server.cache.mark_prepared(10, server._preparation_configuration())
            server.args.fed_qc.timeout += 1
            server.cache.require_prepared(10, server._preparation_configuration())
            server.args.fed_qc.min_clients += 1
            with self.assertRaisesRegex(ValueError, 'Partial preparation configuration differs'):
                server.cache.require_prepared(10, server._preparation_configuration())
            server.args.fed_qc.min_clients -= 1
            server.args.fed_pca.min_clients += 1
            with self.assertRaisesRegex(ValueError, 'Partial preparation configuration differs'):
                server.cache.require_prepared(10, server._preparation_configuration())
            server.args.fed_pca.min_clients -= 1
            for field, changed in (('strategy', 'changed-strategy'), ('strategy_args', {'changed': True})):
                original = getattr(server.args.fed_qc, field)
                setattr(server.args.fed_qc, field, changed)
                with self.assertRaisesRegex(ValueError, 'Partial preparation configuration differs'):
                    server.cache.require_prepared(10, server._preparation_configuration())
                setattr(server.args.fed_qc, field, original)

    def test_partial_preparation_requires_an_explicit_unchanged_cohort(self):
        from flan.node import NodeAncestry
        from flan.server import AncestryServer
        from flan.utils.cache import CacheArgs, FileCache
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root) / 'input'
            for extension in ('.pgen', '.psam', '.pvar'):
                Path(str(prefix) + extension).write_text('stable input')
            for profile, workflow_type in (('node', NodeAncestry), ('server', AncestryServer)):
                workflow = workflow_type.__new__(workflow_type)
                workflow.args = configured(profile)
                if profile == 'node':
                    workflow.args.source.link = str(prefix)
                workflow.cache = FileCache(CacheArgs(Path(root) / profile, 1))
                workflow._prediction_owner = None
                workflow.args.start_stage = 'pca'
                calls = []
                workflow.stages = [('pca', SimpleNamespace(fit_transform=lambda cache: calls.append(cache)))]
                workflow.cache.mark_prepared(10, workflow._preparation_configuration())
                marker = workflow.cache.root / '.prepared.json'
                previous = marker.read_bytes()
                with self.subTest(profile=profile), self.assertRaisesRegex(ValueError, 'requires federation.cohort_id'):
                    workflow.prepare()
                self.assertEqual(marker.read_bytes(), previous)
                self.assertEqual(calls, [])
                workflow.args.federation.cohort_id = 'study-participants-v1'
                workflow.cache.mark_prepared(10, workflow._preparation_configuration())
                workflow.prepare()
                self.assertEqual(calls, [workflow.cache])
                previous = marker.read_bytes()
                workflow.args.federation.cohort_id = 'study-participants-v2'
                with self.assertRaisesRegex(ValueError, 'Partial preparation configuration differs'):
                    workflow.prepare()
                self.assertEqual(marker.read_bytes(), previous)
                self.assertEqual(calls, [workflow.cache])

    def test_node_and_server_default_paths_are_independent_of_cwd(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ):
            os.environ.pop('FLAN_CACHE_DIR', None)
            os.environ.pop('FLAN_DATA_DIR', None)
            snapshots = []
            try:
                for directory in (Path(root), Path(root) / 'other'):
                    directory.mkdir(exist_ok=True)
                    os.chdir(directory)
                    node, server = configured('node'), configured('server')
                    snapshots.append((Path(node.cache.path).expanduser(),
                                      Path(node.source.link).expanduser(),
                                      Path(server.cache.path).expanduser()))
            finally:
                os.chdir(original)
            self.assertEqual(snapshots[0], snapshots[1])
            self.assertTrue(all(path.is_absolute() for path in snapshots[0]))
            self.assertNotEqual(snapshots[0][0], snapshots[0][2])
            global_path = Path(configured('config').cache.path).expanduser()
            self.assertFalse(snapshots[0][0].is_relative_to(global_path))
            self.assertFalse(snapshots[0][2].is_relative_to(global_path))

    def test_node_and_server_path_roots_are_configurable(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            'FLAN_CACHE_DIR': str(Path(root) / 'caches'), 'FLAN_DATA_DIR': str(Path(root) / 'data'),
        }):
            for profile in ('node1', 'node2'):
                node = configured('node', [f'cache={profile}', f'source={profile}_50' if profile == 'node1' else 'source=node2_pgen50'])
                self.assertEqual(Path(node.cache.path), Path(root) / 'caches' / profile)
                self.assertEqual(Path(node.source.link), Path(root) / 'data' / f'{profile}_50')
            self.assertEqual(Path(configured('server').cache.path), Path(root) / 'caches/server')

    def test_report_profile_uses_the_prediction_dataclass(self):
        from flan.glbl import PredArgs
        args = configured('config', ['+output=report'])
        self.assertIsInstance(args.predict, PredArgs)
        self.assertEqual(args.predict.report_dir, 'output')


if __name__ == '__main__':
    unittest.main()
