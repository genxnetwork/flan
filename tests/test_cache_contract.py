"""Cache artifacts from a different variant/PCA contract cannot authorize later stages."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from flan.utils.cache import CacheArgs, FileCache, PREPARATION_VERSION


class CacheContractTests(unittest.TestCase):
    def test_incompatible_prepared_artifacts_block_fit_and_prediction(self):
        with tempfile.TemporaryDirectory() as root:
            for role in ('global', 'client', 'server'):
                cache = FileCache(CacheArgs(Path(root) / role, 1))
                cache.claim_role(role)
                cache.mark_prepared(2)
                cache.mark_fitted(2)
                path = cache.root / '.prepared.json'
                current = json.loads(path.read_text())
                self.assertEqual(current['pipeline_version'], PREPARATION_VERSION)
                for version in (None, 1, 999):
                    old = current.copy()
                    old.pop('pipeline_version')
                    if version is not None:
                        old['pipeline_version'] = version
                    path.write_text(json.dumps(old))
                    for require in (cache.require_prepared, cache.require_fitted):
                        with self.subTest(role=role, version=version), self.assertRaisesRegex(ValueError, 'pipeline version'):
                            require(2)
                cache.mark_prepared(2)
                cache.mark_fitted(2)
                cache.require_fitted(2)

    def test_partial_preparation_cannot_certify_legacy_artifacts(self):
        from flan.node import NodeAncestry
        from flan.server import AncestryServer
        with tempfile.TemporaryDirectory() as root:
            for role, workflow_type in (('client', NodeAncestry), ('server', AncestryServer)):
                cache = FileCache(CacheArgs(Path(root) / role, 1))
                cache.claim_role(role)
                cache.mark_prepared(2)
                path = cache.root / '.prepared.json'
                marker = json.loads(path.read_text())
                marker.pop('pipeline_version')
                path.write_text(json.dumps(marker))
                calls = []
                workflow = workflow_type.__new__(workflow_type)
                workflow.cache = cache
                workflow.args = SimpleNamespace(start_stage='pca', pca=SimpleNamespace(n_components=2),
                                                federation=SimpleNamespace(n_components=2))
                workflow._prediction_owner = None
                workflow.stages = [('pca', SimpleNamespace(fit_transform=lambda value: calls.append(value)))]
                with self.subTest(role=role), self.assertRaisesRegex(ValueError, 'pipeline version'):
                    workflow.prepare()
                self.assertEqual(calls, [])
                self.assertEqual(json.loads(path.read_text()), marker)
                cache.mark_prepared(2)
                workflow.prepare()
                self.assertEqual(calls, [cache])
                cache.require_prepared(2)


if __name__ == '__main__':
    unittest.main()
