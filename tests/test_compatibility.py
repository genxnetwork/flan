"""Keep older root-level configuration targets usable from the installed package."""
from pathlib import Path
import subprocess
import sys
import unittest


class CompatibilityTests(unittest.TestCase):
    def test_legacy_import_stays_lightweight(self):
        result = subprocess.run(
            [sys.executable, '-c',
             'import deep_ancestry, flan, sys; '
             'assert deep_ancestry.__all__ == flan.__all__; '
             'assert "torch" not in sys.modules; assert "mlflow" not in sys.modules'],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_hydra_target_resolves_to_canonical_class(self):
        from hydra.utils import get_class
        from flan import GlobalArgs
        self.assertIs(get_class('deep_ancestry.GlobalArgs'), GlobalArgs)


if __name__ == '__main__':
    unittest.main()
