"""Audit the wheel checker's literal argv and failure propagation."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location('wheel_checker', Path(__file__).resolve().parents[1] / 'scripts/check_wheel.py')
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class WheelCheckerTests(unittest.TestCase):
    def test_arguments_are_literal_without_shell_evaluation(self):
        with tempfile.TemporaryDirectory() as root:
            marker = Path(root) / 'unexpected'
            argument = f'path with spaces; $(touch {marker}) `touch {marker}` | &'
            result = CHECKER._run_checked(
                [sys.executable, '-c', 'import sys; print(sys.argv[1])', argument],
                cwd=root, capture=True, timeout=5,
            )
            self.assertEqual(result.stdout.strip(), argument)
            self.assertFalse(marker.exists())

    def test_nonzero_child_status_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(subprocess.CalledProcessError) as error:
                CHECKER._run_checked([sys.executable, '-c', 'raise SystemExit(7)'], cwd=root, timeout=5)
            self.assertEqual(error.exception.returncode, 7)


if __name__ == '__main__':
    unittest.main()
