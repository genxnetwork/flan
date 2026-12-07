"""Check installed package compatibility outside the source checkout, without downloads."""
import argparse
from pathlib import Path
import os
import subprocess
import sysconfig
import tempfile
import venv


PROBE = '''
from pathlib import Path
import sys
import deep_ancestry
import flan

root = Path(sys.prefix).resolve()
for module in (deep_ancestry, flan):
    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
assert deep_ancestry.__all__ == flan.__all__
assert 'torch' not in sys.modules and 'mlflow' not in sys.modules
from hydra.utils import get_class
assert get_class('deep_ancestry.GlobalArgs') is flan.GlobalArgs
assert Path(sys.modules['flan.glbl'].__file__).resolve().is_relative_to(root)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path)
    wheel = parser.parse_args().wheel.resolve()
    if not wheel.is_file() or wheel.suffix != '.whl':
        parser.error('wheel must name an existing built .whl file')
    dependencies = sorted({sysconfig.get_path('purelib'), sysconfig.get_path('platlib')})
    with tempfile.TemporaryDirectory(prefix='flan-wheel-check-') as temporary:
        root = Path(temporary)
        environment = root / 'env'
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        site = Path(subprocess.check_output(
            [str(python), '-I', '-c', "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True, timeout=30,
        ).strip())
        # Borrow locked runtime dependencies; their editable .pth files are not processed.
        # The probe verifies application modules come from the new installation.
        (site / 'runtime-dependencies.pth').write_text('\n'.join(dependencies) + '\n')
        subprocess.run([str(python), '-I', '-m', 'pip', 'install', '--no-cache-dir', '--no-index',
                        '--no-deps', '--ignore-installed', str(wheel)], cwd=root, check=True, timeout=60)
        subprocess.run([str(python), '-I', '-c', PROBE], cwd=root, check=True, timeout=60)
        console = environment / ('Scripts/flan.exe' if os.name == 'nt' else 'bin/flan')
        subprocess.run([str(console), '--help'],
                       cwd=root, check=True, timeout=30)
        subprocess.run([str(console), 'global', 'prepare', '--check-config', '+output=report'],
                       cwd=root, check=True, timeout=60)
    print('PASS: installed wheel namespace, legacy Hydra target, CLI and report profile')


if __name__ == '__main__':
    main()
