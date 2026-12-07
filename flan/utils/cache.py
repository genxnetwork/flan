from typing import Tuple
from pathlib import Path
from dataclasses import dataclass, field, asdict, is_dataclass
from collections.abc import Mapping, Sequence
import hashlib
import os
import json
import shutil
import tempfile
import uuid
import re
from contextlib import contextmanager
from threading import local


@contextmanager
def atomic_path(destination: Path):
    """Publish one private file after its writer completes successfully."""
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.' + destination.name,
                                     suffix='.part', delete=False) as output:
        temporary = Path(output.name)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def locked_file(path: Path, exclusive: bool = True, blocking: bool = True):
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'r+b') as handle:
        if os.name == 'posix':
            import fcntl
            operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(handle, operation | (0 if blocking else fcntl.LOCK_NB))
        else:
            import msvcrt
            if os.fstat(handle.fileno()).st_size == 0:
                handle.write(b'\0')
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            if os.name == 'posix':
                fcntl.flock(handle, fcntl.LOCK_UN)
            else:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


class PredictionWorkspace:
    """A private workspace with an OS lease released even after process death."""
    def __init__(self, root: Path):
        name = 'prediction-' + uuid.uuid4().hex
        self.path = root / name
        self.lease_path = root / ('.' + name + '.lock')
        self.lease = locked_file(self.lease_path)
        self.lease.__enter__()
        try:
            self.path.mkdir(mode=0o700)
        except BaseException:
            self.lease.__exit__(None, None, None)
            self.lease_path.unlink(missing_ok=True)
            raise

    def close(self):
        removed = False
        try:
            shutil.rmtree(self.path)
            removed = True
        finally:
            self.lease.__exit__(None, None, None)
            if removed:
                self.lease_path.unlink(missing_ok=True)


def validate_num_folds(num_folds: int) -> None:
    if isinstance(num_folds, bool) or not isinstance(num_folds, int) or (num_folds != 1 and num_folds < 3):
        raise ValueError('num_folds must be 1 (80/10/10 split) or at least 3')


PCA_EXTENSIONS = {
    'allele': '.eigenvec.allele',
    'eigenvec': '.eigenvec',
    'counts': '.acount',
    'eigenval': '.eigenval',
    'sscore': '.sscore'
}

# Variant identity and the retained training PCA basis must match across stages.
PREPARATION_VERSION = 2


def preparation_fingerprint(configuration):
    def encode(value):
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return list(value)
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f'Unsupported preparation configuration type: {type(value).__name__}')
    payload = json.dumps(configuration, default=encode, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()

@dataclass
class CacheArgs:
    path: Path = field(default_factory=lambda: Path.home() / '.cache' / 'deep_ancestry')
    num_folds: int = 5

    def __post_init__(self):
        validate_num_folds(self.num_folds)


class FileCache:
    def __init__(self, args: CacheArgs) -> None:
        self.root = Path(args.path).expanduser()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise ValueError('The cache root must not be a symbolic link')
        self._check_root_entries()
        self._operations = local()
        with self.operation(exclusive=False):
            self._reclaim_workspaces()
            if os.name == 'posix':
                if self.root.is_symlink():
                    raise ValueError('The cache root must not be a symbolic link')
                self.root.chmod(0o700)
                # Tighten caches created by older releases, without following symlinks.
                for directory, dirs, files in os.walk(self.root, followlinks=False):
                    for name in dirs + files:
                        if (Path(directory) / name).is_symlink():
                            raise ValueError(f'Symbolic links are not supported in the cache: {Path(directory) / name}')
                    # Active prediction workspaces hold their own OS leases.
                    dirs[:] = [name for name in dirs if not name.startswith('prediction-')]
                    for name in dirs + files:
                        entry = Path(directory) / name
                        try:
                            entry.chmod(0o700 if entry.is_dir() else 0o600)
                        except FileNotFoundError:
                            # A concurrent reader may have just removed its lease.
                            continue
            for subdir in ['ids', 'phenotypes', 'genotypes', 'plots', 'checkpoints']:
                (self.root / subdir).mkdir(mode=0o700, exist_ok=True)
                for fold in range(args.num_folds):
                    (self.root / subdir / f'fold_{fold}').mkdir(mode=0o700, exist_ok=True)

        self.num_folds = args.num_folds
        self.prediction_root = None

    def _check_root_entries(self):
        owned = {'ids', 'phenotypes', 'genotypes', 'plots', 'checkpoints', '.DS_Store',
                 '.operation.lock', '.prepared.json', '.fitted.json', '.federation.json', '.workflow.json',
                 'affymetrix.vcf.gz', 'affymetrix.vcf.gz.tbi', 'affymetrix.vcf.gz.verified.json',
                 'source.panel.tsv', 'source.panel.tsv.verified.json', 'keep.samples'}
        unknown = []
        for entry in self.root.iterdir():
            name = entry.name
            workspace = re.fullmatch(r'prediction-[0-9a-f]{32}|\.prediction-[0-9a-f]{32}\.lock', name)
            temporary = name.endswith('.part') and any(name.startswith('.' + item) for item in owned)
            if name not in owned and not workspace and not temporary:
                unknown.append(name)
        if unknown:
            raise ValueError(f'Cache root contains unrelated entries {sorted(unknown)}; choose a dedicated empty or FLAN cache directory')

    def claim_role(self, role):
        """Keep local/global/federated artifacts from being interpreted as another workflow."""
        if role not in ('global', 'client', 'server'):
            raise ValueError('Unknown cache workflow role')
        path = self.root / '.workflow.json'

        def check():
            if not path.exists():
                return False
            try:
                metadata = json.loads(path.read_text())
            except (OSError, ValueError) as error:
                raise ValueError('Invalid cache workflow metadata; use a fresh cache') from error
            if metadata != {'workflow': role}:
                raise ValueError(f'Cache belongs to another workflow; use its matching CLI mode or a separate {role} cache')
            return True

        with self.operation(exclusive=False):
            if check():
                return
        with self.operation(exclusive=True):
            if not check():
                # Older untyped generations cannot safely identify their class/PCA contracts.
                self.invalidate_prepared()
                with atomic_path(path) as temporary:
                    temporary.write_text(json.dumps({'workflow': role}))
            
    @contextmanager
    def operation(self, exclusive: bool = True, blocking: bool = True):
        depth = getattr(self._operations, 'depth', 0)
        if depth:
            if exclusive and not self._operations.exclusive:
                raise RuntimeError('Cannot upgrade a shared cache operation to a writer')
            self._operations.depth += 1
            try:
                yield
            finally:
                self._operations.depth -= 1
            return
        with locked_file(self.root / '.operation.lock', exclusive, blocking):
            self._operations.depth = 1
            self._operations.exclusive = exclusive
            try:
                yield
            finally:
                self._operations.depth = 0

    def _reclaim_workspaces(self):
        for lease_path in self.root.glob('.prediction-*.lock'):
            if lease_path.is_symlink():
                raise ValueError(f'Symbolic links are not supported in the cache: {lease_path}')
            try:
                with locked_file(lease_path, blocking=False):
                    workspace = self.root / lease_path.name[1:-5]
                    if workspace.is_symlink():
                        raise ValueError(f'Symbolic links are not supported in the cache: {workspace}')
                    if workspace.exists():
                        shutil.rmtree(workspace)
                    lease_path.unlink(missing_ok=True)
            except (BlockingIOError, PermissionError):
                continue

    def invalidate_prepared(self):
        (self.root / '.prepared.json').unlink(missing_ok=True)
        self.invalidate_fitted()

    def invalidate_fitted(self):
        (self.root / '.fitted.json').unlink(missing_ok=True)

    def mark_prepared(self, n_components: int, configuration=None):
        marker = self.root / '.prepared.json'
        metadata = {'num_folds': self.num_folds, 'n_components': n_components,
                    'pipeline_version': PREPARATION_VERSION, 'generation': uuid.uuid4().hex}
        if configuration is not None:
            metadata['configuration_fingerprint'] = preparation_fingerprint(configuration)
        with atomic_path(marker) as temporary:
            temporary.write_text(json.dumps(metadata))

    def require_prepared(self, n_components: int, configuration=None):
        try:
            marker = json.loads((self.root / '.prepared.json').read_text())
        except (OSError, ValueError) as error:
            raise ValueError('Reference cache is not prepared; run flan global prepare successfully before fit/predict') from error
        if marker.get('pipeline_version') != PREPARATION_VERSION:
            raise ValueError('Prepared cache pipeline version is incompatible; run prepare and fit again in this workflow mode')
        if marker.get('num_folds') != self.num_folds or marker.get('n_components') != n_components or not marker.get('generation'):
            raise ValueError('Prepared cache configuration differs; reuse its fold/PC settings or run prepare again')
        if configuration is not None and marker.get('configuration_fingerprint') != preparation_fingerprint(configuration):
            raise ValueError('Partial preparation configuration differs; use matching preparation settings or run full prepare')
        return marker

    def mark_fitted(self, n_components: int):
        prepared = self.require_prepared(n_components)
        with atomic_path(self.root / '.fitted.json') as temporary:
            temporary.write_text(json.dumps({'generation': prepared['generation']}))

    def require_fitted(self, n_components: int):
        prepared = self.require_prepared(n_components)
        try:
            fitted = json.loads((self.root / '.fitted.json').read_text())
        except (OSError, ValueError) as error:
            raise ValueError('Reference model is not fitted; run flan global fit successfully before predict') from error
        if fitted != {'generation': prepared['generation']}:
            raise ValueError('Reference model belongs to another preparation; run flan global fit again')

    def vcf(self) -> Tuple[Path, Path]:
        return self.root / 'affymetrix.vcf.gz', self.root / 'affymetrix.vcf.gz.tbi'
    
    def keep_samples_path(self) -> Path:
        return self.root / 'keep.samples'
            
    def ids_path(self, fold_index: int = None, part: str = None) -> Path:
        if fold_index is None and part is None:
            return self.root / 'genotypes' /  'genotype.psam'
        elif fold_index is None:
            return self.root / 'ids' / f'{part}_ids.tsv'
        else:
            return self.root / 'ids' / f'fold_{fold_index}' / f'{part}_ids.tsv'
        
    def phenotype_path(self, fold_index: int = None, part: str = None) -> Path:
        if fold_index is None and part is None:
            return self.root / 'phenotypes' /  'phenotypes.tsv'
        elif fold_index is None:
            return self.root / 'phenotypes' / f'{part}_phenotypes.tsv'
        else:
            return self.root / 'phenotypes' / f'fold_{fold_index}' / f'{part}_phenotypes.tsv'
        
    def pfile_path(self, fold_index: int = None, part: str = None) -> Path:
        if fold_index is None and part == 'pred' and self.prediction_root is not None:
            return self.prediction_root / 'genotype'
        if fold_index is None and part is None:
            return self.root / 'genotypes' /  'genotype'
        elif fold_index is None:
            return self.root / 'genotypes' / f'{part}_genotype'
        else:
            return self.root / 'genotypes' / f'fold_{fold_index}' / f'{part}_genotype'
        
    def pca_path(self, fold_index: int = None, part: str = None, _type: str = 'allele') -> Path:
        if fold_index is None and part == 'pred' and self.prediction_root is not None:
            return Path(str(self.pfile_path(part='pred')) + PCA_EXTENSIONS[_type])
        if fold_index is None and part is None:
            return self.root / 'genotypes' /  f'genotype{PCA_EXTENSIONS[_type]}' 
        elif fold_index is None:
            return self.root / 'genotypes' / f'{part}_genotype{PCA_EXTENSIONS[_type]}'
        else:
            return self.root / 'genotypes' / f'fold_{fold_index}' / f'{part}_genotype{PCA_EXTENSIONS[_type]}'
        
    def pca_plot_path(self, fold_index: int = None, part: str = None, pc_x: int = 1, pc_y: int = 2) -> Path:
        if fold_index is None and part is None:
            return self.root / 'plots' /  f'pca_pc{pc_x}_pc{pc_y}.html' 
        elif fold_index is None:
            return self.root / 'plots' / f'{part}_pca_pc{pc_x}_pc{pc_y}.html'
        else:
            return self.root / 'plots' / f'fold_{fold_index}' / f'{part}_pca_pc{pc_x}_pc{pc_y}.html'
    
    def target_plot_path(self, fold_index: int = None, part: str = None) -> Path:
        if fold_index is None and part is None:
            return self.root / 'plots' /  f'target.png' 
        elif fold_index is None:
            return self.root / 'plots' / f'{part}_target.png'
        else:
            return self.root / 'plots' / f'fold_{fold_index}' / f'{part}_target.png'
    
    
    def checkpoint_path(self, fold_index: int = None) -> Path:
        if fold_index is not None:
            return self.root / 'checkpoints' / f'fold_{fold_index}' 
        else:
            return self.root / 'checkpoints'
    
    def best_model_path(self, fold_index: int = None) -> Path:
        if fold_index is None:
            return self.root / 'checkpoints' / 'best_model.ckpt'
        else:
            return self.root / 'checkpoints' / f'fold_{fold_index}' / 'best_model.ckpt'
