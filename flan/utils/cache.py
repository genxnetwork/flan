from typing import Tuple
from pathlib import Path
from dataclasses import dataclass, field
import os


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

@dataclass
class CacheArgs:
    path: Path = field(default_factory=lambda: Path.home() / '.cache' / 'flan')
    num_folds: int = 5

    def __post_init__(self):
        validate_num_folds(self.num_folds)


class FileCache:
    def __init__(self, args: CacheArgs) -> None:
        self.root = Path(args.path).expanduser()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == 'posix':
            if self.root.is_symlink():
                raise ValueError('The cache root must not be a symbolic link')
            self.root.chmod(0o700)
            # Tighten caches created by older releases, without following symlinks.
            for directory, dirs, files in os.walk(self.root, followlinks=False):
                for name in dirs + files:
                    if (Path(directory) / name).is_symlink():
                        raise ValueError(f'Symbolic links are not supported in the cache: {Path(directory) / name}')
                # A simultaneous prediction owns and removes its private workspace.
                dirs[:] = [name for name in dirs if not name.startswith('prediction-')]
                for name in dirs + files:
                    entry = Path(directory) / name
                    entry.chmod(0o700 if entry.is_dir() else 0o600)
        for subdir in ['ids', 'phenotypes', 'genotypes', 'plots', 'checkpoints']:
            (self.root / subdir).mkdir(mode=0o700, exist_ok=True)
            for fold in range(args.num_folds):
                (self.root / subdir / f'fold_{fold}').mkdir(mode=0o700, exist_ok=True)

        self.num_folds = args.num_folds
        self.prediction_root = None
            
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
