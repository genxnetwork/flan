from typing import Dict
from dataclasses import dataclass
from pathlib import Path
import pandas

from ..utils.plink import run_plink
from ..utils.cache import FileCache


@dataclass
class QCArgs:
    sample: Dict[str, str]
    variant: Dict[str, str]


class QC:
    def __init__(self, qc_config: Dict) -> None:
        self.qc_config = qc_config

    @staticmethod
    def _deduplicate(prefix):
        variants = pandas.read_table(str(prefix) + '.pvar', comment='#', header=None,
                                     usecols=[2], dtype=str, keep_default_na=False).iloc[:, 0]
        if variants.duplicated().any():
            # IDs must be assigned first: PLINK ignores missing IDs during rm-dup.
            # Only matching records collapse; conflicting records are an error.
            run_plink(args_list=['--pfile', str(prefix), '--make-pgen', '--rm-dup', 'error'],
                      args_dict={'--out': str(prefix)})
    
    def fit_transform(self, cache: FileCache) -> None:
        prefix = str(cache.pfile_path())
        pfile_args = ['--pfile', prefix]
        if not Path(prefix + '.pvar').exists() and Path(prefix + '.pvar.zst').exists():
            pfile_args.append('vzs')
        run_plink(args_list=pfile_args + ['--make-pgen'],
                  args_dict={**{'--out': str(cache.pfile_path()), # Merging dicts here
                                '--set-missing-var-ids': '@:#:$r:$a'},
                             **self.qc_config})
        self._deduplicate(cache.pfile_path())
    
    
    def transform(self, source_path: str, dest_path: str) -> None:
        pfile_args = ['--pfile', str(source_path)]
        if not Path(str(source_path) + '.pvar').exists() and Path(str(source_path) + '.pvar.zst').exists():
            pfile_args.append('vzs')
        run_plink(args_list=['--make-pgen'] + pfile_args,
                  args_dict={**{'--out': str(dest_path),
                                '--set-missing-var-ids': '@:#:$r:$a'},
                             **self.qc_config})
        self._deduplicate(dest_path)
