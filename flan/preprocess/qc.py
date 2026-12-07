from typing import Dict
from dataclasses import dataclass
from pathlib import Path

from ..utils.plink import run_plink
from ..utils.cache import FileCache


@dataclass
class QCArgs:
    sample: Dict[str, str]
    variant: Dict[str, str]


class QC:
    def __init__(self, qc_config: Dict) -> None:
        self.qc_config = qc_config

    def fit_transform(self, cache: FileCache) -> None:
        prefix = str(cache.pfile_path())
        pfile_args = ['--pfile', prefix]
        if not Path(prefix + '.pvar').exists() and Path(prefix + '.pvar.zst').exists():
            pfile_args.append('vzs')
        run_plink(args_list=pfile_args + ['--make-pgen', '--rm-dup', 'error'],
                  args_dict={**{'--out': str(cache.pfile_path()), # Merging dicts here
                                '--set-missing-var-ids': '@:#:$r:$a'},
                             **self.qc_config})
    
    
    def transform(self, source_path: str, dest_path: str) -> None:
        pfile_args = ['--pfile', str(source_path)]
        if not Path(str(source_path) + '.pvar').exists() and Path(str(source_path) + '.pvar.zst').exists():
            pfile_args.append('vzs')
        run_plink(args_list=['--make-pgen', '--rm-dup', 'error'] + pfile_args,
                  args_dict={**{'--out': str(dest_path),
                                '--set-missing-var-ids': '@:#:$r:$a'},
                             **self.qc_config})
