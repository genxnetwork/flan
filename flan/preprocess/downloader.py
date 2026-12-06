from dataclasses import dataclass
from typing import Optional
import pandas
from urllib.request import urlopen
import logging
from tqdm import tqdm
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
import math
from urllib.parse import urlparse

from ..utils.cache import FileCache
from ..utils.plink import run_plink


@dataclass
class SourceArgs:
    link: Optional[str] = None
    panel: Optional[str] = None
    timeout: float = 30.0

    def __post_init__(self):
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('source.timeout must be a positive, finite number of seconds')


TG_SUPERPOP_DICT = {'ACB': 'AFR', 'ASW': 'AFR', 'ESN': 'AFR', 'GWD': 'AFR', 'LWK': 'AFR', 'MSL': 'AFR', 'YRI': 'AFR', 
                    'CLM': 'AMR', 'MXL': 'AMR', 'PEL': 'AMR', 'PUR': 'AMR', 
                    'CDX': 'EAS', 'CHB': 'EAS', 'CHS': 'EAS', 'JPT': 'EAS', 'KHV': 'EAS', 
                    'CEU': 'EUR', 'FIN': 'EUR', 'GBR': 'EUR', 'IBS': 'EUR', 'TSI': 'EUR', 
                    'BEB': 'SAS', 'GIH': 'SAS', 'ITU': 'SAS', 'PJL': 'SAS', 'STU': 'SAS'}


class TGDownloader:
    def __init__(self, args: SourceArgs) -> None:
        self.args = args
        self.affymetrix_link = args.link or "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/hd_genotype_chip/ALL.wgs.nhgri_coriell_affy_6.20140825.genotypes_has_ped.vcf.gz"
        self.panel_link = args.panel or "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/hd_genotype_chip/affy_samples.20141118.panel"
        
    def _download_file(self, link: str, output_path: Path) -> None:
        if output_path.exists():
            logging.info(f'File {output_path} already exists')
            return
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix='.' + output_path.name,
                                             suffix='.part', delete=False) as output:
                temporary_path = Path(output.name)
                if not urlparse(link).scheme or PureWindowsPath(link).drive:
                    with Path(link).expanduser().open('rb') as source:
                        shutil.copyfileobj(source, output)
                else:
                    with urlopen(link, timeout=self.args.timeout) as source:
                        total = source.headers.get('Content-Length')
                        total = int(total) if total is not None else None
                        with tqdm(total=total, desc='Downloading file', unit='B', unit_scale=True) as pbar:
                            while True:
                                chunk = source.read(1024 * 1024)
                                if not chunk:
                                    break
                                output.write(chunk)
                                pbar.update(len(chunk))
                        if total is not None and output.tell() != total:
                            raise OSError(f'Incomplete download: expected {total} bytes, got {output.tell()}')
            temporary_path.replace(output_path)
            logging.info(f'Downloaded {link} to {output_path}')
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    
    def _create_keep_samples_file(self, cache: FileCache):
        sf_path = cache.keep_samples_path()
        phenotypes = pandas.read_table(cache.phenotype_path(), dtype=str).rename(
            columns={'sample': 'IID', 'pop': 'ancestry', 'in phase 3': 'in_phase3'}
        )
        if not {'IID', 'ancestry'}.issubset(phenotypes.columns):
            raise ValueError('The reference panel must contain sample/pop or IID/ancestry columns')
        phenotypes = phenotypes.loc[phenotypes['ancestry'].isin(TG_SUPERPOP_DICT)].copy()
        if phenotypes.empty:
            raise ValueError('The reference panel contains no supported population labels')
        phenotypes.to_csv(cache.phenotype_path(), sep='\t', index=False)
        phenotypes[['IID']].rename(columns={'IID': '#IID'}).to_csv(sf_path, sep='\t', index=False)
        
    def _convert_to_pfile(self, cache: FileCache):
        run_plink(
            args_list = ['--make-pgen'],
            args_dict = {
                '--vcf': str(cache.vcf()[0]),
                '--keep': str(cache.keep_samples_path()),
                '--out': str(cache.pfile_path())
            }
        )
    
    def _download(self, cache: FileCache) -> None:
        vcf, tbi = cache.vcf()
        
        self._download_file(self.affymetrix_link, vcf)
        self._download_file(self.panel_link, cache.phenotype_path())
            
        return vcf
    
    def fit_transform(self, cache: FileCache) -> None:
        self._download(cache)
        self._create_keep_samples_file(cache)
        self._convert_to_pfile(cache)


class TGPanelDownloader(TGDownloader):
    def __init__(self, args: SourceArgs):
        self.args = args
        self.panel_link = "http://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/hd_genotype_chip/affy_samples.20141118.panel"

    def _update_psam(self, cache: FileCache) -> None:
        psam = pandas.read_table(cache.pfile_path() + '.psam')
        panel = pandas.read_table(cache.phenotype_path())
        
        psam.loc[:, 'ancestry'] = panel['pop'].map(TG_SUPERPOP_DICT)
        
    
    def fit_transform(self, cache: FileCache) -> None:
        self._download_file(self.panel_link, cache.phenotype_path())
        self._create_keep_samples_file(cache)
