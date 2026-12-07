from dataclasses import dataclass
from typing import Optional
import pandas
from urllib.request import urlopen
import logging
from tqdm import tqdm
from pathlib import Path, PureWindowsPath
import shutil
import math
import json
import hashlib
import gzip
import csv
from urllib.parse import urlparse

from ..utils.cache import FileCache, atomic_path
from ..utils.plink import run_plink


@dataclass
class SourceArgs:
    link: Optional[str] = None
    panel: Optional[str] = None
    timeout: float = 30.0
    reference_sha256: Optional[str] = None
    panel_sha256: Optional[str] = None

    def __post_init__(self):
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('source.timeout must be a positive, finite number of seconds')
        for digest in (self.reference_sha256, self.panel_sha256):
            if digest is not None and (len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest.lower())):
                raise ValueError('Expected SHA-256 digests must contain 64 hexadecimal characters')


TG_SUPERPOP_DICT = {'ACB': 'AFR', 'ASW': 'AFR', 'ESN': 'AFR', 'GWD': 'AFR', 'LWK': 'AFR', 'MSL': 'AFR', 'YRI': 'AFR', 
                    'CLM': 'AMR', 'MXL': 'AMR', 'PEL': 'AMR', 'PUR': 'AMR', 
                    'CDX': 'EAS', 'CHB': 'EAS', 'CHS': 'EAS', 'JPT': 'EAS', 'KHV': 'EAS', 
                    'CEU': 'EUR', 'FIN': 'EUR', 'GBR': 'EUR', 'IBS': 'EUR', 'TSI': 'EUR', 
                    'BEB': 'SAS', 'GIH': 'SAS', 'ITU': 'SAS', 'PJL': 'SAS', 'STU': 'SAS'}


class TGDownloader:
    def __init__(self, args: SourceArgs) -> None:
        if bool(args.link) != bool(args.panel):
            raise ValueError('Global reference overrides require both source.link and source.panel')
        self.args = args
        self.affymetrix_link = args.link or "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/hd_genotype_chip/ALL.wgs.nhgri_coriell_affy_6.20140825.genotypes_has_ped.vcf.gz"
        self.panel_link = args.panel or "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/supporting/hd_genotype_chip/affy_samples.20141118.panel"
        
    @staticmethod
    def _digest(path):
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _validate_vcf(path):
        # Reading to EOF verifies the gzip trailer/CRC, including lengthless HTTP transfers.
        with gzip.open(path, 'rt') as source:
            header = None
            variants = 0
            for line in source:
                if line.startswith('#CHROM\t'):
                    header = line.rstrip('\n').split('\t')
                    required = ['#CHROM', 'POS', 'ID', 'REF', 'ALT', 'QUAL', 'FILTER', 'INFO', 'FORMAT']
                    if (header[:9] != required or len(header) < 10 or
                            len(set(header[9:])) != len(header[9:]) or any(not iid.strip() for iid in header[9:])):
                        raise ValueError('Reference VCF requires a valid header and unique genotype sample columns')
                elif not line.startswith('#'):
                    if header is None or len(line.rstrip('\n').split('\t')) != len(header):
                        raise ValueError('Invalid reference VCF record/header')
                    variants += 1
            if not header or variants == 0:
                raise ValueError('Reference VCF must contain a sample header and variants')

    @staticmethod
    def _validate_panel(path):
        with path.open() as source:
            rows = csv.reader(source, delimiter='\t')
            header = next(rows, [])
            if not ({'sample', 'pop'}.issubset(header) or {'IID', 'ancestry'}.issubset(header)):
                raise ValueError('Reference panel must contain sample/pop or IID/ancestry columns')
            required = ('sample', 'pop') if 'sample' in header else ('IID', 'ancestry')
            count = 0
            seen = set()
            for row in rows:
                if not row:
                    continue
                if len(row) != len(header) or any(not row[header.index(column)].strip() for column in required):
                    raise ValueError('Incomplete reference panel row')
                sample_id = row[header.index(required[0])]
                if sample_id in seen:
                    raise ValueError(f'Duplicate sample ID in reference panel: {sample_id}')
                seen.add(sample_id)
                count += 1
            if count == 0:
                raise ValueError('Reference panel must contain samples')

    def _download_file(self, link: str, output_path: Path, expected_sha256=None, validator=None) -> None:
        manifest = output_path.with_name(output_path.name + '.verified.json')
        if output_path.exists() and manifest.exists():
            try:
                known = json.loads(manifest.read_text())
                digest = self._digest(output_path)
                if known == {'source': link, 'sha256': digest} and (expected_sha256 is None or digest == expected_sha256.lower()):
                    if validator is not None:
                        validator(output_path)
                    return
            except (OSError, ValueError, EOFError):
                pass
        with atomic_path(output_path) as temporary:
            with temporary.open('wb') as output:
                if not urlparse(link).scheme or PureWindowsPath(link).drive:
                    with Path(link).expanduser().open('rb') as source:
                        shutil.copyfileobj(source, output)
                else:
                    with urlopen(link, timeout=self.args.timeout) as source:
                        total = source.headers.get('Content-Length')
                        total = int(total) if total is not None else None
                        if total is None and expected_sha256 is None:
                            raise ValueError('A reference response without Content-Length requires an expected SHA-256 digest')
                        with tqdm(total=total, desc='Downloading file', unit='B', unit_scale=True) as pbar:
                            while True:
                                chunk = source.read(1024 * 1024)
                                if not chunk:
                                    break
                                output.write(chunk)
                                pbar.update(len(chunk))
                        if total is not None and output.tell() != total:
                            raise OSError(f'Incomplete download: expected {total} bytes, got {output.tell()}')
            digest = self._digest(temporary)
            if expected_sha256 is not None and digest != expected_sha256.lower():
                raise ValueError('Reference SHA-256 digest does not match the expected value')
            if validator is not None:
                validator(temporary)
        with atomic_path(manifest) as temporary:
            temporary.write_text(json.dumps({'source': link, 'sha256': digest}))
        logging.info(f'Downloaded and verified {link} to {output_path}')

    def _create_keep_samples_file(self, cache: FileCache):
        sf_path = cache.keep_samples_path()
        phenotypes = pandas.read_table(cache.root / 'source.panel.tsv', dtype=str,
                                        keep_default_na=False, na_values=['']).rename(
            columns={'sample': 'IID', 'pop': 'ancestry', 'in phase 3': 'in_phase3'}
        )
        if not {'IID', 'ancestry'}.issubset(phenotypes.columns):
            raise ValueError('The reference panel must contain sample/pop or IID/ancestry columns')
        phenotypes = phenotypes.loc[phenotypes['ancestry'].isin(TG_SUPERPOP_DICT)].copy()
        if phenotypes.empty:
            raise ValueError('The reference panel contains no supported population labels')
        with atomic_path(cache.phenotype_path()) as temporary:
            phenotypes.to_csv(temporary, sep='\t', index=False)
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
        
        self._download_file(self.affymetrix_link, vcf, self.args.reference_sha256, self._validate_vcf)
        self._download_file(self.panel_link, cache.root / 'source.panel.tsv', self.args.panel_sha256, self._validate_panel)
            
        return vcf
    
    def fit_transform(self, cache: FileCache) -> None:
        with cache.operation(exclusive=True):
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
        self._download_file(self.panel_link, cache.root / 'source.panel.tsv', self.args.panel_sha256, self._validate_panel)
        self._create_keep_samples_file(cache)
