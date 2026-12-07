"""Copy a local PLINK set and extract supported ancestry metadata."""
from pathlib import Path
import shutil
import hashlib
import pandas

from ..utils.cache import FileCache, atomic_path
from .downloader import SourceArgs, TG_SUPERPOP_DICT


class PgenCopy:
    def __init__(self, args: SourceArgs):
        self.args = args

    def _input_paths(self):
        if not self.args.link:
            raise ValueError('Client preparation requires source.link=/path/to/PLINK_prefix')
        prefix = str(Path(self.args.link).expanduser())
        extensions = ['.pgen', '.psam']
        variant = '.pvar' if Path(prefix + '.pvar').is_file() else '.pvar.zst'
        extensions.append(variant)
        inputs = {extension: Path(prefix + extension) for extension in extensions}
        for source in inputs.values():
            if not source.is_file():
                raise FileNotFoundError(f'Missing client input: {source}')
        return inputs

    def input_fingerprints(self):
        return {extension: self._fingerprint(path) for extension, path in self._input_paths().items()}

    @staticmethod
    def _fingerprint(path):
        digest = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        return digest.hexdigest()

    def fit_transform(self, cache: FileCache, expected_fingerprints=None):
        inputs = self._input_paths()
        expected = self.input_fingerprints() if expected_fingerprints is None else expected_fingerprints
        if set(inputs) != set(expected):
            raise ValueError('Client input files changed after fingerprinting; rerun preparation')
        for extension, source in inputs.items():
            destination = Path(str(cache.pfile_path()) + extension)
            with atomic_path(destination) as temporary:
                shutil.copyfile(source, temporary)
                if self._fingerprint(temporary) != expected[extension]:
                    raise ValueError('Client input contents changed after fingerprinting; rerun preparation')
        other_variant = '.pvar.zst' if '.pvar' in inputs else '.pvar'
        Path(str(cache.pfile_path()) + other_variant).unlink(missing_ok=True)


class PhenotypeExtractor:
    def fit_transform(self, cache: FileCache):
        path = cache.pfile_path().with_suffix('.psam')
        with path.open() as source:
            first = source.readline().rstrip('\n').split('\t')
        header = first[0] in ('#IID', '#FID') or (
            first[0] in ('IID', 'FID') and any(column in first for column in ('ancestry', 'Population', 'pop'))
        )
        if header:
            samples = pandas.read_table(path, dtype=str, keep_default_na=False, na_values=['']).rename(columns={'#IID': 'IID', '#FID': 'FID'})
        else:
            samples = pandas.read_table(path, header=None, dtype=str, keep_default_na=False, na_values=[''],
                                        names=['IID', 'PAT', 'MAT', 'SEX', 'SuperPop', 'Population'])
            # Normalize the legacy headerless form for all subsequent PLINK stages.
            with atomic_path(path) as temporary:
                samples.rename(columns={'IID': '#IID'}).to_csv(temporary, sep='\t', index=False)
        population = next((column for column in ('ancestry', 'Population', 'pop') if column in samples), None)
        if population is None or 'IID' not in samples:
            raise ValueError('Client PSAM requires IID and ancestry/Population/pop columns')
        ids = samples['IID']
        if ids.empty or ids.isna().any() or ids.str.strip().eq('').any() or ids.duplicated().any():
            raise ValueError('Client sample IDs must be present and unique')
        if samples[population].isna().any() or not samples[population].isin(TG_SUPERPOP_DICT).all():
            raise ValueError('Client ancestry labels must be supported 1000 Genomes populations')
        phenotype = samples[['IID', population]].rename(columns={population: 'ancestry'})
        phenotype['in_phase3'] = 1
        with atomic_path(cache.phenotype_path()) as temporary:
            phenotype.to_csv(temporary, sep='\t', index=False)
