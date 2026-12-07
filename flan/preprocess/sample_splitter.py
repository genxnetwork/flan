from dataclasses import dataclass
from itertools import product
import pandas
import numpy
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from ..utils.cache import FileCache, validate_num_folds
from ..utils.plink import run_plink


@dataclass
class SplitArgs:
    num_folds: int = 5

    def __post_init__(self):
        validate_num_folds(self.num_folds)


class FoldSplitter:
    def __init__(self, args: SplitArgs) -> None:
        self.args = args
        
    def _split_ids(self,
                   cache: FileCache,
                   y: pandas.Series = None, 
                   random_state: int = 34) -> None:
        """
        Splits sample ids from ids_path into K-fold cv. At each fold, 1/Kth goes to test data, 1/Kth (randomly) to val
        and the rest to train. If self.args.num_folds is 1, then 80% of the data goes to train, 10% to val and 10% to test.

        Args:
            cache: FileCache object
            y: y can be passed to trigger StratifiedKFold instead of KFold
            random_state (int): Fixed random_state for train_test_split sklearn function
        """
        ids = pandas.read_table(cache.ids_path(), dtype={'#IID': str, 'IID': str, '#FID': str, 'FID': str},
                                keep_default_na=False, na_values=['']).rename(
            columns={'#IID': 'IID', '#FID': 'FID'}).filter(['FID', 'IID'])
        if y is not None:
            y = y.reindex(pandas.Index(ids['IID']))
        counts = None if y is None else y.value_counts().to_dict()
        try:
            if y is not None:
                if y.isna().any():
                    raise ValueError('the panel has missing labels for prepared sample IDs')
                if min(counts.values(), default=0) < max(3, self.args.num_folds):
                    raise ValueError('each population needs samples in training, validation and test partitions')
            partitions = self._partition_indices(len(ids), y, random_state)
            if y is not None:
                expected = set(y)
                if any(set(y.iloc[indices]) != expected for fold in partitions for indices in fold):
                    raise ValueError('a partition would omit a population')
        except ValueError as error:
            raise ValueError(
                f'Cannot split reference samples with num_folds={self.args.num_folds}; '
                f'population counts={counts}: {error}. '
                'Provide more samples per population or choose a compatible fold count.'
            ) from error

        # Validate all folds before writing any split files.
        for fold_index, fold in enumerate(partitions):
            for indices, part in zip(fold, ['train', 'val', 'test']):
                ids.iloc[indices].to_csv(cache.ids_path(fold_index, part), sep='\t', index=False)

    def _partition_indices(self, size, y, random_state):
        indices = numpy.arange(size)
        if self.args.num_folds == 1:
            train, remainder = train_test_split(
                indices, train_size=0.8, random_state=random_state, stratify=y,
            )
            val, test = train_test_split(
                remainder, train_size=0.5, random_state=random_state,
                stratify=None if y is None else y.iloc[remainder],
            )
            return [(train, val, test)]

        if y is None:
            folds = KFold(n_splits=self.args.num_folds, shuffle=True, random_state=random_state).split(indices)
        else:
            folds = StratifiedKFold(n_splits=self.args.num_folds, shuffle=True, random_state=random_state).split(indices, y)
        partitions = []
        for train_val, test in folds:
            train, val = train_test_split(
                train_val, train_size=(self.args.num_folds - 2) / (self.args.num_folds - 1),
                random_state=random_state, stratify=None if y is None else y.iloc[train_val],
            )
            partitions.append((train, val, test))
        return partitions

    def _split_genotypes(self, cache: FileCache) -> None:
        for fold_index, part in product(range(cache.num_folds), ['train', 'val', 'test']):
            run_plink(
                args_dict={
                    '--pfile': str(cache.pfile_path()),
                    '--keep': str(cache.ids_path(fold_index, part)),
                    '--out':  str(cache.pfile_path(fold_index, part))
                },
                args_list=['--make-pgen']
            )
    
    def _split_phenotypes(self, cache: FileCache) -> None:
        phenotype = pandas.read_table(cache.phenotype_path(), dtype={'IID': str}, keep_default_na=False, na_values=[''])
        for fold_index, part in product(range(cache.num_folds), ['train', 'val', 'test']):
            
            ids = pandas.read_table(cache.ids_path(fold_index, part), dtype={'IID': str, 'FID': str},
                                     keep_default_na=False, na_values=[''])
            fold_phenotype = phenotype.merge(ids, how='inner', on='IID')[['IID', 'ancestry']]
            fold_phenotype.to_csv(
                cache.phenotype_path(fold_index, part),
                sep='\t', index=False
            )
    
    def fit_transform(self, cache: FileCache) -> None:
        
        phenotype = pandas.read_table(cache.phenotype_path(), dtype={'IID': str},
                                      keep_default_na=False, na_values=['']).set_index('IID')['ancestry']
        self._split_ids(cache, y=phenotype)
        self._split_genotypes(cache)
        self._split_phenotypes(cache)
