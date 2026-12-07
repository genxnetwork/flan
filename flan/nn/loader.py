from dataclasses import dataclass
from typing import Tuple, Any
import numpy
import logging
import pandas 

from ..utils.cache import FileCache


@dataclass
class X:
    train: numpy.ndarray
    val: numpy.ndarray
    test: numpy.ndarray

@dataclass
class Y:
    train: numpy.ndarray
    val: numpy.ndarray
    test: numpy.ndarray

    def astype(self, new_type):
        new_y = Y(
            train=self.train.astype(new_type),
            val=self.val.astype(new_type),
            test=self.test.astype(new_type)
        )
        return new_y


def _read_sample_table(path):
    # Preserve raw IID tokens while keeping numeric/NA parsing for labels and PCs.
    data = pandas.read_table(path, converters={'IID': str, '#IID': str}).rename(columns={'#IID': 'IID'})
    if 'IID' not in data:
        raise ValueError(f'Sample table requires an IID column: {path}')
    ids = data['IID']
    if ids.empty or ids.isna().any() or ids.str.strip().eq('').any() or ids.duplicated().any():
        raise ValueError(f'Sample IIDs must be nonempty and unique: {path}')
    return data.set_index('IID')


def _phenotype_values(phenotype_path, keep_iids=None):
    data = _read_sample_table(phenotype_path)
    if keep_iids is not None:
        requested = pandas.Index(keep_iids)
        if requested.empty or requested.hasnans:
            raise ValueError('Requested phenotype IIDs must be nonempty and unique')
        requested = requested.astype(str)
        if requested.has_duplicates or (requested.str.strip() == '').any():
            raise ValueError('Requested phenotype IIDs must be nonempty and unique')
        if not requested.isin(data.index).all():
            raise ValueError(f'Requested IIDs are missing from the phenotype table: {phenotype_path}')
        data = data.reindex(requested)
    if data.shape[1] == 0:
        raise ValueError(f'Phenotype table requires a label column: {phenotype_path}')
    data = data.iloc[:, -1].values
    if pandas.isna(data).any():
        raise ValueError(f'Missing phenotype labels: {phenotype_path}')
    return data


def load_phenotype(phenotype_path: str, out_type = numpy.float32, encode = False, classes=None, keep_iids=None) -> numpy.ndarray:
    """Read labels, optionally selecting an exact IID subset/order and a shared vocabulary."""
    data = _phenotype_values(phenotype_path, keep_iids)
    if encode:
        classes = numpy.unique(data) if classes is None else classes
        lookup = {label: index for index, label in enumerate(classes)}
        unknown = set(data) - set(lookup)
        if unknown:
            raise ValueError(f'Labels absent from the training fold: {sorted(unknown)}')
        data = numpy.asarray([lookup[label] for label in data])
    return data.astype(out_type)


def load_plink_pcs(path, order_as_in_file=None):
    """ Loads PLINK's eigenvector matrix (e.g. to be used as X for TG). If @order_as_in_file is not None,
     reorder rows of the matrix to match (IID-wise) rows of the file """
    df = _read_sample_table(path).filter(regex=r'^PC\d+_AVG$')
    if df.shape[1] == 0 or not numpy.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError(f'PCA scores must contain finite PC columns: {path}')

    if order_as_in_file is not None:
        y = _read_sample_table(order_as_in_file)
        missing = y.index.difference(df.index)
        unexpected = df.index.difference(y.index)
        if len(missing) or len(unexpected):
            raise ValueError(f'PCA/phenotype IID mismatch: {len(missing)} missing score IDs, '
                             f'{len(unexpected)} unexpected score IDs in {path}')
        df = df.reindex(y.index)

    return df


class LocalDataLoader:
    def __init__(self) -> None:
        self.logger = logging.getLogger()

    def _load_phenotype(self, path: str, classes=None) -> numpy.ndarray:
        phenotype = load_phenotype(path, out_type=numpy.int64, encode=True, classes=classes)
        print(f'Phenotype dtype is {phenotype.dtype}')
        if numpy.isnan(phenotype).sum() > 0:
            raise ValueError(f'There are {numpy.isnan(phenotype).sum()} nan values in phenotype from {path}')
        else:
            return phenotype

    def load(self, cache: FileCache, fold: int, classes=None) -> Tuple[X, Y]:

        classes = numpy.unique(_phenotype_values(cache.phenotype_path(fold, 'train'))) if classes is None else classes
        y_train = self._load_phenotype(cache.phenotype_path(fold, 'train'), classes)
        y_val = self._load_phenotype(cache.phenotype_path(fold, 'val'), classes)
        y_test = self._load_phenotype(cache.phenotype_path(fold, 'test'), classes)
        y = Y(y_train, y_val, y_test)
        
        x = self._load_pcs(cache, fold)
        return x, y

    def _load_pcs(self, cache: FileCache, fold: int) -> X:
        X_train = load_plink_pcs(path=cache.pca_path(fold, 'train', 'sscore'), 
                                 order_as_in_file=cache.phenotype_path(fold, 'train')).values.astype(numpy.float32)
        X_val = load_plink_pcs(path=cache.pca_path(fold, 'val', 'sscore'), 
                               order_as_in_file=cache.phenotype_path(fold, 'val')).values.astype(numpy.float32)
        X_test = load_plink_pcs(path=cache.pca_path(fold, 'test', 'sscore'), 
                                order_as_in_file=cache.phenotype_path(fold, 'test')).values.astype(numpy.float32)
        return X(X_train, X_val, X_test)

    def load_for_prediction(self, cache: FileCache) -> Tuple[numpy.ndarray, numpy.ndarray]:
        X_pred = load_plink_pcs(path=cache.pca_path(None, 'pred', 'sscore')).values.astype(numpy.float32)
        # TODO: if fold 0 train dataset does not contain all possible target values, then we are in trouble
        data = pandas.read_table(cache.phenotype_path(0, 'train'))
        data = data.iloc[:, -1].values
        unique, _ = numpy.unique(data, return_inverse=True)
        return X_pred, unique
