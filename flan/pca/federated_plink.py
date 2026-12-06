import os
from dataclasses import dataclass
from pathlib import Path
import gc
from typing import Callable, Dict, List, Optional, Tuple, Union
from flwr.common import FitRes, MetricsAggregationFn, NDArrays, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy

import numpy 
import pandas
import scipy.sparse.linalg as linalg
from flwr.server.strategy import FedAvg
from flwr.server import start_server, ServerConfig
from flwr.client import NumPyClient
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    parameters_to_ndarrays,
    ndarrays_to_parameters
)

from ..utils.plink import run_plink
from ..utils.cache import FileCache, CacheArgs
from ..fl_engine.utils import ClientArgs, ServerArgs, NodeArgs, run_node


from dataclasses import replace
from ..utils.cache import atomic_path
from ..fl_engine.strategy import AllClientsStrategy, start_server


def _metadata(frame):
    return frame[['#CHROM', 'ID', 'REF', 'ALT']].astype(str).to_numpy(dtype=str)


def _counts_frame(metadata, alternate, observed):
    if metadata.ndim != 2 or metadata.shape[1] != 4 or len(set(metadata[:, 1])) != len(metadata):
        raise ValueError('Frequency metadata requires unique variant IDs and matching alleles')
    alternate, observed = numpy.asarray(alternate, dtype=float), numpy.asarray(observed, dtype=float)
    if alternate.shape != (len(metadata),) or observed.shape != alternate.shape:
        raise ValueError('Allele count shapes differ from variant metadata')
    if not numpy.isfinite(alternate).all() or not numpy.isfinite(observed).all():
        raise ValueError('Allele counts must be finite')
    if numpy.any(observed <= 0) or numpy.any(alternate < 0) or numpy.any(alternate > observed):
        raise ValueError('Invalid alternate/observed allele counts')
    frame = pandas.DataFrame(metadata, columns=['#CHROM', 'ID', 'REF', 'ALT'])
    frame['ALT_CTS'], frame['OBS_CT'] = alternate, observed
    return frame


def _write_table(frame, path):
    with atomic_path(Path(path)) as temporary:
        frame.to_csv(temporary, sep='\t', index=False, float_format='%.17g')


def _write_weights(metadata, vectors, path):
    frame = pandas.DataFrame(metadata, columns=['#CHROM', 'ID', 'REF', 'ALT'])
    frame['A1'] = frame['ALT']
    for index, component in enumerate(vectors):
        frame[f'PC{index + 1}'] = component
    _write_table(frame, path)


def _read_counts(path):
    return pandas.read_table(path, dtype={key: str for key in ['#CHROM', 'ID', 'REF', 'ALT']})


class AlleleFreqStrategy(AllClientsStrategy):
    def __init__(self, freq_path, **kwargs):
        super().__init__(stage='allele-frequencies', **kwargs)
        self.freq_path = Path(freq_path)

    def aggregate_fit(self, server_round, results, failures):
        self.require_results(results, failures)
        payloads = [parameters_to_ndarrays(result.parameters) for _, result in results]
        if any(len(payload) != 3 for payload in payloads):
            raise ValueError('Frequency clients must return counts and variant/allele metadata')
        metadata = payloads[0][2]
        for alternate, observed, other_metadata in payloads:
            _counts_frame(other_metadata, alternate, observed)
            if not numpy.array_equal(metadata, other_metadata):
                raise ValueError('Variant IDs/alleles differ; harmonize references before federated preparation')
        alternate = numpy.sum([payload[0] for payload in payloads], axis=0)
        observed = numpy.sum([payload[1] for payload in payloads], axis=0)
        _write_table(_counts_frame(metadata, alternate, observed), self.freq_path)
        self.completed_fit_round = server_round
        return ndarrays_to_parameters([alternate, observed, metadata]), {}


class AlleleFreqClient(NumPyClient):
    def __init__(self, pfile, aggregate_freq_file):
        self.pfile = str(pfile)
        self.local_freq_file = Path(self.pfile + '.acount')
        self.aggregate_freq_file = Path(aggregate_freq_file)
        self.completed = False
        self._flan_started = False

    def fit(self, parameters, config):
        if config.get('stage') != 'allele-frequencies':
            raise ValueError('Wrong federated stage; check the frequency endpoint')
        self._flan_started = True
        run_plink(args_list=['--pfile', self.pfile, '--freq', 'counts', '--out', self.pfile])
        frame = _read_counts(self.local_freq_file).sort_values('ID')
        self.metadata = _metadata(frame)
        alternate, observed = frame['ALT_CTS'].to_numpy(dtype=float), frame['OBS_CT'].to_numpy(dtype=float)
        _counts_frame(self.metadata, alternate, observed)
        return [alternate, observed, self.metadata], len(frame), {}

    def evaluate(self, parameters, config):
        alternate, observed, metadata = parameters
        if not numpy.array_equal(metadata, self.metadata):
            raise ValueError('Aggregated frequency metadata differs from the local reference')
        _write_table(_counts_frame(metadata, alternate, observed), self.aggregate_freq_file)
        self.completed = True
        return 0.0, len(metadata), {}


class FedPCAStrategy(AllClientsStrategy):
    def __init__(self, method, *, n_components=10, metadata=None, output_path=None, **kwargs):
        super().__init__(stage='pca', **kwargs)
        if method not in ('pstack', 'pcov'):
            raise ValueError('Federated PCA method must be pstack or pcov')
        self.method, self.n_components = method, n_components
        self.metadata, self.output_path = metadata, output_path

    def aggregate_fit(self, server_round, results, failures):
        self.require_results(results, failures)
        components = []
        for _, result in results:
            payload = parameters_to_ndarrays(result.parameters)
            if result.metrics.get('method') != self.method or len(payload) != 2:
                raise ValueError('Federated PCA method or payload differs between participants')
            matrix, metadata = payload
            if self.metadata is None:
                self.metadata = metadata
            if not numpy.array_equal(metadata, self.metadata):
                raise ValueError('Federated PCA requires identical variant/allele ordering')
            if matrix.ndim != 2 or matrix.shape[1] != len(metadata) or not numpy.isfinite(matrix).all():
                raise ValueError('Invalid local PCA component matrix')
            if self.method == 'pcov' and matrix.shape[0] != len(metadata):
                raise ValueError('P-COV requires a square covariance matrix')
            components.append(matrix)
        combined = numpy.concatenate(components, axis=0) if self.method == 'pstack' else numpy.sum(components, axis=0)
        if not 1 <= self.n_components <= min(combined.shape):
            raise ValueError('PCA component count exceeds the prepared reference rank/dimensions')
        if self.method == 'pcov':
            eigenvalues, eigenvectors = numpy.linalg.eigh(combined)
            values, vectors = eigenvalues[-self.n_components:][::-1], eigenvectors[:, -self.n_components:][:, ::-1].T
        elif self.n_components == min(combined.shape):
            _, singular, vectors = numpy.linalg.svd(combined, full_matrices=False)
            values, vectors = singular[:self.n_components], vectors[:self.n_components]
        else:
            _, values, vectors = linalg.svds(combined, k=self.n_components, random_state=34)
            order = numpy.argsort(values)[::-1]
            values, vectors = values[order], vectors[order]
        if not numpy.isfinite(vectors).all() or numpy.any(values <= 0):
            raise ValueError('Reference lacks enough finite, independent PCA components')
        for component in vectors:
            if component[numpy.argmax(numpy.abs(component))] < 0:
                component *= -1
        if self.output_path is not None:
            _write_weights(self.metadata, vectors, self.output_path)
        self.completed_fit_round = server_round
        return ndarrays_to_parameters([vectors, self.metadata]), {}


class FedPCAServer:
    def __init__(self, args: ServerArgs):
        self.args = args
        if args.port >= 65535:
            raise ValueError('PCA frequency port requires an available next port for PCA')

    def fit_transform(self, cache: FileCache):
        options = dict(self.args.strategy_args or {})
        components = options.pop('n_components', 10)
        common = {'min_clients': self.args.min_clients, 'timeout': self.args.timeout}
        frequency_path = cache.pca_path(0, 'train', 'counts')
        frequency = AlleleFreqStrategy(frequency_path, **common)
        start_server(server_address=self.args.listen_address(), strategy=frequency, timeout=self.args.timeout)
        # A distinct port prevents a fast client from joining the previous phase.
        metadata = _metadata(_read_counts(frequency_path))
        strategy = FedPCAStrategy(self.args.strategy, n_components=components, metadata=metadata,
                                  output_path=cache.pca_path(0, 'train', 'allele'), **common)
        address = replace(self.args, port=self.args.port + 1).listen_address()
        start_server(server_address=address, strategy=strategy, timeout=self.args.timeout)


@dataclass
class FedPCAClientArgs:
    method: str
    n_components: int = 10
    port: int = 7502

    def __post_init__(self):
        if self.method not in ('pstack', 'pcov'):
            raise ValueError('Federated PCA method must be pstack or pcov')
        if isinstance(self.n_components, bool) or not isinstance(self.n_components, int) or self.n_components < 1:
            raise ValueError('PCA n_components must be a positive integer')
        if not 1 <= self.port < 65535:
            raise ValueError('PCA frequency port must leave room for the next PCA port')


class FedPCAClient(NumPyClient):
    def __init__(self, method, cache, n_components=10):
        self.method, self.cache, self.n_components = method, cache, n_components
        self.completed = False
        self._flan_started = False

    def fit(self, parameters, config):
        if config.get('stage') != 'pca':
            raise ValueError('Wrong federated stage; check the PCA endpoint')
        self._flan_started = True
        self.run_client_pca()
        matrix, metadata = self.load_pstack_component()
        if self.method == 'pcov':
            matrix = matrix.T @ matrix
        return [matrix, metadata], self.sample_count, {'method': self.method}

    def evaluate(self, parameters, config):
        vectors, metadata = parameters
        expected = _metadata(_read_counts(self.cache.pca_path(0, 'train', 'counts')))
        if vectors.shape != (self.n_components, len(expected)) or not numpy.array_equal(metadata, expected):
            raise ValueError('Aggregated PCA coordinates differ from the configured reference')
        _write_weights(metadata, vectors, self.cache.pca_path(0, 'train', 'allele'))
        from .local_plink import PCA, PCAArgs
        # The same scorer is used by global and federated reference/prediction paths.
        PCA(PCAArgs(self.n_components)).transform(self.cache)
        self.completed = True
        return 0.0, self.sample_count, {}

    def run_client_pca(self):
        prefix = self.cache.pfile_path(0, 'train')
        self.sample_count = len(pandas.read_table(str(prefix) + '.psam'))
        variants = len(_read_counts(self.cache.pca_path(0, 'train', 'counts')))
        count = min(self.sample_count - 1, variants - 1)
        if count < 1:
            raise ValueError('Federated PCA requires at least two training samples and variants')
        run_plink(args_list=['--pfile', str(prefix), '--read-freq', str(self.cache.pca_path(0, 'train', 'counts')),
                             '--pca', 'allele-wts', str(count), '--write-snplist', '--out', str(prefix)])

    def load_pstack_component(self):
        frequency = _read_counts(self.cache.pca_path(0, 'train', 'counts'))
        metadata = _metadata(frequency)
        allele = pandas.read_table(self.cache.pca_path(0, 'train', 'allele'), dtype={'ID': str, 'A1': str, 'ALT': str})
        # PLINK allele-wts includes both REF and ALT rows for a biallelic site.
        # One shared ALT-coded row per variant defines the matrix coordinates.
        allele = allele.loc[allele['A1'] == allele['ALT']].set_index('ID')
        if allele.index.duplicated().any():
            raise ValueError('Local PCA has duplicate ALT-allele weight rows')
        allele = allele.reindex(metadata[:, 1])
        columns = [column for column in allele if column.startswith('PC')]
        weights = allele[columns].to_numpy(dtype=float)
        norms = numpy.linalg.norm(weights, axis=0)
        values = pandas.read_table(self.cache.pca_path(0, 'train', 'eigenval'), header=None).iloc[:, 0].to_numpy()
        if not numpy.isfinite(weights).all() or numpy.any(norms <= 0) or numpy.any(values < 0):
            raise ValueError('Local PCA contains missing/degenerate components')
        return (weights / norms * numpy.sqrt(values)).T, metadata

    def load_pcov_component(self):
        matrix, _ = self.load_pstack_component()
        return matrix.T @ matrix


class FedPCANode:
    def __init__(self, args: FedPCAClientArgs, node_args: NodeArgs):
        self.args, self.node_args = args, node_args

    def fit_transform(self, cache: FileCache):
        frequency_args = replace(self.node_args, client=replace(self.node_args.client, port=self.args.port))
        run_node(frequency_args, AlleleFreqClient(cache.pfile_path(0, 'train'), cache.pca_path(0, 'train', 'counts')))
        pca_args = replace(self.node_args, client=replace(self.node_args.client, port=self.args.port + 1))
        run_node(pca_args, FedPCAClient(self.args.method, cache, self.args.n_components))


class FederatedPCASim:
    """
    Strategy:
    ---------

    1. Each node has serveral fold subsets: train, test, validation.
    2. Federated PCA is computed using only train subset of each node.
    3. Result projection is applied to all three subsets: train, test, validation.
    """

    # Results of federated PCA aggegation are stored for the <node identifier = ALL> on the filesystem
    ALL = 'ALL'

    def __init__(
        self,
        node_cache: FileCache,
        n_components=10,
        method='P-STACK',
        folds_num=5,
    ):
        """
        Two methods are available: P-COV and P-STACK. Both of them provide the same results but for the case
        when number of features >> number of samples, P-STACK's approach is more memory-efficient..
        """

        self.n_components = n_components
        self.method = method
        self.folds_num = folds_num

    def compute_allele_frequencies(self):
        """
        Compute centralized allele frequencies by joining plink *.acount files
        obtained separately for each node.
        """

        for node in self.nodes:
            for fold in range(self.folds_number):
                pfile = os.path.join(self.source_folder, node, self.train_foldname_template % fold)
                output = os.path.join(self.result_folder, node, self.train_foldname_template % fold)

                run_plink(args_list=[
                    '--pfile', pfile,
                    '--extract', self.variant_ids_file,
                    '--freq', 'counts',
                    '--out', output
                ])

        # Join allele frequency files for each fold
        for fold in range(self.folds_number):
            acount_data_list = []
            for node in self.nodes:
                acount_file = os.path.join(
                    self.result_folder, node, self.train_foldname_template % fold + '.acount'
                )

                acount_data_list.append(pd.read_csv(acount_file, sep='\t', header=0))

            result = acount_data_list[0]
            for acount_data in acount_data_list[1:]:
                # IDs consistency check before merge
                if not np.all(result['ID'] == acount_data['ID']):
                    raise ValueError('Variant IDs are not consistent between *.acount plink files')

                result['ALT_CTS'] += acount_data['ALT_CTS']
                result['OBS_CT'] += acount_data['OBS_CT']

            output_file = os.path.join(
                self.result_folder, self.ALL, self.train_foldname_template % fold + '.acount'
            )

            result.to_csv(output_file, sep='\t', index=False, header=True)

    def run(self):
        self.compute_allele_frequencies()

        for fold in range(self.folds_number):
            for node in self.nodes:
                self.run_client_pca(node, fold)

            # Aggregate client results
            self.run_server_aggregation(fold)

            for node in self.nodes + ['ALL']:
                self.run_client_projection(node, fold)

    def run_client_pca(self, node, fold):
        """
        Performs local PCA with plink
        """

        client_pfile = os.path.join(self.source_folder, node, self.train_foldname_template % fold)
        output_pca_file = os.path.join(self.result_folder, node, self.train_foldname_template % fold)
        allele_frequencies_file = os.path.join(
            self.result_folder, self.ALL, self.train_foldname_template % fold + '.acount'
        )

        n_samples = len(pd.read_csv(client_pfile + '.psam', sep='\t', header=0))
        run_plink(args_list=[
            '--pfile', client_pfile,
            '--extract', self.variant_ids_file,
            '--read-freq', allele_frequencies_file,
            '--pca', 'allele-wts', str(n_samples - 1),
            '--out', output_pca_file,
        ])

    def run_server_aggregation(self, fold):
        if self.method == 'P-STACK':
            aggregate, ids = self.load_pstack_component(self.nodes[0], fold)
            for node in self.nodes[1:]:
                component, other_ids = self.load_pstack_component(node, fold)

                # IDs consistency check before merge
                if not np.all(ids == other_ids):
                    raise ValueError('Variant IDs are not consistent between *.eigenvec.allele plink files')

                aggregate = np.concatenate([aggregate, component], axis=0)

        elif self.method == 'P-COV':
            aggregate = self.load_pcov_component(self.nodes[0], fold)
            for node in self.nodes[1:]:
                component = self.load_pcov_component(node, fold)
                aggregate = aggregate + component

        del component
        gc.collect()

        _, _, evectors = linalg.svds(aggregate, k=self.n_components)

        del aggregate
        gc.collect()

        # Flip eigenvectors since 'linalg.svds' returns them in a reversed order
        evectors = np.flip(evectors, axis=0)

        self.create_plink_eigenvec_allele_file(fold, evectors)

    def load_pstack_component(self, node, fold):
        evectors, evalues, ids = self.read_pca_results(node, fold)
        evalues_matrix = np.zeros((len(evalues), len(evalues)))
        np.fill_diagonal(evalues_matrix, evalues)

        return np.dot(np.sqrt(evalues_matrix), evectors.T), ids

    def load_pcov_component(self, node, fold):
        evectors, evalues, _ = self.read_pca_results(node, fold)
        evalues_matrix = np.zeros((len(evalues), len(evalues)))
        np.fill_diagonal(evalues_matrix, evalues)

        return np.dot(np.dot(evectors, evalues_matrix), evectors.T)

    def read_pca_results(self, node, fold):
        """
        Read plink results into NumPy arrays.
        """

        evalues_file = os.path.join(
            self.result_folder, node, self.train_foldname_template % fold + '.eigenval'
        )

        evectors_file = os.path.join(
            self.result_folder, node, self.train_foldname_template % fold + '.eigenvec.allele'
        )

        evalues = pd.read_csv(evalues_file, sep='\t', header=None)
        evectors = pd.read_csv(evectors_file, sep='\t', header=0)

        return evectors[evectors.columns[5:]].to_numpy(), evalues[0].to_numpy(), evectors['ID'].to_numpy()

    def create_plink_eigenvec_allele_file(self, fold, evectors):
        # Take the first 5 columns from one of the nodes to mimic combined plink .eigenvec.allele file
        client_allele_file = os.path.join(
            self.result_folder, self.nodes[0], self.train_foldname_template % fold + '.eigenvec.allele'
        )

        client_allele = pd.read_csv(client_allele_file, sep='\t', header=0)
        server_allele = client_allele[client_allele.columns[0:5]]

        for n in range(self.n_components):
            '''
            FIXME: Temporal solution

            Motivation
            ----------

            Principal components obtained from `svds` are normalized, i.e. have the norm the equals 1.
            Due to the normalization, resulting projection have small values for sample coordinates
            in the principal components space. Our classifier cannot learn from such values, since
            they are too small and we do not have a data normalization step.

            Normalization
            -------------

            Plink principal components are normalized in a different way. We use one of the client files
            to compute principal components norm and then renormalize the federated principal components
            in the same way to mimic plink PCA scale.

            This should be considered as a temporal solution. In the future data normalization may be
            added into the data loading stage, it can be implemented for our federated case as well.
            '''

            component_name = f'PC{n + 1}'
            current_norm = np.linalg.norm(evectors[n])
            plink_norm = np.linalg.norm(client_allele.iloc[:, n + 5])
            server_allele[component_name] = evectors[n] * plink_norm / current_norm

        server_allele_file = os.path.join(
            self.result_folder, self.ALL, self.train_foldname_template % fold + '.eigenvec.allele'
        )

        server_allele.to_csv(server_allele_file, sep='\t', header=True, index=False)

