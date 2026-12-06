"""Intersect local QC variant sets without exchanging individual genotypes."""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict
import numpy
import pandas
from flwr.client import NumPyClient
from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters

from ..utils.plink import run_plink
from ..utils.cache import FileCache, atomic_path
from ..fl_engine.utils import ServerArgs, NodeArgs, run_node
from ..fl_engine.strategy import AllClientsStrategy, start_server


class FedVariantStrategy(AllClientsStrategy):
    def __init__(self, freq_path=None, **kwargs):
        super().__init__(stage='variant-qc', **kwargs)
        self.freq_path = freq_path

    def aggregate_fit(self, server_round, results, failures):
        self.require_results(results, failures)
        sets = [set(parameters_to_ndarrays(result.parameters)[0].tolist()) for _, result in results]
        variants = sorted(set.intersection(*sets))
        if not variants:
            raise ValueError('Federated QC found no variants shared by every participant')
        self.completed_fit_round = server_round
        return ndarrays_to_parameters([numpy.asarray(variants, dtype=str)]), {}


class FedVariantQCClient(NumPyClient):
    def __init__(self, pfile_prefix, output_prefix, variants_file):
        self.pfile_prefix = pfile_prefix
        self.output_prefix = output_prefix
        self.variants_file = variants_file
        self.completed = False
        self._flan_started = False

    def fit(self, parameters, config):
        if config.get('stage') != 'variant-qc':
            raise ValueError('Wrong federated stage; check QC/PCA endpoint configuration')
        self._flan_started = True
        variants = pandas.read_table(self.variants_file, comment='#', header=None, usecols=[2], dtype=str).iloc[:, 0]
        if variants.empty or variants.duplicated().any():
            raise ValueError('Local variants must have nonempty, unique IDs')
        return [variants.to_numpy(dtype=str)], len(variants), {}

    def evaluate(self, parameters, config):
        destination = Path(self.variants_file + '.aggregated')
        variants = parameters[0]
        with atomic_path(destination) as temporary:
            pandas.Series(variants).to_csv(temporary, sep='\t', index=False, header=False)
        run_plink(args_list=['--make-pgen'], args_dict={
            '--pfile': self.pfile_prefix, '--extract': str(destination), '--out': self.output_prefix,
        })
        self.completed = True
        return 0.0, len(variants), {}


class FedVariantQCServer:
    def __init__(self, server_args: ServerArgs):
        self.args = server_args

    def fit_transform(self, cache: FileCache):
        strategy = FedVariantStrategy(min_clients=self.args.min_clients, timeout=self.args.timeout)
        start_server(server_address=self.args.listen_address(), strategy=strategy, timeout=self.args.timeout)


@dataclass
class FedVariantQCArgs:
    variant: Dict[str, str]


class FedVariantQCNode:
    def __init__(self, args: FedVariantQCArgs, node_args: NodeArgs):
        self.args = args
        self.node_args = node_args

    def fit_transform(self, cache: FileCache):
        from .qc import QC
        QC(self.args.variant).fit_transform(cache)
        client = FedVariantQCClient(
            str(cache.pfile_path()), str(cache.pfile_path()), str(cache.pfile_path().with_suffix('.pvar')),
        )
        run_node(self.node_args, client)
