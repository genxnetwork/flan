"""Federated preparation and FedAvg ancestry model aggregation."""
from dataclasses import dataclass, field

from .utils.cache import FileCache, CacheArgs
from .fl_engine.utils import ServerArgs
from .fl_engine.ancestry import FederationArgs, fit_server, require_preparation_cohort
from .preprocess.fed_qc import FedVariantQCServer
from .pca.federated_plink import FedPCAServer


@dataclass
class ServerAncestryArgs:
    start_stage: str
    cache: CacheArgs
    fed_qc: ServerArgs
    fed_pca: ServerArgs
    federation: FederationArgs = field(default_factory=FederationArgs)


class AncestryServer:
    def __init__(self, args: ServerAncestryArgs):
        self.args = args
        self.cache = FileCache(args.cache)
        self.cache.claim_role('server')
        if (args.fed_pca.strategy_args or {}).get('n_components', 10) != args.federation.n_components:
            raise ValueError('Server PCA and federation.n_components must match')
        self.variant_qc_server = FedVariantQCServer(args.fed_qc)
        self.fed_pca_server = FedPCAServer(args.fed_pca)
        self.stages = [('variant_qc', self.variant_qc_server), ('pca', self.fed_pca_server)]
        start = args.start_stage or 'variant_qc'
        names = [name for name, _ in self.stages]
        if start not in names:
            raise ValueError(f'invalid start stage: {start}')
        self.stages = self.stages[names.index(start):]

    def _preparation_configuration(self):
        return {
            'cohort_id': self.args.federation.cohort_id,
            'qc_participants': self.args.fed_qc.min_clients,
            'qc_method': self.args.fed_qc.strategy,
            'qc_settings': self.args.fed_qc.strategy_args,
            'pca_participants': self.args.fed_pca.min_clients,
            'pca_method': self.args.fed_pca.strategy,
            'pca_settings': self.args.fed_pca.strategy_args,
        }

    def prepare(self):
        with self.cache.operation(exclusive=True):
            configuration = self._preparation_configuration()
            if self.args.start_stage not in (None, '', 'variant_qc'):
                self.cache.require_prepared(self.args.federation.n_components)
                require_preparation_cohort(self.args.federation)
                self.cache.require_prepared(self.args.federation.n_components, configuration)
            self.cache.invalidate_prepared()
            for name, stage in self.stages:
                print(f'Running server preparation stage {name}', flush=True)
                stage.fit_transform(self.cache)
            self.cache.mark_prepared(self.args.federation.n_components, configuration)

    def fit(self):
        fit_server(self.args.federation, self.cache)
