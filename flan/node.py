"""Client preparation, federated fitting and local ancestry prediction."""
from dataclasses import dataclass, field
from pathlib import Path

from .glbl import GlobalAncestry, GlobalArgs, TrainArgs, PredArgs
from .utils.cache import CacheArgs
from .pca import PCAArgs
from .preprocess import (QC, QCArgs, FedVariantQCNode, FoldSplitter, SplitArgs, SourceArgs,
                         PgenCopy, PhenotypeExtractor, FedVariantQCArgs, Pruner, PrunerArgs)
from .nn.models import ModelArgs, OptimizerArgs, SchedulerArgs
from .fl_engine.utils import NodeArgs
from .fl_engine.ancestry import (FederationArgs, fit_client, prediction_features,
                                 read_model_metadata, require_preparation_cohort)
from .pca.federated_plink import FedPCANode, FedPCAClientArgs


@dataclass
class NodeAncestryArgs:
    name: str
    start_stage: str
    source: SourceArgs
    cache: CacheArgs
    qc: QCArgs
    prune: PrunerArgs
    fed_qc: FedVariantQCArgs
    fed_pca: FedPCAClientArgs
    node: NodeArgs
    federation: FederationArgs = field(default_factory=FederationArgs)
    train: TrainArgs = field(default_factory=lambda: TrainArgs(batch_size=16))
    predict: PredArgs = field(default_factory=lambda: PredArgs(None, 'reports'))
    model: ModelArgs = field(default_factory=ModelArgs)
    optimizer: OptimizerArgs = field(default_factory=OptimizerArgs)
    scheduler: SchedulerArgs = field(default_factory=SchedulerArgs)

    @property
    def pca(self):
        return PCAArgs(self.fed_pca.n_components)


class NodeAncestry(GlobalAncestry):
    def __init__(self, args: NodeAncestryArgs):
        if args.cache.path is None or str(args.cache.path) == '':
            args.cache.path = Path.home() / '.cache' / 'flan' / f'node_{args.name}'
        args.cache.num_folds = 1
        if args.federation.n_components != args.fed_pca.n_components:
            raise ValueError('Client PCA and federation.n_components must match')
        adapter = GlobalArgs(args.cache, SourceArgs(), args.qc, SplitArgs(1), args.pca,
                             args.train, args.predict, args.model, args.optimizer, args.scheduler)
        super().__init__(adapter, cache_role='client')
        self.args = args
        self.source = PgenCopy(args.source)
        self.phenotype_extractor = PhenotypeExtractor()
        self.local_variant_qc = QC(args.qc.variant)
        self.federated_variant_qc = FedVariantQCNode(args.fed_qc, args.node)
        self.local_splitter = self.sample_splitter
        self.federated_pca = FedPCANode(args.fed_pca, args.node)
        self.pruner = Pruner(args.prune)
        self.stages = [('source', self.source), ('phenotype', self.phenotype_extractor),
                       ('local_variant_qc', self.local_variant_qc), ('pruner', self.pruner),
                       ('variant_qc', self.federated_variant_qc), ('local_splitter', self.local_splitter),
                       ('pca', self.federated_pca)]
        start = args.start_stage or 'source'
        names = [name for name, _ in self.stages]
        if start not in names:
            raise ValueError(f'invalid start stage: {start}')
        self.stages = self.stages[names.index(start):]

    def _preparation_configuration(self):
        source = self.args.source.link
        return {
            'source': str(Path(source).expanduser().resolve()) if source else None,
            'source_files': PgenCopy(self.args.source).input_fingerprints(),
            'variant_qc': self.args.qc.variant, 'prune': self.args.prune,
            'federated_qc': self.args.fed_qc.variant,
            'pca': {'method': self.args.fed_pca.method, 'components': self.args.fed_pca.n_components},
            'split': {'folds': self.cache.num_folds, 'seed': 34},
            'participants': self.args.federation.min_clients,
            'cohort_id': self.args.federation.cohort_id,
        }

    def prepare(self):
        if self._prediction_owner is not None:
            raise RuntimeError('Close the active prediction before preparing this workflow')
        with self.cache.operation(exclusive=True):
            if self.args.start_stage not in (None, '', 'source'):
                self.cache.require_prepared(self.args.pca.n_components)
                require_preparation_cohort(self.args.federation)
            configuration = self._preparation_configuration()
            if self.args.start_stage not in (None, '', 'source'):
                self.cache.require_prepared(self.args.pca.n_components, configuration)
            self.cache.invalidate_prepared()
            for name, stage in self.stages:
                print(f'Running client preparation stage {name}', flush=True)
                if name == 'source':
                    stage.fit_transform(self.cache, expected_fingerprints=configuration['source_files'])
                else:
                    stage.fit_transform(self.cache)
            self.cache.mark_prepared(self.args.pca.n_components, configuration)

    def fit(self):
        if self._prediction_owner is not None:
            raise RuntimeError('Close the active prediction before fitting this workflow')
        fit_client(self.args.federation, self.cache, self.args.train, self.args.optimizer,
                   self.args.scheduler, self.args.node, self.args.name)

    def _check_prediction_model(self):
        read_model_metadata(self.cache, self.args.pca.n_components)

    def _load_data_for_prediction(self, fold):
        return prediction_features(self.cache, self.args.pca.n_components)
