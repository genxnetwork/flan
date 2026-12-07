"""Federated ancestry MLP training over a shared, verified PCA coordinate system."""
from dataclasses import dataclass, field, replace
import hashlib
import json
import uuid

import mlflow
import numpy
import pytorch_lightning
from pytorch_lightning import Trainer
import torch
from torch.nn.functional import cross_entropy
from flwr.client import NumPyClient
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from .strategy import AllClientsStrategy, start_server
from .utils import ServerArgs, NodeArgs, run_node
from ..utils.cache import atomic_path
from ..preprocess.downloader import TG_SUPERPOP_DICT
from ..nn.models import MLPClassifier, OptimizerArgs, SchedulerArgs
from ..nn.loader import LocalDataLoader, load_plink_pcs
from ..nn.lightning import DataModule


@dataclass
class FederationArgs:
    host: str = 'localhost'
    port: int = 7504
    qc_port: int = 7501
    pca_port: int = 7502
    pca_method: str = 'pstack'
    rounds: int = 10
    local_epochs: int = 1
    min_clients: int = 2
    cohort_id: str = None
    n_components: int = 10
    classes: list = field(default_factory=lambda: sorted(TG_SUPERPOP_DICT))
    timeout: float = 120.0
    seed: int = 34

    def __post_init__(self):
        if self.cohort_id is not None and (not isinstance(self.cohort_id, str) or not self.cohort_id.strip()):
            raise ValueError('federation.cohort_id must be a nonempty string or null')
        if self.pca_method not in ('pstack', 'pcov'):
            raise ValueError('federation.pca_method must be pstack or pcov')
        for port in (self.qc_port, self.pca_port):
            if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
                raise ValueError('Federated preparation ports must be valid integer ports')
        if self.pca_port == 65535 or len({self.qc_port, self.pca_port, self.pca_port + 1, self.port}) != 4:
            raise ValueError('QC, frequency, PCA and model-training ports must be distinct')
        for name in ('rounds', 'local_epochs', 'n_components'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'federation.{name} must be a positive integer')
        ServerArgs(self.host, self.port, 'fedavg', self.local_epochs,
                   min_clients=self.min_clients, timeout=self.timeout)
        if len(self.classes) < 2 or len(set(self.classes)) != len(self.classes):
            raise ValueError('Federated ancestry needs at least two unique population classes')
        if any(label not in TG_SUPERPOP_DICT for label in self.classes):
            raise ValueError('Federated classes must be supported 1000 Genomes population labels')
        self.classes = sorted(self.classes)

    def address(self):
        return ServerArgs(self.host, self.port, 'fedavg', self.local_epochs).listen_address()


def require_preparation_cohort(args):
    if not args.cohort_id:
        raise ValueError('Partial federated preparation requires federation.cohort_id; '
                         'set it during full preparation and change it whenever participants change')


def reference_fingerprint(cache):
    digest = hashlib.sha256()
    for path in (cache.pca_path(0, 'train', 'allele'), cache.pca_path(0, 'train', 'counts')):
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        digest.update(b'\0')
    return digest.hexdigest()


def _model(args, optimizer=None, scheduler=None):
    return MLPClassifier(len(args.classes), args.n_components,
                         optimizer or OptimizerArgs(), scheduler or SchedulerArgs(), cross_entropy)


def _arrays(model):
    return [value.detach().cpu().numpy().copy() for value in model.state_dict().values()]


def _apply(model, arrays):
    state = model.state_dict()
    if len(arrays) != len(state):
        raise ValueError('Federated model tensor count differs from the configured MLP')
    converted = {}
    for (name, target), value in zip(state.items(), arrays):
        value = numpy.asarray(value)
        expected = target.detach().cpu().numpy()
        if value.shape != expected.shape or value.dtype != expected.dtype or not numpy.isfinite(value).all():
            raise ValueError(f'Invalid federated model tensor: {name}')
        converted[name] = torch.from_numpy(value.copy()).to(target.device)
    model.load_state_dict(converted, strict=True)


def _write_model(cache, model, args, pca_hash, run_id):
    checkpoint = {
        'state_dict': {name: value.detach().cpu() for name, value in model.state_dict().items()},
        'pytorch-lightning_version': pytorch_lightning.__version__,
        'hyper_parameters': {'nclass': len(args.classes), 'nfeat': args.n_components},
    }
    with atomic_path(cache.best_model_path(0)) as temporary:
        torch.save(checkpoint, temporary)
    prepared = cache.require_prepared(args.n_components)
    metadata = {'classes': args.classes, 'n_components': args.n_components, 'pca_hash': pca_hash,
                'run_id': run_id, 'prepared_generation': prepared['generation']}
    with atomic_path(cache.root / '.federation.json') as temporary:
        temporary.write_text(json.dumps(metadata, sort_keys=True))


def read_model_metadata(cache, n_components):
    cache.require_fitted(n_components)
    try:
        metadata = json.loads((cache.root / '.federation.json').read_text())
    except (OSError, ValueError) as error:
        raise ValueError('Federated model metadata is missing; complete client fit first') from error
    prepared = cache.require_prepared(n_components)
    if metadata.get('prepared_generation') != prepared['generation'] or metadata.get('n_components') != n_components:
        raise ValueError('Federated model belongs to another prepared reference')
    if metadata.get('pca_hash') != reference_fingerprint(cache):
        raise ValueError('Federated PCA reference changed after fitting; prepare and fit again')
    return metadata


def _weighted_metrics(results):
    total = sum(count for count, _ in results)
    if not total:
        return {}
    return {'accuracy': sum(count * float(metrics.get('accuracy', 0.0)) for count, metrics in results) / total}


class AncestryFedAvg(AllClientsStrategy):
    def __init__(self, args, cache):
        self.args, self.cache = args, cache
        torch.manual_seed(args.seed)
        self.model = _model(args)
        self.pca_hash = reference_fingerprint(cache)
        self.run_id = uuid.uuid4().hex
        super().__init__(stage='ancestry-fit', min_clients=args.min_clients, timeout=args.timeout,
                         initial_parameters=ndarrays_to_parameters(_arrays(self.model)),
                         on_fit_config_fn=self._config, on_evaluate_config_fn=self._config,
                         evaluate_metrics_aggregation_fn=_weighted_metrics)

    def _config(self, server_round):
        return {'classes': json.dumps(self.args.classes), 'n_components': self.args.n_components,
                'rounds': self.args.rounds, 'local_epochs': self.args.local_epochs,
                'pca_hash': self.pca_hash, 'run_id': self.run_id}

    def aggregate_fit(self, server_round, results, failures):
        self.require_results(results, failures)
        for _, result in results:
            if result.metrics.get('pca_hash') != self.pca_hash or result.metrics.get('run_id') != self.run_id:
                raise ValueError('A client trained with a different reference or federation run')
            _apply(self.model, parameters_to_ndarrays(result.parameters))
        aggregate, metrics = super().aggregate_fit(server_round, results, failures)
        if aggregate is None:
            raise RuntimeError('Federated model aggregation produced no parameters')
        _apply(self.model, parameters_to_ndarrays(aggregate))
        self.completed_fit_round = server_round
        if server_round == self.args.rounds:
            _write_model(self.cache, self.model, self.args, self.pca_hash, self.run_id)
        return aggregate, metrics


def fit_server(args, cache):
    cache.claim_role('server')
    with cache.operation(exclusive=True):
        cache.require_prepared(args.n_components)
        cache.invalidate_fitted()
        strategy = AncestryFedAvg(args, cache)
        start_server(server_address=args.address(), strategy=strategy,
                     num_rounds=args.rounds, timeout=args.timeout)
        if strategy.completed_fit_round != args.rounds:
            raise RuntimeError('Federated fitting stopped before the final round')
        cache.mark_fitted(args.n_components)


class AncestryClient(NumPyClient):
    def __init__(self, args, cache, train_args, optimizer, scheduler, name):
        self.args, self.cache, self.train_args = args, cache, train_args
        self.name = name
        torch.manual_seed(args.seed)
        self.model = _model(args, optimizer, replace(scheduler, epochs_in_round=args.local_epochs))
        self.pca_hash = reference_fingerprint(cache)
        self.run_id = None
        self.completed = False
        self._flan_started = False
        self.last_round = 0
        self.x, self.y = LocalDataLoader().load(cache, 0, classes=numpy.asarray(args.classes))
        if self.x.train.shape[1] != args.n_components:
            raise ValueError('Prepared client feature count differs from federation.n_components')
        # Match the global workflow's per-partition scaling while keeping local data local.
        from ..glbl import GlobalAncestry
        stds = self.x.train.std(axis=0)
        self.x.val = GlobalAncestry._rescale_components(self.x.val, stds)
        self.x.test = GlobalAncestry._rescale_components(self.x.test, stds)

    def _check_config(self, config):
        expected = {'stage': 'ancestry-fit', 'classes': json.dumps(self.args.classes),
                    'n_components': self.args.n_components, 'rounds': self.args.rounds,
                    'local_epochs': self.args.local_epochs, 'pca_hash': self.pca_hash}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError('Federated classes, PCA reference or round settings differ; align participant configuration')
        if self.run_id is None:
            self.run_id = config['run_id']
        elif config.get('run_id') != self.run_id:
            raise ValueError('Federation run changed while this client was training')

    def get_parameters(self, config):
        return _arrays(self.model)

    def fit(self, parameters, config):
        self._check_config(config)
        self._flan_started = True
        server_round = int(config['server_round'])
        if server_round != self.last_round + 1:
            raise ValueError('Federated training round is missing or repeated')
        _apply(self.model, parameters)
        self.model.current_round = server_round
        data = DataModule(self.x, self.y, self.train_args.batch_size)
        mlflow.set_experiment('federated_ancestry')
        with mlflow.start_run(tags={'node': self.name, 'round': server_round, 'federation': self.run_id}):
            trainer = Trainer(max_epochs=self.args.local_epochs, accelerator=self.train_args.accelerator,
                              enable_checkpointing=False, logger=False, enable_progress_bar=False,
                              enable_model_summary=False, num_sanity_val_steps=0,
                              default_root_dir=str(self.cache.checkpoint_path(0)))
            trainer.fit(self.model, datamodule=data)
        self.last_round = server_round
        return _arrays(self.model), len(self.y.train), {'pca_hash': self.pca_hash, 'run_id': self.run_id}

    def evaluate(self, parameters, config):
        self._check_config(config)
        if int(config['server_round']) != self.last_round:
            raise ValueError('Federated evaluation does not match the completed local round')
        _apply(self.model, parameters)
        self.model.cpu().eval()
        with torch.no_grad():
            features = torch.as_tensor(self.x.val)
            targets = torch.as_tensor(self.y.val)
            logits = self.model(features)
            loss = cross_entropy(logits, targets).item()
            accuracy = (logits.argmax(dim=1) == targets).float().mean().item()
        if self.last_round == self.args.rounds:
            _write_model(self.cache, self.model, self.args, self.pca_hash, self.run_id)
            self.completed = True
        return float(loss), len(self.y.val), {'accuracy': float(accuracy)}


def fit_client(args, cache, train_args, optimizer, scheduler, node_args: NodeArgs, name):
    cache.claim_role('client')
    with cache.operation(exclusive=True):
        cache.require_prepared(args.n_components)
        cache.invalidate_fitted()
        client = AncestryClient(args, cache, train_args, optimizer, scheduler, name)
        endpoint = replace(node_args, client=replace(node_args.client, host=args.host, port=args.port))
        run_node(endpoint, client)
        if not client.completed or client.last_round != args.rounds:
            raise RuntimeError('Federated client did not receive the final aggregated model')
        cache.mark_fitted(args.n_components)


def prediction_features(cache, n_components):
    metadata = read_model_metadata(cache, n_components)
    train = load_plink_pcs(cache.pca_path(0, 'train', 'sscore')).to_numpy(dtype=numpy.float32)
    predicted = load_plink_pcs(cache.pca_path(part='pred', _type='sscore')).to_numpy(dtype=numpy.float32)
    from ..glbl import GlobalAncestry
    predicted = GlobalAncestry._rescale_components(predicted, train.std(axis=0))
    return predicted, numpy.asarray(metadata['classes'])
