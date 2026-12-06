"""Bounded, all-participant Flower strategies for trusted local/tunnel peers."""
import math
import numpy
from flwr.common import FitIns, EvaluateIns, ndarrays_to_parameters
from flwr.server import Server
from flwr.server.client_manager import SimpleClientManager
from flwr.server.grpc_server.grpc_server import start_grpc_server
from flwr.server.strategy import FedAvg

from .utils import ServerArgs


class AllClientsStrategy(FedAvg):
    def __init__(self, *, stage, min_clients=2, timeout=120.0, initial_parameters=None, **kwargs):
        if isinstance(min_clients, bool) or not isinstance(min_clients, int) or min_clients < 2:
            raise ValueError('Federated stages require at least two clients')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Federated timeout must be positive and finite')
        self.stage = stage
        self.required_clients = min_clients
        self.timeout = timeout
        self.completed_fit_round = 0
        self.completed_evaluate_round = 0
        self._participants = None
        kwargs.setdefault('fit_metrics_aggregation_fn', lambda results: {})
        kwargs.setdefault('evaluate_metrics_aggregation_fn', lambda results: {})
        super().__init__(
            min_fit_clients=min_clients, min_evaluate_clients=min_clients,
            min_available_clients=min_clients, accept_failures=False,
            initial_parameters=initial_parameters if initial_parameters is not None else ndarrays_to_parameters([]),
            **kwargs,
        )

    def _clients(self, manager):
        if self._participants is not None:
            available = manager.all()
            if not self._participants.issubset(available):
                raise RuntimeError(f'{self.stage}: a participating client disconnected')
            return [available[cid] for cid in sorted(self._participants)]
        if not manager.wait_for(self.required_clients, timeout=self.timeout):
            raise TimeoutError(f'{self.stage}: timed out waiting for {self.required_clients} clients')
        clients = list(manager.all().values())
        if len(clients) < self.required_clients:
            raise RuntimeError(f'{self.stage}: participants disconnected before the round')
        self._participants = {client.cid for client in clients}
        return clients

    def configure_fit(self, server_round, parameters, client_manager):
        config = {'stage': self.stage, 'server_round': server_round}
        if self.on_fit_config_fn is not None:
            config.update(self.on_fit_config_fn(server_round))
        return [(client, FitIns(parameters, config)) for client in self._clients(client_manager)]

    def configure_evaluate(self, server_round, parameters, client_manager):
        config = {'stage': self.stage, 'server_round': server_round}
        if self.on_evaluate_config_fn is not None:
            config.update(self.on_evaluate_config_fn(server_round))
        return [(client, EvaluateIns(parameters, config)) for client in self._clients(client_manager)]

    def require_results(self, results, failures):
        if failures or len(results) < self.required_clients:
            raise RuntimeError(f'{self.stage}: all configured participants must complete successfully')
        if any(result.num_examples <= 0 for _, result in results):
            raise ValueError(f'{self.stage}: participants must report positive example counts')
        if self._participants is not None and {client.cid for client, _ in results} != self._participants:
            raise RuntimeError(f'{self.stage}: participant set changed during the stage')

    def aggregate_evaluate(self, server_round, results, failures):
        self.require_results(results, failures)
        if any(not numpy.isfinite(result.loss) for _, result in results):
            raise ValueError(f'{self.stage}: participant returned a non-finite loss')
        aggregate = super().aggregate_evaluate(server_round, results, failures)
        self.completed_evaluate_round = server_round
        return aggregate


def start_server(*, server_address, strategy, num_rounds=1, timeout=120.0):
    """Run pinned Flower primitives with bounded waits and guaranteed listener cleanup."""
    host, port = server_address.rsplit(':', 1)
    address = ServerArgs(host.strip('[]'), int(port), strategy.stage, 1).listen_address()
    manager = SimpleClientManager()
    server = Server(client_manager=manager, strategy=strategy)
    listener = start_grpc_server(
        client_manager=manager, server_address=address,
        max_concurrent_workers=max(16, strategy.required_clients * 2),
        max_message_length=1536 * 1024 * 1024,
    )
    completed = False
    try:
        history = server.fit(num_rounds=num_rounds, timeout=timeout)
        if strategy.completed_evaluate_round != num_rounds:
            raise RuntimeError(f'{strategy.stage}: federation did not complete every round')
        completed = True
        return history
    finally:
        try:
            # A normal disconnect is the client's completion acknowledgement.
            # On failure, cancel the streams so no peer publishes fitted readiness.
            if completed:
                server.disconnect_all_clients(timeout=min(timeout, 5.0))
        finally:
            listener.stop(grace=0).wait(timeout=5)
