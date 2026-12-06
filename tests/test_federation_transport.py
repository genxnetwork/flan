"""Real RPC failure must not look like successful model completion to clients."""
import multiprocessing
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import numpy
from flwr.client import NumPyClient
from flwr.common import ndarrays_to_parameters
from flan.fl_engine.strategy import AllClientsStrategy, start_server
from flan.fl_engine.utils import ClientArgs, NodeArgs, run_node


class FailingEvaluation(AllClientsStrategy):
    def aggregate_fit(self, server_round, results, failures):
        self.require_results(results, failures)
        return ndarrays_to_parameters([numpy.ones(1)]), {}

    def aggregate_evaluate(self, server_round, results, failures):
        raise RuntimeError('deliberate evaluation failure')


class CompletionProbe(NumPyClient):
    def __init__(self):
        self.completed = False
        self._flan_started = False

    def fit(self, parameters, config):
        self._flan_started = True
        return [numpy.ones(1)], 1, {}

    def evaluate(self, parameters, config):
        self.completed = True
        return 0.0, 1, {}


def server_worker(port, directory):
    try:
        start_server(server_address=f'127.0.0.1:{port}',
                     strategy=FailingEvaluation(stage='failure-probe', timeout=10), timeout=10)
    except RuntimeError as error:
        if 'deliberate evaluation failure' not in str(error):
            raise
        (Path(directory) / 'server-failed').touch()
    else:
        raise AssertionError('Server accepted a failed evaluation')


def client_worker(port, name, directory):
    try:
        run_node(NodeArgs(ClientArgs('localhost', port), connect_iters=100, connect_timeout=0.1), CompletionProbe())
    except RuntimeError:
        (Path(directory) / (name + '-failed')).touch()
    else:
        (Path(directory) / (name + '-completed')).touch()


class FederationTransportTests(unittest.TestCase):
    def test_server_error_cancels_clients_before_fitted_completion(self):
        with socket.socket() as reserved:
            reserved.bind(('127.0.0.1', 0))
            port = reserved.getsockname()[1]
        context = multiprocessing.get_context('spawn')
        with tempfile.TemporaryDirectory() as root:
            processes = [context.Process(target=server_worker, args=(port, root))]
            processes.extend(context.Process(target=client_worker, args=(port, name, root)) for name in ('a', 'b'))
            try:
                with patch.dict(os.environ, {'FLWR_TELEMETRY_ENABLED': '0'}):
                    for process in processes:
                        process.start()
                for process in processes:
                    process.join(timeout=25)
                    self.assertFalse(process.is_alive(), 'RPC failure cleanup exceeded its deadline')
                    self.assertEqual(process.exitcode, 0)
                self.assertTrue((Path(root) / 'server-failed').exists())
                for name in ('a', 'b'):
                    self.assertTrue((Path(root) / (name + '-failed')).exists())
                    self.assertFalse((Path(root) / (name + '-completed')).exists())
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                for process in processes:
                    if process.pid is not None:
                        process.join(timeout=5)
                        if process.is_alive():
                            process.kill()
                            process.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
