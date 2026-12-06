from dataclasses import dataclass
from ipaddress import ip_address
import math
from time import sleep
from grpc import RpcError

from flwr.client import NumPyClient, start_numpy_client
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    parameters_to_ndarrays,
    ndarrays_to_parameters
)


@dataclass
class ClientArgs:
    host: str
    port: int

    def address(self):
        host = '127.0.0.1' if self.host == 'localhost' else self.host.strip('[]')
        return f'[{host}]:{self.port}' if ':' in host else f'{host}:{self.port}'
    
    
@dataclass
class ServerArgs:
    host: str
    port: int
    strategy: str
    epochs_in_round: int
    strategy_args: dict = None
    min_clients: int = 2
    timeout: float = 120.0

    def __post_init__(self):
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError('Server port must be an integer between 1 and 65535')
        if isinstance(self.min_clients, bool) or not isinstance(self.min_clients, int) or self.min_clients < 2:
            raise ValueError('A federation requires at least two clients')
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError('Federated timeout must be positive and finite')
        # Flower 1.4 here has no peer authentication; remote peers must use a
        # separately authenticated, encrypted tunnel on a trusted host.
        self.listen_address()

    def listen_address(self):
        host = self.host.strip('[]')
        if host == 'localhost':
            host = '127.0.0.1'
        try:
            address = ip_address(host)
        except ValueError as error:
            raise ValueError('Federated server host must be a literal loopback address or localhost') from error
        if not address.is_loopback:
            raise ValueError('Federated servers require a loopback host; use authenticated encrypted tunnels for remote peers')
        return f'[{host}]:{self.port}' if address.version == 6 else f'{host}:{self.port}'
    
    
@dataclass
class NodeArgs:
    client: ClientArgs
    connect_iters: int = 20
    connect_timeout: int = 30

    def __post_init__(self):
        if isinstance(self.connect_iters, bool) or not isinstance(self.connect_iters, int) or self.connect_iters < 1:
            raise ValueError('node.connect_iters must be a positive integer')
        if not math.isfinite(self.connect_timeout) or self.connect_timeout <= 0:
            raise ValueError('node.connect_timeout must be positive and finite')
    
    
def run_node(node_args: NodeArgs, client: NumPyClient):
    for attempt in range(node_args.connect_iters):
        try:
            address = node_args.client.address()
            print(f'attempt {attempt} to start numpy client with server {address}')
            
            start_numpy_client(
                server_address=address, 
                client=client,
                grpc_max_message_length=1536*1024*1024, # 1.5GB
            )
            if not getattr(client, 'completed', True):
                raise RuntimeError('Federated stage disconnected before completion')
            return
        except RpcError as re:
            if getattr(client, '_flan_started', False) or attempt + 1 == node_args.connect_iters:
                raise RuntimeError('Federated stage connection failed or was interrupted') from re
            print(re)
            sleep(node_args.connect_timeout)
            continue
