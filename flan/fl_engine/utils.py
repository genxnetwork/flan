from dataclasses import dataclass
from ipaddress import ip_address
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
    
    
@dataclass
class ServerArgs:
    host: str
    port: int
    strategy: str
    epochs_in_round: int
    strategy_args: dict = None

    def __post_init__(self):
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
    
    
def run_node(node_args: NodeArgs, client: NumPyClient):
    for attempt in range(node_args.connect_iters):
        try:
            address = f'{node_args.client.host}:{node_args.client.port}'
            print(f'attempt {attempt} to start numpy client with server {address}')
            
            start_numpy_client(
                server_address=address, 
                client=client,
                grpc_max_message_length=1536*1024*1024, # 1.5GB
            )
            break
        except RpcError as re:
            # probably server has not started yet
            print(re)
            sleep(node_args.connect_timeout)
            continue
        except Exception as e:
            print(e)
            raise e
