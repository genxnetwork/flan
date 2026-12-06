from typing import List
from collections.abc import Sequence
import subprocess


def run_plink(args_list: List[str], args_dict: dict = None):
    """Runs plink 2.0 with specified args. Args should NOT contain path to plink2 binary

    Args:
        args_list (List[str]): List of cmd args for plink2.0
        args_dict (dict): Dictionary of cmd args for plink2.0

    Raises:
        RuntimeError: If plink returned a error
    """
    plink_args = ['plink2'] + [str(arg) for arg in args_list]
    for key, value in (args_dict or {}).items():
        plink_args.append(str(key))
        if value is not None:
            values = value if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) else [value]
            plink_args.extend(str(item) for item in values)
    print(f'Plink args: {plink_args}')
    plink = subprocess.run(plink_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if plink.returncode != 0:
        print(plink.stdout.decode('utf-8'))
        raise RuntimeError(plink.stderr.decode('utf-8'))
    else:
        print(plink.stdout.decode('utf-8'))
        print(plink.stderr.decode('utf-8'))
