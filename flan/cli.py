"""Console entry points for ancestry workflows and PLINK 2."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys


def flan():
    # Genomic inputs, reports and child-process outputs are private by default.
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description="Prepare, train and predict genetic ancestry.",
        epilog="Configuration overrides use Hydra key=value syntax, without --.",
    )
    parser.add_argument("mode", choices=("global", "server", "client"),
                        help="global reference workflow, aggregation server, or federated data client")
    parser.add_argument("command", choices=("prepare", "fit", "predict"),
                        help="prepare data, train, or infer; the aggregation server supports prepare/fit")
    parser.add_argument(
        "--check-config", action="store_true",
        help="instantiate and print the configuration without running the workflow",
    )
    parser.add_argument("overrides", nargs="*", metavar="key=value")
    options, remaining = parser.parse_known_args()
    overrides = options.overrides + remaining
    if any(override.startswith("--") for override in overrides):
        parser.error("configuration overrides must use key=value, without --")
    if options.mode == "server" and options.command == "predict":
        parser.error("server mode supports prepare and fit; prediction runs on a client")

    import hydra
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config_name = {"global": "config", "server": "server", "client": "node"}[options.mode]
    with hydra.initialize(version_base="1.3", config_path="configs"):
        config = hydra.compose(config_name=config_name, overrides=overrides)
        args = instantiate(config)
        if options.check_config:
            print(OmegaConf.to_yaml(config, resolve=True))
            return

    from flan import GlobalAncestry, NodeAncestry, AncestryServer

    if options.command == "predict" and not args.predict.pfile:
        parser.error("prediction requires predict.pfile=/path/to/PLINK_prefix")
    workflow = {"global": GlobalAncestry, "client": NodeAncestry, "server": AncestryServer}[options.mode](args)
    try:
        if options.command == "predict":
            workflow.prepare_for_prediction()
        getattr(workflow, options.command)()
    finally:
        if options.mode in ("global", "client"):
            workflow.close()


def plink2():
    """Run the bundled Linux x86-64 binary, or an explicitly selected PLINK 2."""
    os.umask(0o077)
    binary = os.environ.get("FLAN_PLINK2")
    if not binary:
        if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
            raise SystemExit(
                "The bundled PLINK 2 requires Linux x86-64. "
                "Set FLAN_PLINK2 to a PLINK 2 executable for your platform."
            )
        binary = str(Path(__file__).resolve().parent / "bin/linux/plink2")
    try:
        # Audited boundary: FLAN_PLINK2 is the caller's trusted local executable.
        # A literal argv list and shell=False preserve paths and metacharacters as data.
        # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit, python.lang.security.audit.dangerous-subprocess-use-tainted-env-args
        result = subprocess.run([binary, *sys.argv[1:]], check=False, shell=False)
    except OSError as error:
        raise SystemExit(f"Cannot run PLINK 2 at {binary}: {error}") from error
    raise SystemExit(result.returncode)
