"""Public ancestry API, loaded on demand so CLI help and PLINK stay lightweight."""
from importlib import import_module


_EXPORTS = {
    "GlobalAncestry": ".glbl",
    "GlobalArgs": ".glbl",
    "TrainArgs": ".glbl",
    "PredArgs": ".glbl",
    "NodeAncestry": ".node",
    "NodeAncestryArgs": ".node",
    "AncestryServer": ".server",
    "ServerAncestryArgs": ".server",
    "PCA": ".pca",
    "PCAArgs": ".pca",
    "SourceArgs": ".preprocess.downloader",
    "TGDownloader": ".preprocess.downloader",
    "QC": ".preprocess.qc",
    "QCArgs": ".preprocess.qc",
    "FoldSplitter": ".preprocess.sample_splitter",
    "SplitArgs": ".preprocess.sample_splitter",
    "Pruner": ".preprocess.pruner",
    "PrunerArgs": ".preprocess.pruner",
    "PgenCopy": ".preprocess.pgen",
    "PhenotypeExtractor": ".preprocess.pgen",
    "FedVariantQCNode": ".preprocess.fed_qc",
    "FedVariantQCServer": ".preprocess.fed_qc",
    "FedVariantQCArgs": ".preprocess.fed_qc",
    "FedPCANode": ".pca.federated_plink",
    "FedPCAServer": ".pca.federated_plink",
    "FedPCAClientArgs": ".pca.federated_plink",
    "NodeArgs": ".fl_engine.utils",
    "ClientArgs": ".fl_engine.utils",
    "ServerArgs": ".fl_engine.utils",
    "FederationArgs": ".fl_engine.ancestry",
    "CacheArgs": ".utils.cache",
    "FileCache": ".utils.cache",
    "ModelArgs": ".nn.models",
    "OptimizerArgs": ".nn.models",
    "SchedulerArgs": ".nn.models",
    "MLPClassifier": ".nn.models",
    "BaseNet": ".nn.models",
    "X": ".nn.lightning",
    "Y": ".nn.lightning",
    "DataModule": ".nn.lightning",
    "PredDataModule": ".nn.lightning",
    "LocalDataLoader": ".nn.loader",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
