import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.baselines.base import ClientTrainer
from src.client.node import Node
from src.datasets.transforms import resolve_num_classes
from src.models.cnn import SimpleCNN
from src.transport.client import FederatedClient
from src.utils.hardware import resolve_device

logger = logging.getLogger(__name__)


@dataclass
class OptimizerConfig:
    """Hyperparameters for local model optimizer."""

    name: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 0.0


@dataclass
class TrainingConfig:
    """Hyperparameters for client local training."""

    learning_rate: float = 0.01
    loss: str = "cross_entropy"
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    device: str = "cpu"


@dataclass
class ModelConfig:
    """Specification for client model architecture."""

    name: str = "simple_cnn"
    seed: int | None = None
    num_classes: int | None = None


@dataclass
class DatasetConfig:
    """Partitioning and dataset specification for client private data."""

    name: str = "cifar10"
    batch_size: int = 32
    client_id: int = 0
    num_clients: int = 2
    partition: str = "dirichlet"
    alpha: float = 0.5
    data_dir: str = "./data"
    seed: int | None = 42
    val_ratio: float = 0.2
    shuffle_seed: int | None = None


@dataclass
class FedProxClientConfig:
    """Hyperparameters for FedProx on the client."""

    mu: float = 0.01


@dataclass
class DittoClientConfig:
    """Hyperparameters for Ditto on the client."""

    lambda_penalty: float = 0.1
    personalized_epochs: int = 1


@dataclass
class PerFedAvgClientConfig:
    """Hyperparameters for Per-FedAvg (FO-MAML) on the client."""

    alpha_lr: float = 0.01
    beta_lr: float = 0.005
    outer_momentum: float = 0.0


@dataclass
class PFedGraphClientConfig:
    """Hyperparameters for pFedGraph on the client."""

    alpha: float = 0.1
    lam: float = 0.01


@dataclass
class DFedPGPClientConfig:
    """Hyperparameters for DFedPGP partial personalization on the client."""

    lr_backbone: float | None = None
    lr_head: float | None = None
    head_epochs: int | None = None
    backbone_epochs: int | None = None


def parse_dfedpgp_client_config(data: dict[str, Any]) -> DFedPGPClientConfig:
    """Parses optional DFedPGP trainer fields, preserving None when omitted or null."""
    lr_backbone = data.get("lr_backbone")
    lr_head = data.get("lr_head")
    head_epochs = data.get("head_epochs")
    backbone_epochs = data.get("backbone_epochs")
    return DFedPGPClientConfig(
        lr_backbone=float(lr_backbone) if lr_backbone is not None else None,
        lr_head=float(lr_head) if lr_head is not None else None,
        head_epochs=int(head_epochs) if head_epochs is not None else None,
        backbone_epochs=int(backbone_epochs) if backbone_epochs is not None else None,
    )


@dataclass
class DFPLClientConfig:
    """Hyperparameters for DFPL prototype learning on the client."""

    lambda_proto: float = 0.1
    normalize_prototypes: bool = False
    loss_type: str = "mse"


def parse_dfpl_client_config(data: dict[str, Any]) -> DFPLClientConfig:
    """Parses DFPL client configuration fields with defaults."""
    lambda_proto = data.get("lambda_proto", data.get("lambda", 0.1))
    normalize_prototypes = data.get("normalize_prototypes", False)
    loss_type = data.get("loss_type", "mse")
    return DFPLClientConfig(
        lambda_proto=float(lambda_proto) if lambda_proto is not None else 0.1,
        normalize_prototypes=bool(normalize_prototypes),
        loss_type=str(loss_type) if loss_type is not None else "mse",
    )


@dataclass
class ClientConfig:
    """Complete configuration specification for an individual client node."""

    node_id: str = "client_1"
    server_address: str = "127.0.0.1:50051"
    client_host: str = "127.0.0.1"
    advertise_host: str | None = None
    client_port: int | None = 0
    algorithm: str = "fedavg"
    model: ModelConfig = field(default_factory=ModelConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    fedprox: FedProxClientConfig = field(default_factory=FedProxClientConfig)
    ditto: DittoClientConfig = field(default_factory=DittoClientConfig)
    perfedavg: PerFedAvgClientConfig = field(default_factory=PerFedAvgClientConfig)
    pfedgraph: PFedGraphClientConfig = field(default_factory=PFedGraphClientConfig)
    dfedpgp: DFedPGPClientConfig = field(default_factory=DFedPGPClientConfig)
    dfpl: DFPLClientConfig = field(default_factory=DFPLClientConfig)


def load_client_config(
    config_path: str | Path,
    node_id: str | None = None,
    client_id: int | None = None,
    num_clients: int | None = None,
) -> ClientConfig:
    """Loads a ClientConfig from a YAML file with optional runtime overrides.

    Args:
        config_path: Path to the YAML configuration file.
        node_id: Optional node ID override. If None and not in YAML, defaults to f"client_{client_id}".
        client_id: Optional client partition index override.
        num_clients: Optional total participating clients override.

    Returns:
        Populated ClientConfig instance.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Client config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    raw_algo = data.get("algorithm")
    raw_base = data.get("baseline")
    if (
        raw_algo is not None
        and raw_base is not None
        and str(raw_algo).strip().lower() != str(raw_base).strip().lower()
    ):
        raise ValueError(
            f"Conflicting algorithm specifications: algorithm='{raw_algo}' vs baseline='{raw_base}'"
        )
    algo = str(raw_algo or raw_base or "fedavg").strip().lower()

    opt_data = data.get("training", {}).get("optimizer", {})
    optimizer_cfg = OptimizerConfig(
        name=opt_data.get("name", "sgd"),
        momentum=float(opt_data.get("momentum", 0.9)),
        weight_decay=float(opt_data.get("weight_decay", 0.0)),
    )

    training_data = data.get("training", {})
    device_val = training_data.get("device")
    if device_val is None:
        device_val = data.get("device", "cpu")
    training_cfg = TrainingConfig(
        learning_rate=float(training_data.get("learning_rate", 0.01)),
        loss=training_data.get("loss", "cross_entropy"),
        optimizer=optimizer_cfg,
        device=str(device_val),
    )

    model_data = data.get("model", {})
    raw_num_classes = model_data.get("num_classes")
    model_cfg = ModelConfig(
        name=model_data.get("name", "simple_cnn"),
        seed=model_data.get("seed"),
        num_classes=int(raw_num_classes) if raw_num_classes is not None else None,
    )

    dataset_data = data.get("dataset", {})
    effective_client_id = (
        client_id if client_id is not None else int(dataset_data.get("client_id", 0))
    )
    if num_clients is not None:
        effective_num_clients = int(num_clients)
    elif dataset_data.get("num_clients") is not None:
        effective_num_clients = int(dataset_data["num_clients"])
    elif data.get("num_clients") is not None:
        effective_num_clients = int(data["num_clients"])
    else:
        effective_num_clients = 3

    if dataset_data.get("seed") is not None:
        effective_seed = dataset_data["seed"]
    elif data.get("seed") is not None:
        effective_seed = data["seed"]
    else:
        effective_seed = 42

    dataset_cfg = DatasetConfig(
        name=dataset_data.get("name", "cifar10"),
        batch_size=int(dataset_data.get("batch_size", 32)),
        client_id=effective_client_id,
        num_clients=effective_num_clients,
        partition=dataset_data.get("partition", "dirichlet"),
        alpha=float(dataset_data.get("alpha", 0.5)),
        data_dir=dataset_data.get("data_dir", "./data"),
        seed=effective_seed,
        val_ratio=float(dataset_data.get("val_ratio", 0.2)),
    )

    if node_id is not None:
        effective_node_id = str(node_id)
    elif data.get("node_id") is not None:
        effective_node_id = str(data["node_id"])
    else:
        effective_node_id = f"client_{effective_client_id}"

    fedprox_data = data.get("fedprox", {}) or data.get("baselines", {}).get("fedprox", {})
    fedprox_cfg = FedProxClientConfig(mu=float(fedprox_data.get("mu", 0.01)))

    ditto_data = data.get("ditto", {}) or data.get("baselines", {}).get("ditto", {})
    ditto_cfg = DittoClientConfig(
        lambda_penalty=float(ditto_data.get("lambda_penalty", ditto_data.get("lambda", 0.1))),
        personalized_epochs=int(ditto_data.get("personalized_epochs", 1)),
    )

    perfedavg_data = (
        data.get("perfedavg", {})
        or data.get("baselines", {}).get("perfedavg", {})
        or data.get("baselines", {}).get("per_fedavg", {})
    )
    perfedavg_cfg = PerFedAvgClientConfig(
        alpha_lr=float(perfedavg_data.get("alpha_lr", perfedavg_data.get("alpha", 0.01))),
        beta_lr=float(perfedavg_data.get("beta_lr", perfedavg_data.get("beta", 0.005))),
        outer_momentum=float(perfedavg_data.get("outer_momentum", 0.0)),
    )

    pfedgraph_data = data.get("pfedgraph", {}) or data.get("baselines", {}).get("pfedgraph", {})
    pfedgraph_cfg = PFedGraphClientConfig(
        alpha=float(pfedgraph_data.get("alpha", 0.1)),
        lam=float(pfedgraph_data.get("lam", pfedgraph_data.get("lambda", 0.01))),
    )

    dfedpgp_data = data.get("dfedpgp") or (data.get("baselines") or {}).get("dfedpgp") or {}
    dfedpgp_cfg = parse_dfedpgp_client_config(dfedpgp_data)

    dfpl_data = data.get("dfpl") or (data.get("baselines") or {}).get("dfpl") or {}
    dfpl_cfg = parse_dfpl_client_config(dfpl_data)

    return ClientConfig(
        node_id=effective_node_id,
        server_address=str(data.get("server_address", "127.0.0.1:50051")),
        client_host=str(data.get("client_host", "127.0.0.1")),
        advertise_host=data.get("advertise_host"),
        client_port=data.get("client_port", 0),
        algorithm=algo,
        model=model_cfg,
        dataset=dataset_cfg,
        training=training_cfg,
        fedprox=fedprox_cfg,
        ditto=ditto_cfg,
        perfedavg=perfedavg_cfg,
        pfedgraph=pfedgraph_cfg,
        dfedpgp=dfedpgp_cfg,
        dfpl=dfpl_cfg,
    )


def create_criterion(loss_name: str) -> nn.Module:
    """Instantiates a PyTorch loss function based on configuration name."""
    name = loss_name.lower().replace("_", "").replace("-", "")
    if name in ("crossentropy", "crossentropyloss", "ce"):
        return nn.CrossEntropyLoss()
    elif name in ("mse", "mseloss"):
        return nn.MSELoss()
    elif name in ("l1", "l1loss"):
        return nn.L1Loss()
    elif name in ("nll", "nllloss"):
        return nn.NLLLoss()
    else:
        logger.warning("Unrecognized loss '%s'; defaulting to CrossEntropyLoss", loss_name)
        return nn.CrossEntropyLoss()


def create_optimizer_factory(
    opt_cfg: OptimizerConfig, lr: float
) -> Callable[[Iterable[nn.Parameter]], Optimizer]:
    """Returns a callable factory producing an optimizer instance for model parameters."""
    opt_name = opt_cfg.name.lower()
    if opt_name == "sgd":
        return lambda params: torch.optim.SGD(
            params, lr=lr, momentum=opt_cfg.momentum, weight_decay=opt_cfg.weight_decay
        )
    elif opt_name == "adam":
        return lambda params: torch.optim.Adam(
            params, lr=lr, weight_decay=opt_cfg.weight_decay
        )
    elif opt_name == "adamw":
        return lambda params: torch.optim.AdamW(
            params, lr=lr, weight_decay=opt_cfg.weight_decay
        )
    else:
        logger.warning("Unrecognized optimizer '%s'; defaulting to SGD", opt_cfg.name)
        return lambda params: torch.optim.SGD(
            params, lr=lr, momentum=opt_cfg.momentum, weight_decay=opt_cfg.weight_decay
        )


def create_model(model_cfg: ModelConfig, dataset_name: str = "cifar10") -> nn.Module:
    """Instantiates model architecture according to configuration."""
    name = model_cfg.name.lower().replace("_", "").replace("-", "")
    num_classes = resolve_num_classes(dataset_name, model_cfg.num_classes)
    if name in ("simplecnn", "cnn"):
        return SimpleCNN(num_classes=num_classes, seed=model_cfg.seed)
    else:
        logger.warning("Unrecognized model '%s'; defaulting to SimpleCNN", model_cfg.name)
        return SimpleCNN(num_classes=num_classes, seed=model_cfg.seed)


def create_trainer(
    algorithm: str = "fedavg",
    mu: float = 0.01,
    lambda_penalty: float = 0.1,
    personalized_epochs: int = 1,
    alpha_lr: float = 0.01,
    beta_lr: float = 0.005,
    outer_momentum: float = 0.0,
    lr_backbone: float | None = None,
    lr_head: float | None = None,
    head_epochs: int | None = None,
    backbone_epochs: int | None = None,
    lambda_proto: float = 0.1,
    normalize_prototypes: bool = False,
    loss_type: str = "mse",
    **kwargs: Any,
) -> Any:
    """Factory creating a ClientTrainer instance according to the selected algorithm."""
    algo = algorithm.lower().strip()
    if algo in ("dfedpgp",):
        from src.baselines.dfedpgp.trainer import DFedPGPClientTrainer

        return DFedPGPClientTrainer(
            lr_backbone=lr_backbone,
            lr_head=lr_head,
            head_epochs=head_epochs,
            backbone_epochs=backbone_epochs,
        )
    elif algo in ("dfpl", "prototype"):
        from src.baselines.dfpl.trainer import DFPLClientTrainer

        return DFPLClientTrainer(
            lambda_proto=lambda_proto,
            normalize_prototypes=normalize_prototypes,
            loss_type=loss_type,
        )
    elif algo in ("pfedgraph", "graph"):
        from src.baselines.pfedgraph.trainer import PFedGraphClientTrainer

        return PFedGraphClientTrainer()
    elif algo in ("perfedavg", "per_fedavg", "per-fedavg", "fomaml"):
        from src.baselines.perfedavg.trainer import PerFedAvgClientTrainer

        return PerFedAvgClientTrainer(
            alpha_lr=alpha_lr,
            beta_lr=beta_lr,
            outer_momentum=outer_momentum,
        )
    elif algo in ("ditto",):
        from src.baselines.ditto.trainer import DittoClientTrainer

        return DittoClientTrainer(
            lambda_penalty=lambda_penalty,
            personalized_epochs=personalized_epochs,
        )
    elif algo in ("fedprox", "prox"):
        from src.baselines.fedprox.trainer import FedProxClientTrainer

        return FedProxClientTrainer(mu=mu)
    elif algo in ("fedavg", "avg"):
        from src.baselines.fedavg.trainer import FedAvgClientTrainer

        return FedAvgClientTrainer()
    elif algo in ("local_only", "local-only", "localonly"):
        from src.baselines.local_only.trainer import LocalOnlyClientTrainer

        return LocalOnlyClientTrainer()
    else:
        logger.warning(
            "Unrecognized algorithm '%s'; defaulting to FedAvgClientTrainer", algorithm
        )
        from src.baselines.fedavg.trainer import FedAvgClientTrainer

        return FedAvgClientTrainer()


def create_trainer_from_config(config: ClientConfig) -> ClientTrainer:
    """Instantiates a ClientTrainer using parameters configured in ClientConfig."""
    algorithm_name = getattr(config, "algorithm", "fedavg")
    fedprox_cfg = getattr(config, "fedprox", None)
    mu_val = getattr(fedprox_cfg, "mu", 0.01) if fedprox_cfg is not None else 0.01
    ditto_cfg = getattr(config, "ditto", None)
    lambda_val = (
        getattr(ditto_cfg, "lambda_penalty", 0.1) if ditto_cfg is not None else 0.1
    )
    pers_epochs = (
        getattr(ditto_cfg, "personalized_epochs", 1) if ditto_cfg is not None else 1
    )
    perfedavg_cfg = getattr(config, "perfedavg", None)
    alpha_val = (
        getattr(perfedavg_cfg, "alpha_lr", 0.01) if perfedavg_cfg is not None else 0.01
    )
    beta_val = (
        getattr(perfedavg_cfg, "beta_lr", 0.005) if perfedavg_cfg is not None else 0.005
    )
    outer_momentum_val = (
        getattr(perfedavg_cfg, "outer_momentum", 0.0) if perfedavg_cfg is not None else 0.0
    )
    dfedpgp_cfg = getattr(config, "dfedpgp", None)
    dfpl_cfg = getattr(config, "dfpl", None)
    return create_trainer(
        algorithm=algorithm_name,
        mu=mu_val,
        lambda_penalty=lambda_val,
        personalized_epochs=pers_epochs,
        alpha_lr=alpha_val,
        beta_lr=beta_val,
        outer_momentum=outer_momentum_val,
        lr_backbone=getattr(dfedpgp_cfg, "lr_backbone", None),
        lr_head=getattr(dfedpgp_cfg, "lr_head", None),
        head_epochs=getattr(dfedpgp_cfg, "head_epochs", None),
        backbone_epochs=getattr(dfedpgp_cfg, "backbone_epochs", None),
        lambda_proto=getattr(dfpl_cfg, "lambda_proto", 0.1) if dfpl_cfg is not None else 0.1,
        normalize_prototypes=getattr(dfpl_cfg, "normalize_prototypes", False)
        if dfpl_cfg is not None
        else False,
        loss_type=getattr(dfpl_cfg, "loss_type", "mse") if dfpl_cfg is not None else "mse",
    )


def create_client_node(
    config: ClientConfig | str | Path,
    load_dataset: bool = True,
    client_id: int | None = None,
    num_clients: int | None = None,
    node_id: str | None = None,
    fed_dataset: Any | None = None,
    trainer: Any | None = None,
) -> Node:
    """Instantiates and configures a Node from a ClientConfig or YAML file path.

    Args:
        config: ClientConfig instance or path to a YAML configuration file.
        load_dataset: If True, uses fl_data_generator to download/load the client partition.
        client_id: Optional client partition index override.
        num_clients: Optional total participating clients override.
        node_id: Optional node identifier override.
        fed_dataset: Optional pre-initialized FederatedDataset to avoid re-partitioning.

    Returns:
        Ready-to-run Node instance with train and local validation DataLoaders.
    """
    if isinstance(config, (str, Path)):
        config = load_client_config(
            config, node_id=node_id, client_id=client_id, num_clients=num_clients
        )
    elif client_id is not None:
        config.dataset.client_id = client_id
        if num_clients is not None:
            config.dataset.num_clients = num_clients
        if node_id is not None:
            config.node_id = node_id

    # 0. Resolve Device
    config.training.device = resolve_device(config.training.device)

    # 1. Model
    model = create_model(config.model, dataset_name=config.dataset.name)

    # 2. Loss Criterion & Optimizer
    criterion = create_criterion(config.training.loss)
    optimizer_fn = create_optimizer_factory(
        config.training.optimizer, config.training.learning_rate
    )

    # 3. Dataset & Local Train/Validation Split
    data_loader = None
    test_loader = None
    if fed_dataset is not None:
        if config.dataset.val_ratio > 0.0 and hasattr(fed_dataset, "get_client_dataset"):
            client_ds = fed_dataset.get_client_dataset(config.dataset.client_id)
            if len(client_ds) > 1:
                val_len = max(1, int(len(client_ds) * config.dataset.val_ratio))
                train_len = len(client_ds) - val_len
                train_ds, val_ds = torch.utils.data.random_split(
                    client_ds,
                    [train_len, val_len],
                    generator=torch.Generator().manual_seed(config.dataset.seed or 42),
                )
                shuffle_base = (
                    config.dataset.shuffle_seed
                    if config.dataset.shuffle_seed is not None
                    else (config.dataset.seed or 42)
                )
                train_gen = torch.Generator().manual_seed(
                    int(shuffle_base) + int(config.dataset.client_id)
                )
                data_loader = DataLoader(
                    train_ds,
                    batch_size=config.dataset.batch_size,
                    shuffle=True,
                    generator=train_gen,
                )
                test_loader = DataLoader(
                    val_ds, batch_size=config.dataset.batch_size, shuffle=False
                )
            else:
                data_loader = fed_dataset.get_client_dataloader(
                    client_id=config.dataset.client_id,
                    batch_size=config.dataset.batch_size,
                    shuffle=True,
                )
        else:
            data_loader = fed_dataset.get_client_dataloader(
                client_id=config.dataset.client_id,
                batch_size=config.dataset.batch_size,
                shuffle=True,
            )
    elif load_dataset:
        try:
            from fl_data_generator import FederatedDataset

            from src.datasets.transforms import get_default_transform

            transform = get_default_transform(config.dataset.name)
            fed_ds = FederatedDataset(
                dataset=config.dataset.name,
                data_dir=config.dataset.data_dir,
                num_clients=config.dataset.num_clients,
                partition=config.dataset.partition,
                alpha=config.dataset.alpha,
                seed=config.dataset.seed,
                transform=transform,
            )
            if config.dataset.val_ratio > 0.0 and hasattr(fed_ds, "get_client_dataset"):
                client_ds = fed_ds.get_client_dataset(config.dataset.client_id)
                if len(client_ds) > 1:
                    val_len = max(1, int(len(client_ds) * config.dataset.val_ratio))
                    train_len = len(client_ds) - val_len
                    train_ds, val_ds = torch.utils.data.random_split(
                        client_ds,
                        [train_len, val_len],
                        generator=torch.Generator().manual_seed(config.dataset.seed or 42),
                    )
                    shuffle_base = (
                        config.dataset.shuffle_seed
                        if config.dataset.shuffle_seed is not None
                        else (config.dataset.seed or 42)
                    )
                    train_gen = torch.Generator().manual_seed(
                        int(shuffle_base) + int(config.dataset.client_id)
                    )
                    data_loader = DataLoader(
                        train_ds,
                        batch_size=config.dataset.batch_size,
                        shuffle=True,
                        generator=train_gen,
                    )
                    test_loader = DataLoader(
                        val_ds, batch_size=config.dataset.batch_size, shuffle=False
                    )
                else:
                    data_loader = fed_ds.get_client_dataloader(
                        client_id=config.dataset.client_id,
                        batch_size=config.dataset.batch_size,
                        shuffle=True,
                    )
            else:
                data_loader = fed_ds.get_client_dataloader(
                    client_id=config.dataset.client_id,
                    batch_size=config.dataset.batch_size,
                    shuffle=True,
                )
            logger.info(
                "Loaded %s dataset partition for client %d (%d train batches, %s test batches)",
                config.dataset.name,
                config.dataset.client_id,
                len(data_loader),
                len(test_loader) if test_loader is not None else 0,
            )
        except Exception as e:
            logger.error("Failed to load dataset with fl_data_generator: %s", e)
            raise

    # 4. Trainer Factory
    trainer_instance = trainer
    if trainer_instance is None:
        trainer_instance = create_trainer_from_config(config)

    # 5. Transport
    transport = None
    if config.server_address:
        transport = FederatedClient(target=config.server_address)

    # 6. Build and return Node
    return Node(
        node_id=config.node_id,
        data=data_loader,
        test_data=test_loader,
        model=model,
        transport=transport,
        criterion=criterion,
        optimizer_fn=optimizer_fn,
        lr=config.training.learning_rate,
        device=config.training.device,
        host=config.client_host,
        port=config.client_port,
        advertise_host=config.advertise_host,
        trainer=trainer_instance,
    )
