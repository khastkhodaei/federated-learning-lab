from typing import Any

__all__ = [
    "ClientConfig",
    "ClientNodeServicer",
    "Node",
    "create_client_node",
    "create_trainer_from_config",
    "load_client_config",
]


def __getattr__(name: str) -> Any:
    if name in ("ClientConfig", "create_client_node", "create_trainer_from_config", "load_client_config"):
        from src.client import config

        return getattr(config, name)
    if name == "Node":
        from src.client.node import Node

        return Node
    if name == "ClientNodeServicer":
        from src.client.service import ClientNodeServicer

        return ClientNodeServicer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
