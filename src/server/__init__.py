from typing import Any

__all__ = [
    "FederatedServer",
    "FederatedServerServicer",
    "dispatch_round",
    "fedavg_bytes",
    "fedavg_vectors",
]


def __getattr__(name: str) -> Any:
    if name == "FederatedServer":
        from src.server.server import FederatedServer

        return FederatedServer
    if name == "FederatedServerServicer":
        from src.server.service import FederatedServerServicer

        return FederatedServerServicer
    if name == "dispatch_round":
        from src.server.dispatch import dispatch_round

        return dispatch_round
    if name in ("fedavg_bytes", "fedavg_vectors"):
        from src.server import aggregation

        return getattr(aggregation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
