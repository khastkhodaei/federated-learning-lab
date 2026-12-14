from typing import Any

__all__ = [
    "model_to_vector",
    "vector_to_model",
    "vector_to_bytes",
    "bytes_to_vector",
    "model_to_bytes",
    "load_bytes_into_model",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from src.utils import serialization

        return getattr(serialization, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
