"""Shared gRPC channel and server configuration options."""

DEFAULT_MAX_MESSAGE_BYTES: int = 128 * 1024 * 1024


def build_grpc_options(
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
) -> list[tuple[str, int]]:
    """Returns symmetric send/receive gRPC message size options."""
    if max_message_bytes <= 0:
        raise ValueError(
            f"max_message_bytes must be positive, got {max_message_bytes}."
        )
    return [
        ("grpc.max_send_message_length", int(max_message_bytes)),
        ("grpc.max_receive_message_length", int(max_message_bytes)),
    ]
