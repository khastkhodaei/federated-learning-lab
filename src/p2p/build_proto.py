import subprocess
import sys


def compile_proto() -> None:
    """Compiles src/p2p/p2p.proto into Python gRPC stubs."""
    cmd = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        "-I.",
        "--python_out=.",
        "--grpc_python_out=.",
        "src/p2p/p2p.proto",
    ]
    subprocess.check_call(cmd)


if __name__ == "__main__":
    compile_proto()
