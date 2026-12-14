FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir grpcio>=1.50.0 grpcio-tools>=1.50.0 pyyaml>=6.0

COPY src/p2p /app/src/p2p
RUN touch /app/src/__init__.py

ENTRYPOINT ["python", "-m", "src.p2p.cli"]
CMD ["--help"]
