"""Unit tests for publication-grade accuracy and dispersion plot reporting."""

import tempfile
from pathlib import Path

from src.utils.reporting import save_baseline_report


def test_save_baseline_report_generates_accuracy_and_dispersion_plots() -> None:
    history = [
        {
            "round": 1,
            "weighted_loss": 1.25,
            "duration_seconds": 2.1,
            "global_test_accuracy": 0.42,
            "global_test_loss": 1.30,
            "mean_local_test_accuracy": 0.65,
            "std_local_test_accuracy": 0.08,
            "worst_10_local_accuracy": 0.50,
            "client_metrics": {
                "client_0": {"samples": 500, "test_accuracy": 0.70},
                "client_1": {"samples": 500, "test_accuracy": 0.60},
            },
        },
        {
            "round": 2,
            "weighted_loss": 0.85,
            "duration_seconds": 1.9,
            "global_test_accuracy": 0.58,
            "global_test_loss": 0.95,
            "mean_local_test_accuracy": 0.78,
            "std_local_test_accuracy": 0.05,
            "worst_10_local_accuracy": 0.70,
            "client_metrics": {
                "client_0": {"samples": 500, "test_accuracy": 0.82},
                "client_1": {"samples": 500, "test_accuracy": 0.74},
            },
        },
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        artifacts = save_baseline_report(
            baseline_name="fedavg",
            round_history=history,
            output_dir=tmp_dir,
        )

        assert "accuracy_curves" in artifacts
        assert "client_dispersion" in artifacts
        assert Path(artifacts["accuracy_curves"]).is_file()
        assert Path(artifacts["client_dispersion"]).is_file()
        assert Path(artifacts["loss_curve"]).is_file()
        assert Path(artifacts["round_duration"]).is_file()
        assert Path(artifacts["metrics_json"]).is_file()


def test_aggregate_client_round_metrics_preserves_node_id_order() -> None:
    """Shuffled TrainResponse arrival order must still emit metrics ordered by node_id."""
    from types import SimpleNamespace
    from src.utils.evaluation import aggregate_client_round_metrics

    shuffled = [
        SimpleNamespace(node_id="client_2", num_samples=10, success=True, message="loss=0.3;test_acc=0.9000"),
        SimpleNamespace(node_id="client_0", num_samples=10, success=True, message="loss=0.1;test_acc=0.1000"),
        SimpleNamespace(node_id="client_1", num_samples=10, success=True, message="loss=0.2;test_acc=0.5000"),
    ]
    agg = aggregate_client_round_metrics(shuffled, round_id=1)
    assert agg["client_metrics"]["client_0"]["test_accuracy"] == 0.1
    assert agg["client_metrics"]["client_1"]["test_accuracy"] == 0.5
    assert agg["client_metrics"]["client_2"]["test_accuracy"] == 0.9
    assert agg["client_accs"] == [0.1, 0.5, 0.9]
    assert agg["client_losses"] == [0.1, 0.2, 0.3]


def test_run_simulation_maps_per_client_accuracies_by_real_node_id(
    tmp_path: Path, monkeypatch
) -> None:
    """Shuffled or sparse responses in run_federated_simulation must map client_metrics by node_id."""
    import json
    from unittest.mock import patch
    from run_simulation import run_federated_simulation
    from src.transport.federated_pb2 import TrainResponse
    from src.models.cnn import SimpleCNN
    from src.utils.serialization import model_to_bytes

    dummy_w = model_to_bytes(SimpleCNN(seed=42))

    def _shuffled_dispatch(server, round_id, epochs=1, **kwargs):
        return [
            TrainResponse(
                node_id="client_2",
                num_samples=32,
                weights=dummy_w,
                success=True,
                message="loss=0.4;test_acc=0.8000",
            ),
            TrainResponse(
                node_id="client_0",
                num_samples=32,
                weights=dummy_w,
                success=True,
                message="loss=0.2;test_acc=0.2000",
            ),
        ]

    with patch("run_simulation.dispatch_round", side_effect=_shuffled_dispatch):
        res = run_federated_simulation(
            algorithm="fedavg",
            num_clients=3,
            rounds=1,
            epochs=1,
            device="cpu",
            seed=42,
            synthetic=True,
            reports_dir=tmp_path / "sim_order",
        )

    assert res["round_history"][0]["client_accuracies"] == [20.0, 80.0]
    metrics_data = json.loads(
        (tmp_path / "sim_order" / "fedavg" / "fedavg_metrics.json").read_text(encoding="utf-8")
    )
    c_metrics = metrics_data["rounds"][0]["client_metrics"]
    assert c_metrics["client_0"]["test_accuracy"] == 0.2
    assert c_metrics["client_2"]["test_accuracy"] == 0.8
    assert "client_1" not in c_metrics
