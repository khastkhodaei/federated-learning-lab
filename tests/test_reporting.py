import json
import re
import tempfile
from pathlib import Path

import pytest

from src.utils.reporting import (
    parse_client_message_metrics,
    resolve_run_reports_dir,
    save_baseline_report,
    save_config_snapshot,
)


def test_parse_client_message_metrics_json() -> None:
    msg = json.dumps({"loss": 1.4523, "accuracy": 0.65})
    metrics = parse_client_message_metrics(msg)
    assert metrics["loss"] == pytest.approx(1.4523)
    assert metrics["accuracy"] == pytest.approx(0.65)


def test_parse_client_message_metrics_text_fallback() -> None:
    msg = "Client finished round 1. loss=0.8765 epochs=2"
    metrics = parse_client_message_metrics(msg)
    assert metrics["loss"] == pytest.approx(0.8765)

    msg_empty = "Just a text message"
    assert parse_client_message_metrics(msg_empty) == {}


def test_save_baseline_report_creates_artifacts() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        round_history = [
            {
                "round": 1,
                "duration_seconds": 25.4,
                "total_samples": 50000,
                "weighted_loss": 2.15,
                "client_metrics": {
                    "client_0": {"samples": 25000, "loss": 2.20},
                    "client_1": {"samples": 25000, "loss": 2.10},
                },
            },
            {
                "round": 2,
                "duration_seconds": 24.8,
                "total_samples": 50000,
                "weighted_loss": 1.75,
                "client_metrics": {
                    "client_0": {"samples": 25000, "loss": 1.80},
                    "client_1": {"samples": 25000, "loss": 1.70},
                },
            },
        ]

        artifacts = save_baseline_report(
            baseline_name="fedavg",
            round_history=round_history,
            output_dir=tmp_dir,
        )

        target_dir = Path(tmp_dir) / "fedavg"
        assert target_dir.is_dir()

        json_path = target_dir / "fedavg_metrics.json"
        loss_plot_path = target_dir / "fedavg_loss_curve.png"
        duration_plot_path = target_dir / "fedavg_round_duration.png"

        assert json_path.is_file()
        assert loss_plot_path.is_file()
        assert duration_plot_path.is_file()

        assert artifacts["metrics_json"] == str(json_path)
        assert artifacts["loss_curve"] == str(loss_plot_path)
        assert artifacts["round_duration"] == str(duration_plot_path)

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["baseline"] == "fedavg"
        assert data["total_rounds"] == 2
        assert len(data["rounds"]) == 2
        assert data["rounds"][0]["weighted_loss"] == pytest.approx(2.15)


def test_save_baseline_report_supports_different_baselines() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        for baseline in ["fedavg", "fedprox", "scaffold"]:
            artifacts = save_baseline_report(
                baseline_name=baseline,
                round_history=[{"round": 1, "duration_seconds": 10.0, "total_samples": 100, "weighted_loss": 0.5}],
                output_dir=tmp_dir,
            )
            assert Path(artifacts["metrics_json"]).is_file()
            assert Path(artifacts["loss_curve"]).is_file()
            assert Path(artifacts["round_duration"]).is_file()
            assert (Path(tmp_dir) / baseline / f"{baseline}_metrics.json").is_file()
            assert (Path(tmp_dir) / baseline / f"{baseline}_loss_curve.png").is_file()
            assert (Path(tmp_dir) / baseline / f"{baseline}_round_duration.png").is_file()


def test_save_baseline_report_does_not_generate_training_curves() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        artifacts = save_baseline_report(
            baseline_name="fedavg",
            round_history=[{"round": 1, "duration_seconds": 1.0, "total_samples": 10, "weighted_loss": 0.5}],
            output_dir=tmp_dir,
        )
        assert "training_curves" not in artifacts
        assert not (Path(tmp_dir) / "fedavg" / "fedavg_training_curves.png").exists()


def test_save_baseline_report_records_configured_device_metadata(tmp_path: Path) -> None:
    """Verifies save_baseline_report records the configured compute device rather than hardcoding CPU."""
    import torch

    save_baseline_report(
        baseline_name="fedavg",
        round_history=[{"round": 1, "duration_seconds": 1.0, "total_samples": 10, "weighted_loss": 0.5}],
        output_dir=str(tmp_path / "cpu_out"),
        configured_device="cpu",
    )
    with open(tmp_path / "cpu_out" / "fedavg" / "fedavg_metrics.json", "r", encoding="utf-8") as f:
        cpu_data = json.load(f)
    assert cpu_data["hardware"].startswith("CPU")

    if torch.cuda.is_available():
        save_baseline_report(
            baseline_name="fedavg",
            round_history=[{"round": 1, "duration_seconds": 1.0, "total_samples": 10, "weighted_loss": 0.5}],
            output_dir=str(tmp_path / "cuda_out"),
            configured_device="cuda",
        )
        with open(tmp_path / "cuda_out" / "fedavg" / "fedavg_metrics.json", "r", encoding="utf-8") as f:
            cuda_data = json.load(f)
        assert cuda_data["hardware"].startswith("GPU")


def test_timestamped_run_dir_flat_layout_and_config_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies default 'reports' resolves to a timestamped dir with flat files and config_snapshot.yaml."""
    monkeypatch.chdir(tmp_path)
    src_cfg = tmp_path / "custom_config.yaml"
    src_cfg.write_text("seed: 42\ndataset:\n  alpha: 0.3\n", encoding="utf-8")

    run_dir = resolve_run_reports_dir("reports")
    assert run_dir.parent == Path("reports")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", run_dir.name)
    assert run_dir.is_dir()

    snap_path = Path(
        save_config_snapshot(run_dir, config_path=src_cfg, overrides={"num_clients": 20})
    )
    assert snap_path == run_dir / "config_snapshot.yaml"
    assert snap_path.is_file()
    snap_text = snap_path.read_text(encoding="utf-8")
    assert "alpha: 0.3" in snap_text
    assert "num_clients: 20" in snap_text

    # Calling resolve_run_reports_dir on the resolved run_dir returns it directly without nesting
    assert resolve_run_reports_dir(run_dir) == run_dir
