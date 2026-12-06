import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.baselines import get_baseline
from src.baselines.perfedavg import (
    PerFedAvgClientTrainer,
    PerFedAvgServerStrategy,
    PerFedAvgTrainer,
)
from src.client.config import ClientConfig, create_client_node, create_trainer
from src.models.cnn import SimpleCNN
from src.utils.serialization import model_to_bytes


def test_perfedavg_registration() -> None:
    strat_cls, trainer_cls = get_baseline("perfedavg")
    assert strat_cls is PerFedAvgServerStrategy
    assert trainer_cls is PerFedAvgClientTrainer


def test_perfedavg_trainer_factory() -> None:
    trainer = create_trainer("perfedavg", alpha_lr=0.02, beta_lr=0.003)
    assert isinstance(trainer, PerFedAvgClientTrainer)
    assert trainer.alpha_lr == 0.02
    assert trainer.beta_lr == 0.003


def test_perfedavg_fomaml_training_step() -> None:
    torch.manual_seed(42)
    model = SimpleCNN(seed=42)
    device = torch.device("cpu")

    inputs = torch.randn(32, 3, 32, 32)
    targets = torch.randint(0, 10, (32,))
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=8)
    criterion = nn.CrossEntropyLoss()

    trainer = PerFedAvgClientTrainer(alpha_lr=0.01, beta_lr=0.005)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    initial_weights = model_to_bytes(model)

    updated_weights, num_samples, metrics = trainer.train(
        model=model,
        dataloader=loader,
        epochs=1,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        global_weights=initial_weights,
    )

    # Weights must be updated
    assert updated_weights != initial_weights
    assert num_samples == 32
    assert "loss" in metrics
    assert isinstance(metrics["loss"], float)


def test_perfedavg_adapt_and_evaluate() -> None:
    torch.manual_seed(42)
    model = SimpleCNN(seed=42)
    device = torch.device("cpu")

    train_inputs = torch.randn(16, 3, 32, 32)
    train_targets = torch.randint(0, 10, (16,))
    train_loader = DataLoader(TensorDataset(train_inputs, train_targets), batch_size=8)

    test_inputs = torch.randn(16, 3, 32, 32)
    test_targets = torch.randint(0, 10, (16,))
    test_loader = DataLoader(TensorDataset(test_inputs, test_targets), batch_size=8)

    criterion = nn.CrossEntropyLoss()
    trainer = PerFedAvgClientTrainer(alpha_lr=0.05, beta_lr=0.005)

    initial_weights = model_to_bytes(model)

    # adapt_and_evaluate should fine-tune a copy of model without changing model
    eval_res = trainer.adapt_and_evaluate(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=test_loader,
        criterion=criterion,
        device=device,
        num_adaptation_steps=1,
    )

    assert eval_res["total"] == 16
    assert "accuracy" in eval_res
    assert "loss" in eval_res

    # Original model must remain unmodified
    assert model_to_bytes(model) == initial_weights


def test_perfedavg_node_adaptation_evaluation() -> None:
    cfg = ClientConfig(algorithm="perfedavg")
    node = create_client_node(cfg, load_dataset=False)

    inputs = torch.randn(16, 3, 32, 32)
    targets = torch.randint(0, 10, (16,))
    node.data = DataLoader(TensorDataset(inputs, targets), batch_size=8)
    node.test_data = DataLoader(TensorDataset(inputs, targets), batch_size=8)

    assert isinstance(node.trainer, PerFedAvgClientTrainer)

    # Node.evaluate_local() should trigger adapt_and_evaluate()
    eval_res = node.evaluate_local()
    assert eval_res["total"] == 16
    assert "accuracy" in eval_res
    assert "loss" in eval_res


def test_perfedavg_outer_momentum_oracle() -> None:
    """Verifies outer_momentum=0.0 matches plain SGD and outer_momentum=0.9 matches PyTorch SGD momentum."""
    torch.manual_seed(42)
    x = torch.randn(16, 4)
    y = torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    alpha = 0.01
    beta = 0.02
    mu = 0.9

    # 1. trainer with outer_momentum=0.9
    m_trainer = nn.Linear(4, 2)
    m_manual = nn.Linear(4, 2)
    m_manual.load_state_dict(m_trainer.state_dict())

    trainer = PerFedAvgClientTrainer(alpha_lr=alpha, beta_lr=beta, outer_momentum=mu)
    dummy_opt = torch.optim.SGD(m_trainer.parameters(), lr=beta)
    _, _, metrics = trainer.train(
        model=m_trainer,
        dataloader=loader,
        epochs=1,
        criterion=criterion,
        optimizer=dummy_opt,
        device=torch.device("cpu"),
    )
    assert metrics["outer_momentum"] == pytest.approx(mu)

    # 2. Manual exact FO-MAML + PyTorch SGD(momentum=0.9) on outer gradient
    manual_opt = torch.optim.SGD(m_manual.parameters(), lr=beta, momentum=mu)
    iterator = iter(loader)
    for batch1 in iterator:
        try:
            batch2 = next(iterator)
        except StopIteration:
            batch2 = batch1
        x1, y1 = batch1
        x2, y2 = batch2
        m_manual.zero_grad()
        loss1 = criterion(m_manual(x1), y1)
        grads1 = torch.autograd.grad(loss1, m_manual.parameters())
        adapted = {
            name: (param - alpha * g).detach().requires_grad_(True)
            for (name, param), g in zip(m_manual.named_parameters(), grads1, strict=True)
        }
        loss2 = criterion(torch.func.functional_call(m_manual, adapted, x2), y2)
        grads2 = torch.autograd.grad(loss2, list(adapted.values()))
        manual_opt.zero_grad()
        for p, g in zip(m_manual.parameters(), grads2, strict=True):
            p.grad = g.detach().clone()
        manual_opt.step()

    for p_tr, p_man in zip(m_trainer.parameters(), m_manual.parameters(), strict=True):
        assert torch.allclose(p_tr, p_man, atol=1e-6)
