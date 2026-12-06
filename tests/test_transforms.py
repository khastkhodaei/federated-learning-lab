import pytest
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from src.datasets.transforms import get_default_transform, resolve_num_classes


class MockPilImageDataset(Dataset):
    """Mock dataset returning PIL Images, mimicking torchvision raw datasets."""

    def __init__(self, size: int = 10, transform=None):
        self.size = size
        self.transform = transform

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int):
        # Create 32x32 RGB PIL image
        img = Image.new("RGB", (32, 32), color=(idx * 10, idx * 20, idx * 5))
        label = idx % 10
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def test_dataloader_fails_without_transform() -> None:
    # Reproduces the exact error reported by user: PIL.Image cannot be collated
    raw_dataset = MockPilImageDataset(size=4, transform=None)
    loader = DataLoader(raw_dataset, batch_size=2)

    with pytest.raises(TypeError, match="default_collate: batch must contain tensors.*PIL\\.Image\\.Image"):
        for _ in loader:
            pass


def test_dataloader_succeeds_with_default_cifar_transform() -> None:
    transform = get_default_transform("cifar10")
    transformed_dataset = MockPilImageDataset(size=6, transform=transform)
    loader = DataLoader(transformed_dataset, batch_size=3)

    batches = list(loader)
    assert len(batches) == 2

    inputs, targets = batches[0]
    assert isinstance(inputs, torch.Tensor)
    assert inputs.shape == (3, 3, 32, 32)
    assert inputs.dtype == torch.float32
    assert isinstance(targets, torch.Tensor)
    assert targets.shape == (3,)


def test_cifar100_normalization_and_num_classes_resolution() -> None:
    """Verifies distinct CIFAR-100 normalization stats and automatic 100-class resolution."""
    assert resolve_num_classes("cifar10") == 10
    assert resolve_num_classes("cifar100") == 100
    assert resolve_num_classes("CIFAR-100") == 100
    assert resolve_num_classes("mnist") == 10
    assert resolve_num_classes("cifar10", num_classes=7) == 7

    t10 = get_default_transform("cifar10")
    t100 = get_default_transform("cifar100")
    assert t10 is not None and t100 is not None
    norm10 = t10.transforms[-1]
    norm100 = t100.transforms[-1]
    assert tuple(norm10.mean) == pytest.approx((0.4914, 0.4822, 0.4465))
    assert tuple(norm10.std) == pytest.approx((0.2023, 0.1994, 0.2010))
    assert tuple(norm100.mean) == pytest.approx((0.5071, 0.4867, 0.4408))
    assert tuple(norm100.std) == pytest.approx((0.2675, 0.2565, 0.2761))
