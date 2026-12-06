from typing import Callable, Optional
from torchvision import transforms


def resolve_num_classes(
    dataset_name: str, num_classes: Optional[int] = None
) -> int:
    """Resolves the target number of classification classes for a dataset.

    Args:
        dataset_name: Identifier of the dataset (e.g. 'cifar10', 'cifar100', 'mnist').
        num_classes: Optional explicit override; returned directly if provided.

    Returns:
        Number of classes (100 for CIFAR-100, 10 for CIFAR-10/MNIST/FashionMNIST).
    """
    if num_classes is not None:
        return int(num_classes)
    key = dataset_name.lower().strip().replace("-", "").replace("_", "")
    if key == "cifar100":
        return 100
    if key in ("cifar10", "mnist", "fashionmnist"):
        return 10
    raise ValueError(f"Unsupported dataset '{dataset_name}' for class-count resolution.")


def get_default_transform(dataset_name: str) -> Optional[Callable]:
    """Returns standard normalization and ToTensor transforms for torchvision datasets.

    Args:
        dataset_name: Identifier of the dataset (e.g. 'cifar10', 'cifar100', 'mnist').

    Returns:
        Compose transform or ToTensor callable.
    """
    key = dataset_name.lower().strip().replace("-", "").replace("_", "")
    if key == "cifar10":
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.2023, 0.1994, 0.2010),
                ),
            ]
        )
    elif key == "cifar100":
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.5071, 0.4867, 0.4408),
                    std=(0.2675, 0.2565, 0.2761),
                ),
            ]
        )
    elif key in ("mnist", "fashionmnist"):
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.1307,), std=(0.3081,)),
            ]
        )
    return transforms.ToTensor()
