import pytest

from mnist_sb.data import load_digit_subset


class _FakeMNIST:
    def __init__(self, *, digit: int, total: int = 200, **_kwargs):
        import torch

        labels = torch.arange(total) % 10
        self.targets = labels
        self.data = torch.zeros((total, 28, 28), dtype=torch.uint8)
        self.data[labels == digit] = 255


def test_load_digit_subset_shapes_and_labels(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")
    import torchvision.datasets  # noqa: F401

    digit = 7
    monkeypatch.setattr(
        torchvision.datasets,
        "MNIST",
        lambda **kwargs: _FakeMNIST(digit=digit, total=300, **kwargs),
    )

    images, labels = load_digit_subset(digit=digit, n=25, split="train", seed=0)
    assert images.shape == (25, 1, 28, 28)
    assert labels.shape == (25,)
    assert torch.all(labels == digit)
