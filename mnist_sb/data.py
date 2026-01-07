from __future__ import annotations


def load_digit_subset(
    digit: int,
    n: int,
    split: str = "train",
    seed: int = 0,
):
    """Load a random subset of MNIST for a single digit.

    Returns:
        images: Float tensor of shape (n, 1, 28, 28) in [0, 1].
        labels: Int64 tensor of shape (n,) where all values equal `digit`.
    """

    if not isinstance(digit, int) or not (0 <= digit <= 9):
        raise ValueError(f"digit must be an int in [0, 9], got {digit!r}")
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive int, got {n!r}")
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    try:
        import torch
        from torchvision import datasets
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependencies. Install with: pip install -r requirements.txt"
        ) from exc

    dataset = datasets.MNIST(
        root="data",
        train=(split == "train"),
        download=True,
    )

    targets = getattr(dataset, "targets", None)
    data = getattr(dataset, "data", None)
    if targets is None or data is None:  # pragma: no cover
        raise RuntimeError("Unexpected MNIST dataset object: missing .data/.targets")

    targets_tensor = torch.as_tensor(targets, dtype=torch.int64)
    indices = torch.nonzero(targets_tensor == digit, as_tuple=False).flatten()
    if indices.numel() < n:
        raise ValueError(
            f"Requested n={n} samples for digit={digit}, but only {indices.numel()} exist"
        )

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    chosen = indices[torch.randperm(indices.numel(), generator=generator)[:n]]

    data_tensor = torch.as_tensor(data)
    images = data_tensor[chosen].unsqueeze(1).to(dtype=torch.float32).div(255.0)
    labels = targets_tensor[chosen]
    return images, labels

