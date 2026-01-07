from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional


def save_random_mnist_grid(
    output_path: Path,
    *,
    grid_size: int = 6,
    seed: Optional[int] = None,
) -> Path:
    """Save a random MNIST image grid to `output_path`."""

    try:
        import numpy as np
        from matplotlib import pyplot as plt
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependencies. Install with: pip install -r requirements.txt"
        ) from exc

    rng = np.random.default_rng(seed)

    dataset = datasets.MNIST(
        root=str(Path("data")),
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )

    count = grid_size * grid_size
    indices = rng.choice(len(dataset), size=count, replace=False)
    images = [dataset[int(i)][0].squeeze(0).numpy() for i in indices]

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size, grid_size))
    for axis, image in zip(axes.flat, images):
        axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
        axis.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.1)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Save a random MNIST grid image.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/mnist_grid.png"),
        help="Output image path (default: outputs/mnist_grid.png)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible sampling",
    )
    args = parser.parse_args()

    save_random_mnist_grid(args.out, seed=args.seed)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

