from __future__ import annotations

import argparse
import sys
import math
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mnist_sb.data import load_digit_subset
from mnist_sb.latent import PCACodec, fit_pca


def _parse_digits(text: str) -> list[int]:
    digits = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        digits.append(int(part))
    if not digits:
        raise argparse.ArgumentTypeError("digits must be a comma-separated list, e.g. 3,8")
    for digit in digits:
        if digit < 0 or digit > 9:
            raise argparse.ArgumentTypeError(f"digit must be in [0,9], got {digit}")
    return digits


def main() -> int:
    parser = argparse.ArgumentParser(description="Show original vs PCA reconstruction for MNIST.")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Pickle file saved by scripts/fit_pca.py (optional; if omitted, fits PCA on the fly)",
    )
    parser.add_argument(
        "--digits",
        type=_parse_digits,
        default=_parse_digits("3,8"),
        help='Comma-separated digits used for sampling, e.g. "3,8"',
    )
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=32, help="Latent dimension (used when fitting without --model)")
    parser.add_argument(
        "--fit-n",
        type=int,
        default=2000,
        help="Number of samples used to fit PCA when --model is omitted",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=36,
        help="Number of images to visualize (default: 36)",
    )
    parser.add_argument(
        "--pairs",
        type=int,
        default=None,
        help="Deprecated alias for --n",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/recon.png"))
    args = parser.parse_args()

    if args.pairs is not None and args.n == 36:
        args.n = args.pairs

    if args.n <= 0:
        raise SystemExit("--n must be positive")
    if args.k <= 0:
        raise SystemExit("--k must be positive")
    if args.fit_n <= 0:
        raise SystemExit("--fit-n must be positive")

    if args.model is None:
        per_digit_fit = [args.fit_n // len(args.digits)] * len(args.digits)
        for i in range(args.fit_n % len(args.digits)):
            per_digit_fit[i] += 1

        x_fit_parts = []
        for digit, n_i in zip(args.digits, per_digit_fit):
            images, _labels = load_digit_subset(
                digit=digit,
                n=n_i,
                split="train",
                seed=args.seed + 10_000 + digit,
            )
            x_fit_parts.append(
                images.reshape(images.shape[0], -1).cpu().numpy().astype(np.float32, copy=False)
            )
        x_fit = np.concatenate(x_fit_parts, axis=0)
        codec = fit_pca(x_fit, k=args.k, seed=args.seed)
    else:
        codec = PCACodec.load(args.model)

    rng = np.random.default_rng(args.seed)
    per_digit = [args.n // len(args.digits)] * len(args.digits)
    for i in range(args.n % len(args.digits)):
        per_digit[i] += 1

    xs = []
    for digit, n_i in zip(args.digits, per_digit):
        images, _labels = load_digit_subset(digit=digit, n=n_i, split=args.split, seed=args.seed + 100 + digit)
        x = images.reshape(images.shape[0], -1).cpu().numpy().astype(np.float32, copy=False)
        xs.append(x)
    x_all = np.concatenate(xs, axis=0)
    rng.shuffle(x_all, axis=0)

    z = codec.encode(x_all)
    x_hat = codec.decode(z)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = int(math.ceil(math.sqrt(args.n)))
    rows = int(math.ceil(args.n / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 1.2, rows * 2.4))
    axes = np.array(axes).reshape(rows * 2, cols)

    for i in range(rows * 2 * cols):
        r, c = divmod(i, cols)
        axes[r, c].axis("off")

    for i in range(args.n):
        r, c = divmod(i, cols)
        axes[r, c].imshow(x_all[i].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        axes[r + rows, c].imshow(x_hat[i].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)

    axes[0, 0].set_title("original", fontsize=10, loc="left")
    axes[rows, 0].set_title("recon", fontsize=10, loc="left")
    fig.tight_layout(pad=0.2)
    fig.savefig(args.out, dpi=200)
    plt.close(fig)

    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
