from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mnist_sb.data import load_digit_subset
from mnist_sb.latent import fit_pca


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
    parser = argparse.ArgumentParser(description="Fit a PCA model on MNIST digits and save it.")
    parser.add_argument(
        "--digits",
        type=_parse_digits,
        default=_parse_digits("3,8"),
        help='Comma-separated digits, e.g. "3,8"',
    )
    parser.add_argument("--n", type=int, default=2000, help="Total number of samples")
    parser.add_argument("--k", type=int, default=32, help="Latent dimension")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output pickle path (default: outputs/pca_digits-..._n..._k....pkl)",
    )
    args = parser.parse_args()

    if args.n <= 0:
        raise SystemExit("--n must be positive")
    if args.k <= 0:
        raise SystemExit("--k must be positive")

    per_digit = [args.n // len(args.digits)] * len(args.digits)
    for i in range(args.n % len(args.digits)):
        per_digit[i] += 1

    xs = []
    for digit, n_i in zip(args.digits, per_digit):
        images, _labels = load_digit_subset(digit=digit, n=n_i, split=args.split, seed=args.seed + digit)
        x = images.reshape(images.shape[0], -1).cpu().numpy().astype(np.float32, copy=False)
        xs.append(x)

    x_all = np.concatenate(xs, axis=0)
    codec = fit_pca(x_all, k=args.k, seed=args.seed)

    if args.out is None:
        digits_text = "-".join(str(d) for d in args.digits)
        args.out = Path(f"outputs/pca_digits-{digits_text}_n{args.n}_k{args.k}.pkl")
    codec.save(args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
