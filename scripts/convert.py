from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mnist_sb.convert import convert_digits


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert MNIST digit A to look like digit B.")
    parser.add_argument("--src", type=int, required=True, help="Source digit (0..9)")
    parser.add_argument("--tgt", type=int, required=True, help="Target digit (0..9)")
    parser.add_argument("--n", type=int, default=256, help="Samples per digit (default: 256)")
    parser.add_argument("--k", type=int, default=32, help="PCA latent dimension (default: 32)")
    parser.add_argument("--eps", type=float, default=0.1, help="Sinkhorn epsilon (default: 0.1)")
    parser.add_argument("--iters", type=int, default=200, help="Sinkhorn iterations (default: 200)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path (optional)")
    args = parser.parse_args()

    out_path = convert_digits(
        src_digit=args.src,
        tgt_digit=args.tgt,
        n=args.n,
        k=args.k,
        eps=args.eps,
        iters=args.iters,
        seed=args.seed,
        out_path=args.out,
    )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

