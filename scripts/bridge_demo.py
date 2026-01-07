from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mnist_sb.bridge import sample_brownian_bridge
from mnist_sb.convert import compute_conversion_latents


def main() -> int:
    parser = argparse.ArgumentParser(description="Brownian bridge demo in PCA latent space.")
    parser.add_argument("--src", type=int, required=True, help="Source digit (0..9)")
    parser.add_argument("--tgt", type=int, required=True, help="Target digit (0..9)")
    parser.add_argument("--n", type=int, default=256, help="Samples per digit used for OT (default: 256)")
    parser.add_argument("--k", type=int, default=32, help="PCA latent dimension (default: 32)")
    parser.add_argument("--eps", type=float, default=0.1, help="Sinkhorn epsilon (default: 0.1)")
    parser.add_argument("--iters", type=int, default=200, help="Sinkhorn iterations (default: 200)")
    parser.add_argument("--T", type=int, default=12, help="Number of steps (default: 12)")
    parser.add_argument("--sigma", type=float, default=0.5, help="Bridge noise scale (default: 0.5)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path (optional)")
    args = parser.parse_args()

    codec, zs, z_map, _xs = compute_conversion_latents(
        src_digit=args.src,
        tgt_digit=args.tgt,
        n=args.n,
        k=args.k,
        eps=args.eps,
        iters=args.iters,
        seed=args.seed,
    )

    z0 = zs[0]
    z1 = z_map[0]
    path = sample_brownian_bridge(z0, z1, T=args.T, sigma=args.sigma, seed=args.seed)
    z_path = path[:, 0, :].cpu().numpy().astype(np.float32, copy=False)
    x_path = codec.decode(z_path)

    if args.out is None:
        args.out = Path(f"outputs/bridge_{args.src}to{args.tgt}.png")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, args.T + 1, figsize=((args.T + 1) * 1.2, 1.6))
    if args.T == 0:
        axes = [axes]
    for t in range(args.T + 1):
        axes[t].imshow(x_path[t].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        axes[t].axis("off")
        axes[t].set_title(f"t={t}", fontsize=8)
    fig.tight_layout(pad=0.2)
    fig.savefig(args.out, dpi=200)
    plt.close(fig)

    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
