from __future__ import annotations

from pathlib import Path
from typing import Optional


def barycentric_map(zs, zt, p):
    """Compute barycentric projection in latent space.

    Args:
        zs: (n, k) source latents (unused except for shape validation).
        zt: (m, k) target latents.
        p: (n, m) coupling matrix.

    Returns:
        z_map: (n, k) mapped latents, where each source point is projected to a barycenter of targets.
    """
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependencies. Install with: pip install -r requirements.txt"
        ) from exc

    zs = torch.as_tensor(zs)
    zt = torch.as_tensor(zt, device=zs.device, dtype=zs.dtype)
    p = torch.as_tensor(p, device=zs.device, dtype=zs.dtype)

    if zs.ndim != 2 or zt.ndim != 2 or p.ndim != 2:
        raise ValueError(f"Expected zs (n,k), zt (m,k), p (n,m); got {zs.shape}, {zt.shape}, {p.shape}")
    if p.shape[0] != zs.shape[0] or p.shape[1] != zt.shape[0]:
        raise ValueError(f"p shape must be {(zs.shape[0], zt.shape[0])}, got {tuple(p.shape)}")
    if zs.shape[1] != zt.shape[1]:
        raise ValueError(f"Latent dims must match, got {zs.shape[1]} vs {zt.shape[1]}")

    tiny = torch.finfo(zs.dtype if zs.dtype.is_floating_point else torch.float32).tiny
    row_sum = p.sum(dim=1, keepdim=True).clamp_min(tiny)
    w = p / row_sum
    return w @ zt


def compute_conversion_latents(
    src_digit: int,
    tgt_digit: int,
    n: int,
    k: int,
    eps: float,
    iters: int,
    seed: int = 0,
):
    """Compute latent conversion (z0 -> z1) without saving images.

    Returns:
        codec: Fitted PCA codec.
        zs: (n, k) source latents (torch).
        z_map: (n, k) converted latents (torch).
        xs: (n, 784) source images flattened in [0, 1] (numpy float32).
    """
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive int, got {n!r}")
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive int, got {k!r}")

    import numpy as np
    import torch

    from mnist_sb.data import load_digit_subset
    from mnist_sb.latent import fit_pca
    from mnist_sb.sinkhorn import sinkhorn

    src_images, _ = load_digit_subset(digit=src_digit, n=n, split="train", seed=seed + 100 + src_digit)
    tgt_images, _ = load_digit_subset(digit=tgt_digit, n=n, split="train", seed=seed + 200 + tgt_digit)

    xs = src_images.reshape(n, -1).cpu().numpy().astype(np.float32, copy=False)
    xt = tgt_images.reshape(n, -1).cpu().numpy().astype(np.float32, copy=False)

    codec = fit_pca(np.concatenate([xs, xt], axis=0), k=k, seed=seed)
    zs = torch.from_numpy(codec.encode(xs))
    zt = torch.from_numpy(codec.encode(xt))

    c = torch.cdist(zs, zt).pow(2)
    a = torch.full((n,), 1.0 / n, dtype=zs.dtype)
    b = torch.full((n,), 1.0 / n, dtype=zs.dtype)
    p = sinkhorn(a, b, c, eps=eps, n_iters=iters)

    z_map = barycentric_map(zs, zt, p)
    return codec, zs, z_map, xs


def convert_digits(
    src_digit: int,
    tgt_digit: int,
    n: int,
    k: int,
    eps: float,
    iters: int,
    seed: int = 0,
    *,
    out_path: Optional[Path] = None,
) -> Path:
    """Convert MNIST digit A to look like digit B via PCA + Sinkhorn barycentric projection.

    Saves an image showing src (left) vs converted (right).
    """
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive int, got {n!r}")
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive int, got {k!r}")

    import numpy as np
    from matplotlib import pyplot as plt

    codec, zs, z_map, xs = compute_conversion_latents(
        src_digit=src_digit,
        tgt_digit=tgt_digit,
        n=n,
        k=k,
        eps=eps,
        iters=iters,
        seed=seed,
    )
    x_map = codec.decode(z_map.cpu().numpy().astype(np.float32, copy=False))

    if out_path is None:
        out_path = Path(f"outputs/convert_{src_digit}to{tgt_digit}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    show_n = min(n, 16)
    fig, axes = plt.subplots(show_n, 2, figsize=(4, show_n * 1.8))
    if show_n == 1:
        axes = np.array([axes])

    for i in range(show_n):
        axes[i, 0].imshow(xs[i].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        axes[i, 0].axis("off")
        axes[i, 1].imshow(x_map[i].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
        axes[i, 1].axis("off")

    axes[0, 0].set_title(f"src={src_digit}", fontsize=10)
    axes[0, 1].set_title(f"converted→{tgt_digit}", fontsize=10)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    return out_path
