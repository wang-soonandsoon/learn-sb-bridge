from __future__ import annotations

from typing import Optional


def sample_brownian_bridge(z0, z1, T: int, sigma: float, seed: int = 0):
    """Sample a Brownian bridge path from z0 to z1 in T steps.

    Uses the discrete construction:
      1) Sample Brownian motion W_t on t in {0, 1/T, ..., 1}
      2) Condition to hit the endpoint:
         X_t = z0 + W_t + t * (z1 - z0 - W_1)

    Args:
        z0: (k,) or (batch, k) tensor/array.
        z1: (k,) or (batch, k) tensor/array.
        T: Number of steps; output has T+1 frames.
        sigma: Brownian motion scale (>= 0). Increments use sigma * sqrt(1/T).
        seed: RNG seed.

    Returns:
        path: (T+1, batch, k) tensor with path[0]=z0 and path[-1]=z1.
    """
    if not isinstance(T, int) or T <= 0:
        raise ValueError(f"T must be a positive int, got {T!r}")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma!r}")

    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependencies. Install with: pip install -r requirements.txt"
        ) from exc

    z0_t = torch.as_tensor(z0)
    z1_t = torch.as_tensor(z1, device=z0_t.device, dtype=z0_t.dtype)

    if z0_t.ndim == 1:
        z0_t = z0_t[None, :]
    if z1_t.ndim == 1:
        z1_t = z1_t[None, :]

    if z0_t.ndim != 2 or z1_t.ndim != 2 or z0_t.shape != z1_t.shape:
        raise ValueError(f"Expected z0 and z1 shapes (batch,k) matching; got {z0_t.shape} and {z1_t.shape}")

    if not z0_t.is_floating_point():
        z0_t = z0_t.to(dtype=torch.float32)
        z1_t = z1_t.to(dtype=torch.float32)

    batch, k = z0_t.shape
    dt = 1.0 / float(T)

    generator = torch.Generator(device=z0_t.device)
    generator.manual_seed(int(seed))

    if sigma == 0.0:
        w = torch.zeros((T + 1, batch, k), device=z0_t.device, dtype=z0_t.dtype)
    else:
        increments = torch.randn((T, batch, k), generator=generator, device=z0_t.device, dtype=z0_t.dtype)
        increments = increments * (float(sigma) * (dt**0.5))
        w = torch.zeros((T + 1, batch, k), device=z0_t.device, dtype=z0_t.dtype)
        w[1:] = torch.cumsum(increments, dim=0)

    w_1 = w[-1]  # (batch, k)
    t = torch.linspace(0.0, 1.0, T + 1, device=z0_t.device, dtype=z0_t.dtype)[:, None, None]
    path = z0_t[None, :, :] + w + t * (z1_t[None, :, :] - z0_t[None, :, :] - w_1[None, :, :])
    return path

