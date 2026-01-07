from __future__ import annotations


def sinkhorn(a, b, c, eps: float, n_iters: int):
    """Compute entropic OT coupling via Sinkhorn-Knopp in log-domain.

    Args:
        a: (n,) non-negative probability vector summing to 1.
        b: (m,) non-negative probability vector summing to 1.
        c: (n, m) cost matrix.
        eps: Entropic regularization strength (> 0).
        n_iters: Number of Sinkhorn iterations (> 0).

    Returns:
        P: (n, m) coupling matrix with row/col sums approximately equal to a/b.
    """
    if eps <= 0:
        raise ValueError(f"eps must be > 0, got {eps!r}")
    if not isinstance(n_iters, int) or n_iters <= 0:
        raise ValueError(f"n_iters must be a positive int, got {n_iters!r}")

    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependencies. Install with: pip install -r requirements.txt"
        ) from exc

    a = torch.as_tensor(a)
    b = torch.as_tensor(b)
    c = torch.as_tensor(c)

    if a.ndim != 1 or b.ndim != 1 or c.ndim != 2:
        raise ValueError(f"Expected a (n,), b (m,), c (n,m); got {a.shape}, {b.shape}, {c.shape}")
    if c.shape != (a.shape[0], b.shape[0]):
        raise ValueError(f"c shape must be {(a.shape[0], b.shape[0])}, got {tuple(c.shape)}")

    dtype = torch.float32 if c.dtype not in (torch.float32, torch.float64) else c.dtype
    device = c.device
    a = a.to(device=device, dtype=dtype)
    b = b.to(device=device, dtype=dtype)
    c = c.to(device=device, dtype=dtype)

    tiny = torch.finfo(dtype).tiny
    if torch.any(a < 0) or torch.any(b < 0):
        raise ValueError("a and b must be non-negative")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all() or not torch.isfinite(c).all():
        raise ValueError("a, b, and c must be finite")

    a = a / a.sum().clamp_min(tiny)
    b = b / b.sum().clamp_min(tiny)

    log_a = torch.log(a.clamp_min(tiny))
    log_b = torch.log(b.clamp_min(tiny))

    k = (-c / float(eps)).to(dtype=dtype)
    k = k - k.max()  # constant shift for numerical stability; does not change the solution

    log_u = torch.zeros_like(a)
    log_v = torch.zeros_like(b)

    for _ in range(n_iters):
        log_u = log_a - torch.logsumexp(k + log_v[None, :], dim=1)
        log_v = log_b - torch.logsumexp(k + log_u[:, None], dim=0)

    log_p = log_u[:, None] + k + log_v[None, :]
    p = torch.exp(log_p)
    return p


def check_marginals(p, a, b, tol: float = 1e-2) -> bool:
    """Return True if P's marginals match a/b within tolerance."""
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependencies. Install with: pip install -r requirements.txt"
        ) from exc

    p = torch.as_tensor(p)
    a = torch.as_tensor(a, device=p.device, dtype=p.dtype)
    b = torch.as_tensor(b, device=p.device, dtype=p.dtype)
    row_err = (p.sum(dim=1) - a).abs().max()
    col_err = (p.sum(dim=0) - b).abs().max()
    return bool((row_err <= tol) and (col_err <= tol))

