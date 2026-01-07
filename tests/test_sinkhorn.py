import pytest


def test_sinkhorn_matches_marginals() -> None:
    torch = pytest.importorskip("torch")

    from mnist_sb.sinkhorn import sinkhorn

    n, m = 9, 11
    a = torch.full((n,), 1.0 / n)
    b = torch.full((m,), 1.0 / m)
    c = torch.rand((n, m))

    p = sinkhorn(a, b, c, eps=0.1, n_iters=300)
    row_err = (p.sum(dim=1) - a).abs().max().item()
    col_err = (p.sum(dim=0) - b).abs().max().item()
    assert row_err < 1e-2
    assert col_err < 1e-2


def test_sinkhorn_extreme_eps_is_finite() -> None:
    torch = pytest.importorskip("torch")

    from mnist_sb.sinkhorn import sinkhorn

    n, m = 7, 8
    a = torch.full((n,), 1.0 / n)
    b = torch.full((m,), 1.0 / m)
    c = torch.rand((n, m)) * 10.0

    for eps in (1e-3, 100.0):
        p = sinkhorn(a, b, c, eps=eps, n_iters=300)
        assert torch.isfinite(p).all()

