import pytest


def test_barycentric_map_shapes_and_row_norm() -> None:
    torch = pytest.importorskip("torch")

    from mnist_sb.convert import barycentric_map

    n, m, k = 5, 7, 3
    zs = torch.randn(n, k)
    zt = torch.randn(m, k)

    p = torch.rand(n, m)
    p = p / p.sum(dim=1, keepdim=True)

    z_map = barycentric_map(zs, zt, p)
    assert z_map.shape == (n, k)
    assert torch.isfinite(z_map).all()

