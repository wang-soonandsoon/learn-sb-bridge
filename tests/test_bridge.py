import pytest


def test_brownian_bridge_endpoint_and_shape() -> None:
    torch = pytest.importorskip("torch")

    from mnist_sb.bridge import sample_brownian_bridge

    k = 5
    z0 = torch.zeros(k)
    z1 = torch.ones(k)
    path = sample_brownian_bridge(z0, z1, T=12, sigma=0.3, seed=0)
    assert path.shape == (13, 1, k)
    assert torch.isfinite(path).all()
    assert torch.allclose(path[0, 0], z0)
    assert torch.allclose(path[-1, 0], z1, atol=1e-6, rtol=0.0)


def test_brownian_bridge_sigma_zero_is_linear() -> None:
    torch = pytest.importorskip("torch")

    from mnist_sb.bridge import sample_brownian_bridge

    z0 = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    z1 = torch.tensor([[1.0, 3.0], [2.0, -1.0]])
    T = 4
    path = sample_brownian_bridge(z0, z1, T=T, sigma=0.0, seed=0)
    t = torch.linspace(0.0, 1.0, T + 1)[:, None, None]
    expected = z0[None, :, :] + t * (z1 - z0)[None, :, :]
    assert torch.allclose(path, expected, atol=1e-6, rtol=0.0)

