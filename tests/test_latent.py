import numpy as np
import pytest

from mnist_sb.latent import PCACodec, fit_pca


def test_pca_codec_shapes_and_clip(tmp_path) -> None:
    sklearn = pytest.importorskip("sklearn")
    assert sklearn is not None

    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 784)).astype(np.float32)
    x = np.clip(x, 0.0, 1.0).astype(np.float32)

    codec = fit_pca(x, k=8, seed=0)
    z = codec.encode(x)
    assert z.shape == (64, 8)
    assert z.dtype == np.float32

    x_hat = codec.decode(z)
    assert x_hat.shape == (64, 784)
    assert x_hat.dtype == np.float32
    assert float(x_hat.min()) >= 0.0
    assert float(x_hat.max()) <= 1.0

    path = tmp_path / "pca.pkl"
    codec.save(path)
    codec2 = PCACodec.load(path)
    z2 = codec2.encode(x)
    assert z2.shape == (64, 8)

