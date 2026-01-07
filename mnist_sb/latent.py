from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PCACodec:
    """PCA encoder/decoder for flattened MNIST images."""

    pca: Any
    k: int

    def encode(self, x):
        """Encode flattened images X (n, 784) -> latents Z (n, k)."""
        import numpy as np

        x = _validate_x(x)
        z = self.pca.transform(x).astype(np.float32, copy=False)
        if z.shape != (x.shape[0], self.k):
            raise RuntimeError(f"Unexpected latent shape: {z.shape}")
        return z

    def decode(self, z):
        """Decode latents Z (n, k) -> reconstructed images Xhat (n, 784) clipped to [0, 1]."""
        import numpy as np

        z = _validate_z(z, k=self.k)
        x_hat = self.pca.inverse_transform(z).astype(np.float32, copy=False)
        x_hat = np.clip(x_hat, 0.0, 1.0)
        if x_hat.shape != (z.shape[0], 784):
            raise RuntimeError(f"Unexpected decoded shape: {x_hat.shape}")
        return x_hat

    def save(self, path: Path) -> Path:
        """Save codec to a pickle file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path: Path) -> "PCACodec":
        """Load codec from a pickle file."""
        path = Path(path)
        with path.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, PCACodec):
            raise TypeError(f"Pickle does not contain a PCACodec: {type(obj)!r}")
        return obj


def fit_pca(x, k: int, *, seed: int = 0) -> PCACodec:
    """Fit a PCA codec on flattened images X (n, 784)."""
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive int, got {k!r}")

    x = _validate_x(x)

    try:
        from sklearn.decomposition import PCA
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependencies. Install with: pip install -r requirements.txt"
        ) from exc

    pca = PCA(n_components=k, random_state=int(seed))
    pca.fit(x)
    return PCACodec(pca=pca, k=k)


def _validate_x(x):
    import numpy as np

    if not isinstance(x, np.ndarray):
        raise TypeError(f"X must be a numpy.ndarray, got {type(x)!r}")
    if x.dtype != np.float32:
        raise TypeError(f"X must be float32, got {x.dtype!r}")
    if x.ndim != 2 or x.shape[1] != 784:
        raise ValueError(f"X must have shape (n, 784), got {x.shape}")
    return x


def _validate_z(z, *, k: int):
    import numpy as np

    if not isinstance(z, np.ndarray):
        raise TypeError(f"Z must be a numpy.ndarray, got {type(z)!r}")
    if z.dtype != np.float32:
        raise TypeError(f"Z must be float32, got {z.dtype!r}")
    if z.ndim != 2 or z.shape[1] != k:
        raise ValueError(f"Z must have shape (n, {k}), got {z.shape}")
    return z

