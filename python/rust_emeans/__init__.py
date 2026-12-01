"""Python bindings for the Rust e-means implementation."""

import numpy as np

from ._rust_emeans import Emeans as _NativeEmeans
from ._rust_emeans import __version__

__all__ = ["Emeans", "GPUEMeans", "__version__"]


def _as_float32_matrix(value):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {array.ndim} dimensions")
    return np.ascontiguousarray(array)


class Emeans:
    """Python facade over the PyO3-backed Rust CPU implementation."""

    def __init__(self, *args, **kwargs):
        self._native = _NativeEmeans(*args, **kwargs)

    def train(self, x, init_centroids=None):
        x = _as_float32_matrix(x)
        if init_centroids is not None:
            init_centroids = _as_float32_matrix(init_centroids)
        return self._native.train(x, init_centroids)

    def assign(self, x):
        return self._native.assign(_as_float32_matrix(x))

    def __getattr__(self, name):
        return getattr(self._native, name)

    def __repr__(self):
        return repr(self._native)


def __getattr__(name: str):
    if name == "GPUEMeans":
        from .gpu import GPUEMeans

        return GPUEMeans
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
