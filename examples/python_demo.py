#!/usr/bin/env python3
"""Run the PyO3-backed Rust e-means from Python."""

import numpy as np

from rust_emeans import Emeans


def main() -> None:
    rng = np.random.RandomState(2026)
    n, d, k = 40_000, 32, 64
    centers = (rng.randn(k, d) * 2.5).astype(np.float32)
    assignments = rng.randint(0, k, n)
    x = centers[assignments] + rng.randn(n, d).astype(np.float32)

    model = Emeans(d, k, nepochs=3, seed=2026)
    centroids, labels = model.train(x)
    distances, assigned = model.assign(x)

    print(f"centroids={centroids.shape} labels={labels.shape}")
    print(f"elapsed={model.elapsed_seconds:.4f}s splits={model.n_splits}")
    print(f"batch_size={model.recipe['batch_size']} alpha0={model.recipe['alpha0']:.4f}")
    print(f"mean nearest distance={distances.mean():.6f}")
    print(f"assignment labels={assigned.shape}")


if __name__ == "__main__":
    main()
