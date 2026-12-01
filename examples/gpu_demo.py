#!/usr/bin/env python3
"""Run the PyTorch/CUDA e-means backend from the same Python package."""

import torch

from rust_emeans import GPUEMeans


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this demo")

    generator = torch.Generator(device="cuda").manual_seed(2026)
    n, d, k = 40_000, 32, 64
    centers = 2.5 * torch.randn((k, d), device="cuda", generator=generator)
    assignments = torch.randint(
        0, k, (n,), device="cuda", generator=generator
    )
    x = centers[assignments] + torch.randn(
        (n, d), device="cuda", generator=generator
    )

    model = GPUEMeans(d, k, nepochs=3, seed=2026)
    result = model.train(x)
    distances, labels = model.assign(x)

    print(f"centroids={tuple(result.centroids.shape)} labels={tuple(labels.shape)}")
    print(
        f"elapsed={result.elapsed:.4f}s splits={result.n_splits} "
        f"mean_distance={distances.mean().item():.6f}"
    )


if __name__ == "__main__":
    main()
