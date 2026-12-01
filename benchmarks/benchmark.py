#!/usr/bin/env python3
"""Compare the reference Python e-means with the Rust CPU and GPU ports.

The reference source tree contains the new Python implementation, while the
installed FAISS wheel on this machine predates its private C++ helpers. The
benchmark therefore uses the same source tree's PyTorch backend, which does not
depend on those missing helpers. On systems with Triton, `--reference-backend
triton` can be selected explicitly.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
from rust_emeans import Emeans as PyO3Emeans  # noqa: E402
from rust_emeans import GPUEMeans  # noqa: E402


def reference_class(faiss_source: Path):
    import e_means

    return e_means.Emeans


def make_data(
    seed: int, n: int, d: int, k: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    centers = (rng.randn(k, d) * 2.5).astype(np.float32)
    assignments = rng.randint(0, k, n)
    x = centers[assignments] + rng.randn(n, d).astype(np.float32)
    init = x[rng.permutation(n)[:k]].copy()
    return x, init


def nearest_mse_numpy(x: np.ndarray, centroids: np.ndarray) -> float:
    c_norm = np.einsum("ij,ij->i", centroids, centroids, dtype=np.float32)
    total = 0.0
    for begin in range(0, len(x), 16384):
        block = x[begin : begin + 16384]
        x_norm = np.einsum("ij,ij->i", block, block, dtype=np.float32)
        distance = x_norm[:, None] + c_norm[None, :] - 2.0 * block @ centroids.T
        total += float(np.maximum(distance, 0).min(axis=1).sum(dtype=np.float64))
    return total / len(x)


def nearest_mse_torch(
    x: torch.Tensor, centroids: torch.Tensor
) -> float:
    total = 0.0
    for begin in range(0, len(x), 32768):
        distance = torch.cdist(x[begin : begin + 32768], centroids).square()
        total += float(distance.min(dim=1).values.double().sum())
    return total / len(x)


def run_reference(
    cls,
    x: np.ndarray,
    init: np.ndarray,
    *,
    device: str,
    backend: str,
    epochs: float,
    seed: int,
):
    tx = torch.from_numpy(x)
    tc = torch.from_numpy(init)
    if device == "cuda":
        tx, tc = tx.cuda(), tc.cuda()
    model = cls(
        x.shape[1],
        len(init),
        nepochs=epochs,
        seed=seed,
        assignment_backend=backend,
        closing_handover=False,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    centroids, _ = model.train(tx, tc)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    mse = (
        nearest_mse_torch(tx, centroids)
        if device == "cuda"
        else nearest_mse_numpy(x, centroids.cpu().numpy())
    )
    return elapsed, mse, model.n_splits, model.recipe


def run_gpu_port(
    x: np.ndarray, init: np.ndarray, *, epochs: float, seed: int
):
    tx = torch.from_numpy(x).cuda()
    tc = torch.from_numpy(init).cuda()
    model = GPUEMeans(
        x.shape[1],
        len(init),
        nepochs=epochs,
        seed=seed,
        closing_handover=False,
        dtype="auto",
    )
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = model.train(tx, tc)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    mse = nearest_mse_torch(tx, result.centroids)
    return elapsed, mse, result.n_splits, result.recipe


def run_rust(
    x: np.ndarray,
    init: np.ndarray,
    *,
    epochs: float,
    seed: int,
    threads: int,
):
    model = PyO3Emeans(
        x.shape[1],
        len(init),
        nepochs=epochs,
        seed=seed,
        closing_handover=False,
        threads=threads,
    )
    start = time.perf_counter()
    centroids, _ = model.train(x, init)
    elapsed = time.perf_counter() - start
    return (
        elapsed,
        nearest_mse_numpy(x, centroids),
        model.n_splits,
        model.recipe,
    )


def summarize(samples: list[float]) -> dict:
    return {
        "cold_seconds": samples[0],
        "median_seconds": float(np.median(samples)),
        "min_seconds": float(np.min(samples)),
        "runs": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--faiss-source",
        type=Path,
        default=Path("faiss"),
        help="path to the FAISS source tree containing contrib/e_means",
    )
    parser.add_argument("--n", type=int, default=120_000)
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--k", type=int, default=384)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--reference-backend", default="native")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "latest.json",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.faiss_source / "contrib"))
    cls = reference_class(args.faiss_source)
    x, init = make_data(args.seed, args.n, args.d, args.k)
    raw_samples: dict[str, list[float]] = {}
    mse: dict[str, float] = {}
    splits: dict[str, int] = {}

    def record(name: str, values):
        elapsed, error, split_count, _ = values
        raw_samples.setdefault(name, []).append(float(elapsed))
        mse.setdefault(name, float(error))
        splits.setdefault(name, int(split_count))
        print(f"{name:24s} {elapsed:9.4f}s  MSE={error:.6f}  splits={split_count}")

    for _ in range(args.repeats):
        if not args.skip_cpu:
            record(
                "reference-cpu",
                run_reference(
                    cls,
                    x,
                    init,
                    device="cpu",
                    backend=args.reference_backend,
                    epochs=args.epochs,
                    seed=args.seed,
                ),
            )
            record(
                "rust-cpu",
                run_rust(
                    x,
                    init,
                    epochs=args.epochs,
                    seed=args.seed,
                    threads=args.threads,
                ),
            )
        if not args.skip_gpu and torch.cuda.is_available():
            record(
                "reference-gpu",
                run_reference(
                    cls,
                    x,
                    init,
                    device="cuda",
                    backend=args.reference_backend,
                    epochs=args.epochs,
                    seed=args.seed,
                ),
            )
            record(
                "rust-gpu-torch",
                run_gpu_port(x, init, epochs=args.epochs, seed=args.seed),
            )

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": {
            "generator": "isotropic Gaussian mixture from a seeded NumPy RandomState",
            "seed": args.seed,
            "n": args.n,
            "d": args.d,
            "k": args.k,
            "epochs": args.epochs,
        },
        "platform": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
            "cpu": platform.processor(),
            "logical_threads": args.threads,
        },
        "reference_note": (
            "closing_handover is disabled because the installed FAISS wheel "
            "does not contain the new private C++ helpers required by Triton/"
            "CuTe closing; the CPU and GPU comparison use the same no-handover "
            "recipe."
        ),
        "methods": {
            name: {
                "timing": summarize(samples),
                "mse": mse[name],
                "splits": splits[name],
            }
            for name, samples in raw_samples.items()
        },
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
