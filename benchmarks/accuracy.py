#!/usr/bin/env python3
"""Multi-seed final-MSE parity check for the reference and both ports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from benchmark import (
    ROOT,
    make_data,
    nearest_mse_numpy,
    run_gpu_port,
    run_reference,
    run_rust,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--faiss-source",
        type=Path,
        default=Path("faiss"),
        help="path to the FAISS source tree containing contrib/e_means",
    )
    parser.add_argument("--n", type=int, default=80_000)
    parser.add_argument("--d", type=int, default=48)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-seeds", type=int, default=500)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "accuracy.json",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.faiss_source / "contrib"))
    from e_means import Emeans

    seeds = args.seeds or list(range(1, args.num_seeds + 1))
    rows = []
    for index, seed in enumerate(seeds, 1):
        x, init = make_data(seed, args.n, args.d, args.k)
        _, reference, _, _ = run_reference(
            Emeans,
            x,
            init,
            device="cuda",
            backend="native",
            epochs=args.epochs,
            seed=seed,
        )
        _, rust_gpu, _, _ = run_gpu_port(
            x, init, epochs=args.epochs, seed=seed
        )
        _, rust_cpu, _, _ = run_rust(
            x,
            init,
            epochs=args.epochs,
            seed=seed,
            threads=args.threads,
        )
        record = {
            "seed": seed,
            "reference_mse": reference,
            "rust_cpu_mse": rust_cpu,
            "rust_gpu_mse": rust_gpu,
            "rust_cpu_delta_percent": 100.0 * (rust_cpu / reference - 1.0),
            "rust_gpu_delta_percent": 100.0 * (rust_gpu / reference - 1.0),
        }
        rows.append(record)
        if index == 1 or index % 25 == 0 or index == len(seeds):
            print(
                f"[{index:03d}/{len(seeds):03d}] seed={seed} "
                f"cpu_delta={record['rust_cpu_delta_percent']:+.8f}% "
                f"gpu_delta={record['rust_gpu_delta_percent']:+.8f}%",
                flush=True,
            )

    cpu_deltas = np.array([row["rust_cpu_delta_percent"] for row in rows])
    gpu_deltas = np.array([row["rust_gpu_delta_percent"] for row in rows])
    report = {
        "dataset": {
            "n": args.n,
            "d": args.d,
            "k": args.k,
            "epochs": args.epochs,
            "seed_count": len(seeds),
            "first_seed": seeds[0],
            "last_seed": seeds[-1],
            "reference": "source-tree PyTorch native backend, closing_handover=False",
        },
        "mean_reference_mse": float(
            np.mean([row["reference_mse"] for row in rows])
        ),
        "mean_rust_cpu_delta_percent": float(
            np.mean([row["rust_cpu_delta_percent"] for row in rows])
        ),
        "mean_rust_gpu_delta_percent": float(
            np.mean([row["rust_gpu_delta_percent"] for row in rows])
        ),
        "max_absolute_rust_cpu_delta_percent": float(
            np.max(np.abs([row["rust_cpu_delta_percent"] for row in rows]))
        ),
        "max_absolute_rust_gpu_delta_percent": float(
            np.max(np.abs(gpu_deltas))
        ),
        "summary": {
            "rust_cpu": {
                "median_delta_percent": float(np.median(cpu_deltas)),
                "p95_absolute_delta_percent": float(
                    np.quantile(np.abs(cpu_deltas), 0.95)
                ),
                "better_than_reference_count": int((cpu_deltas < 0).sum()),
                "equal_count": int((cpu_deltas == 0).sum()),
                "worse_than_reference_count": int((cpu_deltas > 0).sum()),
            },
            "rust_gpu": {
                "median_delta_percent": float(np.median(gpu_deltas)),
                "p95_absolute_delta_percent": float(
                    np.quantile(np.abs(gpu_deltas), 0.95)
                ),
                "better_than_reference_count": int((gpu_deltas < 0).sum()),
                "equal_count": int((gpu_deltas == 0).sum()),
                "worse_than_reference_count": int((gpu_deltas > 0).sum()),
            },
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
