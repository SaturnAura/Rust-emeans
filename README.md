# Rust e-means — Fast CPU and GPU Reproduction

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.75%2B-orange.svg)](Cargo.toml)
[![CUDA](https://img.shields.io/badge/CUDA-PyTorch%20%7C%20CuBLAS-76B900.svg)](python/emeans_gpu.py)

> [中文 README](README_CN.md)

> A practical CPU/GPU reproduction of FAIR's **e-means** algorithm: EMA centroid updates, automatic batch/step scaling laws, cost-based cluster revival, and last-pass closing. The Rust CPU path uses AVX2/FMA and Rayon; the GPU path uses PyTorch/CuBLAS, BF16 search, FP32 state, and CUDA Graph replay.

The implementation follows the current Python source in
`faiss/contrib/e_means` and the
[e-means paper](https://arxiv.org/abs/2611.09501).

---

## Why

Lloyd's k-means spends most of its time repeatedly scanning the full dataset. e-means replaces full-batch updates with scaled mini-batch EMA updates and reaches good clustering quality in only a few passes. The difficult part of a real reproduction is not the EMA formula itself; it is preserving the surrounding behavior:

- data-dependent batch size and initial step size;
- cosine annealing toward one tenth of the initial step;
- cost-based dead-cluster revival using removal cost and Oja's long axis;
- exact last-pass means and split-aware handover;
- deterministic data order and tie handling.

This repository ports those behaviors to a reusable Rust CPU library and a CUDA PyTorch backend.

## Highlights

- **Native Rust CPU implementation** with FP32 model state and FP64 objectives.
- **PyO3 Python package** with NumPy in/out, GIL release during training, and a ready-to-run demo.
- **AVX2/FMA top-2 assignment**, with Rayon parallelization across rows.
- **GPU PyTorch/CuBLAS implementation** using BF16 search by default and FP32 centroids/statistics.
- **CUDA Graph replay** for fixed-shape training steps, with eager fallback for tails and spherical mode.
- **Complete local core semantics**: throughput/quality batch laws, cosine schedule, cost and mass revival, closing handover, spherical clustering, fractional epochs, manual overrides, and `max_points_per_centroid`.
- **Reproducible parity and timing harnesses** against the source-tree Python implementation.

See [Algorithm](docs/ALGORITHM.md) for the formula-by-formula mapping and
[Benchmarks](docs/BENCHMARK.md) for the full environment and caveats.

## Results

The accuracy check uses 500 random seeds with the same data and starting
centroids for the reference and both ports.

Final-MSE parity over 500 seeds:

| Implementation | Mean delta | Median delta | Max absolute delta | Better / 500 |
|---|---:|---:|---:|---:|
| Rust CPU | `-0.00000638%` | `-0.00000640%` | `0.0000140%` | 497 |
| GPU PyTorch | `-0.00000621%` | `-0.00000627%` | `0.0000142%` | 495 |

Large benchmark: `n=300,000`, `d=128`, `k=1,024`, `epochs=3`.

| Path | Reference median | This project median | Speedup |
|---|---:|---:|---:|
| CPU | 1.7203 s | 1.1802 s | 1.46x |
| GPU | 0.2070 s | 0.1320 s | 1.57x |
| GPU cold start | 0.3741 s | 0.2127 s | 1.76x |

Medium benchmark: `n=120,000`, `d=64`, `k=384`, `epochs=3`.

| Path | Reference median | This project median | Speedup |
|---|---:|---:|---:|
| CPU | 0.3350 s | 0.1758 s | 1.91x |
| GPU cold start | 0.3310 s | 0.1339 s | 2.47x |
| GPU warmed | 0.0411 s | 0.0634 s | 0.65x |

The last row is intentionally kept: the current GPU path is faster on cold
start and on the larger many-centroid workload, but the reference's graph path
is faster for this small warmed configuration. These numbers do not claim the
paper's 10x GPU-kernel result.

The installed FAISS wheel on the benchmark machine lacks several private C++
helpers used by the newest source tree, and Triton is not installed. The timing
reference therefore uses the same source tree's PyTorch `native` backend, with
`closing_handover=False` for both sides. Handover itself is covered separately
by tests in both implementations.

## Quick Start: Python (PyO3)

The primary user API is the `rust_emeans` Python package. It exposes the Rust
CPU implementation through PyO3 and releases the GIL during training.

```python
import numpy as np
from rust_emeans import Emeans

x = np.random.RandomState(0).rand(40_000, 32).astype(np.float32)

model = Emeans(
    32,
    64,
    nepochs=3,
    seed=2026,
    threads=12,
)

centroids, labels = model.train(x)
distances, labels = model.assign(x)

print(centroids.shape)          # (64, 32)
print(model.recipe)
print(model.obj)
print(model.n_splits)
```

Build and install a wheel from this checkout:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install maturin
$env:RUSTUP_TOOLCHAIN = "stable-x86_64-pc-windows-gnu"
maturin build --release
pip install target\wheels\rust_emeans-0.1.0-cp39-abi3-win_amd64.whl
python examples\python_demo.py
```

On systems whose default Rust linker works, `maturin develop --release` is the
usual development command. The current Windows host uses the GNU toolchain
because the default MSVC linker is unavailable.

Runnable demo: [examples/python_demo.py](examples/python_demo.py).
A CUDA demo is also available at [examples/gpu_demo.py](examples/gpu_demo.py).

## Quick Start: Rust CPU

The project currently builds on this Windows machine with the installed GNU
toolchain and bundled `rust-lld`:

```powershell
cargo +stable-x86_64-pc-windows-gnu test --all-targets --offline
cargo +stable-x86_64-pc-windows-gnu build --release --offline
```

The CLI reads a headerless, little-endian, row-major `f32` matrix:

```powershell
.\target\release\emeans.exe `
  --input data.f32 `
  --rows 120000 `
  --dim 64 `
  --clusters 384 `
  --epochs 3 `
  --seed 1234 `
  --threads 12 `
  --output-prefix result
```

This writes `result.centroids.f32` and `result.labels.i32`.

Useful options:

```text
--batch-law auto|quality|throughput
--batch-size N
--alpha0 F
--revival auto|off|mass:<fraction>
--spherical
--max-points-per-centroid N
--no-handover
--no-capture
```

Use the crate directly:

```rust
use rust_emeans::{Config, Emeans};

let config = Config {
    nepochs: 3.0,
    seed: 1234,
    ..Config::default()
};

let mut model = Emeans::new(64, 384, config)?;
let result = model.train(&row_major_vectors)?;
let (distances, labels) = model.assign(&new_vectors)?;

println!("{} centroids", result.centroids.len() / 64);
```

A runnable example is available at [examples/basic.rs](examples/basic.rs).

## Quick Start: GPU

Requirements: a CUDA-enabled PyTorch installation. Input data is kept on the
selected device.

```python
from rust_emeans import GPUEMeans

model = GPUEMeans(64, 384, nepochs=3, seed=1234)
result = model.train(x_cuda_float32)

print(result.centroids.shape)
print(result.labels.shape)
print(result.elapsed)
print(result.recipe)
```

The default CUDA search uses BF16 operands. Centroids, EMA statistics, and
returned distances remain FP32. Use native FP32 search when needed:

```python
model = GPUEMeans(64, 384, dtype="fp32")
```

The GPU implementation is available from the same Python package and remains
self-contained inside `python/rust_emeans/gpu.py`.

## Reproduce the Experiments

```powershell
python benchmarks\benchmark.py --n 120000 --d 64 --k 384 --epochs 3 `
  --repeats 5 --threads 12 --faiss-source path/to/faiss `
  --output benchmarks\results\medium.json

python benchmarks\benchmark.py --n 300000 --d 128 --k 1024 --epochs 3 `
  --repeats 3 --threads 12 --faiss-source path/to/faiss `
  --output benchmarks\results\large.json

python benchmarks\accuracy.py --faiss-source path/to/faiss
```

Raw results:

- [accuracy.json](benchmarks/results/accuracy.json)
- [medium.json](benchmarks/results/medium.json)
- [large.json](benchmarks/results/large.json)

## Testing

```powershell
cargo +stable-x86_64-pc-windows-gnu test --all-targets --offline
python -m unittest discover -s tests -p "test_python_api.py" -v
python -m unittest discover -s tests -p "test_gpu_port.py" -v
```

The Rust suite covers recipe resolution, SIMD/brute-force assignment parity,
determinism, spherical clustering, separated clusters, and cost-based closing
handover. The CUDA suite covers separated clusters, default revival, post-train
assignment, and spherical output.

## Project Structure

```text
Rust-emeans/
├── src/
│   ├── lib.rs              # training state machine, revival, closing
│   ├── assign.rs           # top-2 search and AVX2/FMA path
│   ├── config.rs           # scaling laws and recipes
│   ├── python.rs           # PyO3 classes and NumPy conversion
│   ├── rng.rs              # deterministic seeded RNG
│   └── main.rs             # raw-f32 CLI
├── python/
│   └── rust_emeans/
│       ├── __init__.py     # Python package and lazy GPU import
│       └── gpu.py          # CUDA PyTorch implementation
├── benchmarks/
│   ├── benchmark.py        # timing comparison
│   ├── accuracy.py         # multi-seed MSE parity
│   └── results/            # recorded JSON results
├── tests/
│   ├── test_python_api.py
│   └── test_gpu_port.py
├── docs/
│   ├── ALGORITHM.md
│   └── BENCHMARK.md
├── examples/basic.rs
├── examples/python_demo.py
├── examples/gpu_demo.py
├── pyproject.toml
├── Cargo.toml
├── README.md
├── README_CN.md
└── ACKNOWLEDGEMENTS.md
```

## Current Scope and Limitations

- Implemented locally: FP32 CPU e-means and one-device CUDA PyTorch e-means.
- Not yet implemented: distributed training, centroid sharding, IVF approximate assignment, FP8/INT8 clustering, and Triton/CuTe-specific kernels.
- Floating-point order and RNGs differ from the Python implementation. Individual centroid IDs may swap after a split, so final MSE and clustering quality are the parity criteria.
- The GPU implementation is a useful CuBLAS/CUDA Graph port, not a replacement for the reference's specialized Triton/CuTe kernels.

## Acknowledgements

This work is based on the e-means algorithm and reference implementation from
Meta FAIR / FAISS:

- Reference source used during the port:
  `faiss/contrib/e_means`
- Upstream repository:
  [faiss/contrib/e_means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
- Paper:
  [e-means: outperforming k-means in one-tenth the epochs](https://arxiv.org/abs/2611.09501)
- Authors: Swann Bessa, Pierre-Emmanuel Mazaré, Gergely Szilvasy, Hugo Touvron, David Picard, Matthijs Douze, and Hervé Jégou.

See [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md) for attribution details.

## Citation

If you use e-means, cite the original work:

```bibtex
@misc{bessa2026emeans,
  title  = {{e-means}: outperforming {k-means} (in one-tenth the epochs)},
  author = {Bessa, Swann and Mazar{\'e}, Pierre-Emmanuel and Szilvasy, Gergely and
            Touvron, Hugo and Picard, David and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  year   = {2026},
  note   = {Preprint},
  url    = {https://arxiv.org/abs/2611.09501}
}
```

## License

This repository is distributed under the [MIT License](LICENSE).
Attribution and third-party notices are recorded in [NOTICE](NOTICE).

---

[中文 README](README_CN.md)
