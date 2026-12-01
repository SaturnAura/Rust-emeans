# Rust e-means —— 高性能 CPU/GPU 复现

[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.75%2B-orange.svg)](Cargo.toml)
[![CUDA](https://img.shields.io/badge/CUDA-PyTorch%20%7C%20CuBLAS-76B900.svg)](python/emeans_gpu.py)

> [English README](README.md)

> FAIR **e-means** 算法的实用 CPU/GPU 复现：EMA 质心更新、批大小/步长自动缩放律、成本式簇复活，以及最后一个 epoch 的聚类收尾。Rust CPU 路径使用 AVX2/FMA 与 Rayon；GPU 路径使用 PyTorch/CuBLAS、BF16 搜索、FP32 状态和 CUDA Graph replay。

实现语义以 `faiss/contrib/e_means` 中的最新 Python 源码和
[e-means 论文](https://arxiv.org/abs/2611.09501) 为准。

---

## 为什么做这个复现

Lloyd k-means 的主要开销来自反复扫描完整数据集。e-means 使用带自动缩放律的
mini-batch EMA 更新，在少量 epoch 内达到很有竞争力的聚类质量。真正困难的不是
EMA 公式本身，而是完整保留它周围的算法语义：

- 根据问题规模自动选择 batch size 和初始步长；
- 从初始步长余弦退火到它的十分之一；
- 使用移除成本和 Oja 长轴执行成本式死簇复活；
- 在最后一批计算精确均值，并处理复活后的 handover；
- 固定数据顺序和同分规则，保证可复现。

本项目把这些行为移植为可复用的 Rust CPU 库和 CUDA PyTorch 后端。

## 亮点

- **原生 Rust CPU 实现**，模型状态使用 FP32，目标函数使用 FP64。
- **PyO3 Python 包**：NumPy 输入输出、训练期间释放 GIL，并提供可直接运行的 demo。
- **AVX2/FMA top-2 最近质心搜索**，Rayon 按样本行并行。
- **GPU PyTorch/CuBLAS 实现**，默认 BF16 搜索，质心与统计保持 FP32。
- **CUDA Graph replay**：固定形状训练步可图重放，尾部 batch 与球形模式自动回退 eager。
- **完整保留本地核心语义**：throughput/quality 批大小缩放律、余弦调度、成本式与质量式复活、closing handover、球形聚类、分数 epoch、手动参数和 `max_points_per_centroid`。
- **可复现精度与时延实验**，与参考 Python 源码使用相同数据及相同初始质心。

公式逐项映射见 [算法说明](docs/ALGORITHM.md)，完整测试环境与口径见
[基准报告](docs/BENCHMARK.md)。

## 实验结果

精度对照使用 500 个随机种子，reference 与两个复现使用相同数据和相同初始质心。

| 实现 | 平均偏差 | 中位偏差 | 最大绝对偏差 | 优于原版 / 500 |
|---|---:|---:|---:|---:|
| Rust CPU | `-0.00000638%` | `-0.00000640%` | `0.0000140%` | 497 |
| GPU PyTorch | `-0.00000621%` | `-0.00000627%` | `0.0000142%` | 495 |

大规模实验：`n=300,000`、`d=128`、`k=1,024`、`epochs=3`。

| 路径 | 原版中位耗时 | 本项目 | 加速 |
|---|---:|---:|---:|
| CPU | 1.7203 s | 1.1802 s | 1.46x |
| GPU | 0.2070 s | 0.1320 s | 1.57x |
| GPU 冷启动 | 0.3741 s | 0.2127 s | 1.76x |

中等规模实验：`n=120,000`、`d=64`、`k=384`、`epochs=3`。

| 路径 | 原版中位耗时 | 本项目 | 加速 |
|---|---:|---:|---:|
| CPU | 0.3350 s | 0.1758 s | 1.91x |
| GPU 冷启动 | 0.3310 s | 0.1339 s | 2.47x |
| GPU 预热后 | 0.0411 s | 0.0634 s | 0.65x |

最后一行保留了反例：当前 GPU 路径在冷启动和更大的多簇工作负载上更快，但在
小 batch 的预热稳态下，原版 CUDA Graph 路径更快。这些数据不是论文中专用 GPU
kernel 的 10x 结论。

本机安装的 FAISS wheel 缺少最新源码依赖的部分私有 C++ 函数，并且没有 Triton。
因此性能 reference 使用同一源码树的 PyTorch `native` 后端，并让 reference 与两个
复现都关闭 `closing_handover`。Handover 本身分别由 Rust 和 GPU 测试覆盖。

## 快速开始：Python（PyO3）

`rust_emeans` Python 包是主要用户接口。它通过 PyO3 调用 Rust CPU 实现，训练时释放 GIL。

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

从当前源码构建并安装 wheel：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install maturin
$env:RUSTUP_TOOLCHAIN = "stable-x86_64-pc-windows-gnu"
maturin build --release
pip install target\wheels\rust_emeans-0.1.0-cp39-abi3-win_amd64.whl
python examples\python_demo.py
```

如果系统默认 Rust 链接器正常，开发时通常直接使用 `maturin develop --release`。
当前 Windows 主机因为默认 MSVC linker 不可用，使用 GNU 工具链。

可直接运行示例：[examples/python_demo.py](examples/python_demo.py)。
CUDA 示例见 [examples/gpu_demo.py](examples/gpu_demo.py)。

## 快速开始：Rust CPU

当前 Windows 环境的默认 MSVC Rust 工具链没有 `link.exe`，本项目已验证可用的
构建方式是指定 GNU 工具链并使用仓库配置的 bundled `rust-lld`：

```powershell
cargo +stable-x86_64-pc-windows-gnu test --all-targets --offline
cargo +stable-x86_64-pc-windows-gnu build --release --offline
```

CLI 读取无文件头、little-endian、行优先的 `f32` 矩阵：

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

输出文件为 `result.centroids.f32` 和 `result.labels.i32`。

常用参数：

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

直接作为 Rust 库使用：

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

可运行示例见 [examples/basic.rs](examples/basic.rs)。

## 快速开始：GPU

要求安装 CUDA 版 PyTorch，输入数据保留在目标 CUDA 设备上。

```python
from rust_emeans import GPUEMeans

model = GPUEMeans(64, 384, nepochs=3, seed=1234)
result = model.train(x_cuda_float32)

print(result.centroids.shape)
print(result.labels.shape)
print(result.elapsed)
print(result.recipe)
```

默认 CUDA 搜索使用 BF16 操作数，质心、EMA 统计和返回距离保持 FP32。需要原生
FP32 搜索时：

```python
model = GPUEMeans(64, 384, dtype="fp32")
```

GPU 实现可从同一个 Python 包导入，源码位于
`python/rust_emeans/gpu.py`。

## 复现实验

```powershell
python benchmarks\benchmark.py --n 120000 --d 64 --k 384 --epochs 3 `
  --repeats 5 --threads 12 --faiss-source path/to/faiss `
  --output benchmarks\results\medium.json

python benchmarks\benchmark.py --n 300000 --d 128 --k 1024 --epochs 3 `
  --repeats 3 --threads 12 --faiss-source path/to/faiss `
  --output benchmarks\results\large.json

python benchmarks\accuracy.py --faiss-source path/to/faiss
```

原始结果：

- [accuracy.json](benchmarks/results/accuracy.json)
- [medium.json](benchmarks/results/medium.json)
- [large.json](benchmarks/results/large.json)

## 测试

```powershell
cargo +stable-x86_64-pc-windows-gnu test --all-targets --offline
python -m unittest discover -s tests -p "test_python_api.py" -v
python -m unittest discover -s tests -p "test_gpu_port.py" -v
```

Rust 测试覆盖配方解析、SIMD 与暴力赋值的等价性、确定性、球形聚类、分离簇和
成本式 closing handover。CUDA 测试覆盖分离簇、默认复活、训练后 assign 和球形输出。

## 项目结构

```text
Rust-emeans/
├── src/
│   ├── lib.rs              # 训练状态机、复活和收尾
│   ├── assign.rs           # top-2 搜索与 AVX2/FMA
│   ├── config.rs           # 缩放律与配方
│   ├── python.rs           # PyO3 类与 NumPy 转换
│   ├── rng.rs              # 可复现随机数
│   └── main.rs             # raw-f32 CLI
├── python/
│   └── rust_emeans/
│       ├── __init__.py     # Python 包与 GPU 懒加载
│       └── gpu.py          # CUDA PyTorch 实现
├── benchmarks/
│   ├── benchmark.py        # 时延对照
│   ├── accuracy.py         # 多随机种子 MSE 对照
│   └── results/            # 实验 JSON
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

## 当前范围与限制

- 已实现：单机 FP32 CPU e-means 和单卡 CUDA PyTorch e-means。
- 尚未实现：分布式训练、质心分片、IVF 近似赋值、FP8/INT8 聚类和 Triton/CuTe 专用内核。
- 浮点运算顺序与随机数生成器都不同于 Python 实现。分裂后单个质心 ID 可能交换，
  因此以最终 MSE 和聚类质量作为一致性标准。
- GPU 实现是 CuBLAS + CUDA Graph 的有效移植，不替代原版的 Triton/CuTe 专用内核。

## 鸣谢

本工作基于 Meta FAIR / FAISS 的 e-means 算法与参考实现：

- 复现时使用的参考源码位置：`faiss/contrib/e_means`
- 上游仓库：[faiss/contrib/e_means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)
- 论文：[e-means: outperforming k-means in one-tenth the epochs](https://arxiv.org/abs/2611.09501)
- 作者：Swann Bessa、Pierre-Emmanuel Mazaré、Gergely Szilvasy、Hugo Touvron、David Picard、Matthijs Douze、Hervé Jégou。

完整归属说明见 [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)。

## 引用

使用 e-means 时请引用原始论文：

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

## 许可证

本项目使用 [MIT License](LICENSE)。第三方归属与声明见
[NOTICE](NOTICE)。

---

[English README](README.md)
