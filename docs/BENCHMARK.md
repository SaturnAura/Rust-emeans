# 基准报告

## 环境

- CPU：12 个逻辑线程。
- GPU：NVIDIA GeForce RTX 3090，24 GiB。
- PyTorch：2.10.0，CUDA 12.8。
- 数据：固定 seed 的各向同性高斯混合；reference、Rust CPU 和 GPU 使用同一数据和
  同一初始质心。
- 轮数：3；默认批大小缩放律和 alpha 缩放律。

本机安装的 FAISS wheel 不含新参考源码依赖的
`accumulate_removal_stats` 等 C++ 私有函数，也没有 Triton。因此 reference 使用
同一源码树的 PyTorch `native` 后端，并将 reference 与两个复现一起设置
`closing_handover=False`。这只影响性能对照口径，不影响已经单独测试的 Rust/GPU
默认 handover 功能。

复现实验时通过 `--faiss-source path/to/faiss` 指向本地 FAISS 源码树。默认值
`faiss` 表示当前目录下的同名源码目录，不依赖任何机器专属绝对路径。

## 中等规模

`n=120,000, d=64, k=384`，5 次运行：

| 方法 | 冷启动秒 | 中位秒 | 最终 MSE | 分裂数 |
|---|---:|---:|---:|---:|
| reference CPU | 0.2806 | 0.3350 | 63.802274 | 140 |
| Rust CPU / PyO3 | 0.1671 | 0.1758 | 63.802272 | 131 |
| reference GPU native | 0.3310 | 0.0411 | 63.802277 | 147 |
| GPU PyTorch port | 0.1339 | 0.0634 | 63.802272 | 160 |

Rust CPU / PyO3 中位耗时约为 reference 的 `0.525x`，即快约 `1.91x`。GPU 冷启动快约
`2.47x`；小批次稳态下比 reference 慢约 `1.54x`。这一反例保留在结果中。

## 大规模

`n=300,000, d=128, k=1024`，3 次运行：

| 方法 | 冷启动秒 | 中位秒 | 最终 MSE | 分裂数 |
|---|---:|---:|---:|---:|
| reference CPU | 1.7216 | 1.7203 | 127.581961 | 321 |
| Rust CPU / PyO3 | 1.2014 | 1.1802 | 127.582056 | 317 |
| reference GPU native | 0.3741 | 0.2070 | 127.581969 | 304 |
| GPU PyTorch port | 0.2127 | 0.1320 | 127.581961 | 308 |

Rust CPU / PyO3 中位快约 `1.46x`，GPU 冷启动快约 `1.76x`，GPU 中位快约 `1.57x`。
最终 MSE 相对差分别为 `7.38e-5%` 和 `7.13e-6%`。

## 500 随机种子精度

`n=80,000, d=48, k=256, epochs=3`，seeds `1..500`，reference 平均 MSE
为 `47.847036`：

| 方法 | 平均相对差 | 中位相对差 | P95 绝对差 | 最大绝对差 | 优于原版 |
|---|---:|---:|---:|---:|---:|
| reference GPU | - | - | - | - | - |
| Rust CPU / PyO3 | -0.00000638% | -0.00000640% | 0.0000108% | 0.0000140% | 497/500 |
| GPU PyTorch port | -0.00000621% | -0.00000627% | 0.0000100% | 0.0000142% | 495/500 |

原始数据见仓库中的 `benchmarks/results/accuracy.json`、
`benchmarks/results/medium.json` 和 `benchmarks/results/large.json`。

## 解读

- 两种复现与 reference 的最终聚类质量在这个混合数据分布上几乎一致。
- 开销由 `batch_size`、`k/d` 比例、CPU 核数和 GPU 小批次调度共同决定，不能用一个
  固定倍数概括所有几何。
- CPU 的首版差距主要来自两点：每个质心点积都重复做 CPU 特性分派，以及 batch
  统计仍是单线程。改成单次分派、整行 AVX2/FMA 内核、4 路累加器和按簇并行统计后，
  大规模 profile 中统计阶段由约 `0.418s` 降到 `0.071s`，同一版本的 Rust 总耗时
  由约 `1.63s` 降到约 `1.35s`。
- 最近质心搜索仍占 CPU 时间的主要部分。继续提升需要更复杂的寄存器分块搜索、
  高质量 BLAS/GEMM 后端或专用 SIMD kernel，而不是调整 EMA 公式。
- 当前 GPU 路径没有利用 Triton/CuTe fused top-2，因此小 batch 稳态仍有优化空间；
  大簇配置下 CuBLAS + CUDA Graph 已经取得明显优势。
- 性能数据是可重复的实测结果，不是论文中 GPU 专用 kernel 的 10x 结论。
