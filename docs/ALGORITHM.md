# 算法复现说明

## 1. 配方解析

记数据量为 `n`、维度为 `d`、簇数为 `k`、轮数为 `T`。`batch_law="auto"`
在 `d <= 16` 时选 quality，否则选 throughput。

吞吐批大小：

```text
B = 0.035134 * k^0.134749 * n^0.876473 * T^0.813344
```

质量批大小：

```text
B = 0.00439175 * k^0.134749 * n^0.876473 * T^0.813344
```

自动批大小会取最近的二次幂；throughput 和 quality 的上限处理保持参考源码的差异。
初始步长：

```text
alpha0 = clamp(
  0.8244 * k^-0.4617 * B^0.9003 * n^-0.4498 * T^-0.1057,
  1e-4,
  1.0
)
```

每一步的 `alpha` 按余弦曲线退火，最低为 `0.1 * alpha0`。分数轮次按参考实现的
取整规则构造 epoch 行数。

## 2. 最近质心与统计

欧氏模式不需要写完整 L2：

```text
||x-c||^2 = ||x||^2 + ||c||^2 - 2<x,c>
```

`||x||^2` 对所有质心相同，因此 Rust 与 GPU 搜索都等价地最大化
`<x,c> - ||c||^2/2`。Rust CPU 使用标量 top-2 规则；x86-64 AVX2/FMA 可用时，
点积走 8-lane SIMD，行级并行由 Rayon 完成。同分时较小质心编号优先。

球形模式直接最大化内积，结束时把均值投影到单位球。

## 3. EMA 更新

每个质心维护质量 `N_j` 和位置 `c_j`。给定 batch 的计数 `n_j`、和 `s_j`：

```text
N_new = decay * N_j + alpha * n_j
c_new = c_j + (alpha * n_j / N_new) * (s_j / n_j - c_j)
```

未被 batch 命中的质心保持位置。状态、和、计数与质心使用 FP32，目标函数使用 FP64。
这与参考实现的代数形式一致，避免显式保存和 EMA 后再做除法。

## 4. 成本式簇复活

每 5 次 update 检查一次。每个簇维护：

- `R_j`：`d2 - d1` 的 EMA，即移除簇的近邻判定余量。
- `U_j`：`p * (x-c_j)` 的 Oja EMA，其中 `p=(x-c_j)·u_j`。
- `u_j`：由 `U_j` 在 FP64 范数下归一化得到的长轴。

候选为 `R_j <= 0` 或 `R_j < 0.3 * median(R)`。候选按移除成本稳定升序，donor
按长轴长度稳定降序。只有供体分裂收益 `2/pi * ||U_donor||` 超过候选移除成本时
才移动，且遇到第一个不盈利 pair 即停止。

分裂点：

```text
spread = sqrt(2 * ||U_donor|| / (pi * N_donor))
donor  = c - spread * u
child  = c + spread * u
```

分裂后质心两端的质量都取原质量的一半；`R/U/u` 也从供体复制。如果两个 FP32
位置仍完全相同，child 第一维移到下一个可表示数。

## 5. Closing 与 handover

最后一个 epoch 的 assignment 会保留：

- 每行最近簇。
- cost revival 开启时的第二近簇。
- 最后一批内每次复活发生时的已处理行数。

收尾规则：

1. 行在所属簇复活之前就被分配时，优先转交第二近簇。
2. 如果第二近簇也在该行之后移动，则对最终质心重新搜索最近簇。
3. 对位于供体中的非 stale 行，若供体之后发生了分裂，比较最终位置下 donor
   与 child；仅当 child 更近时改写。
4. 对受分裂或 stale 行影响的目标簇清空最后一批统计，再按修正后的标签重算。
5. 有最后一批样本的簇取原样本均值；空簇保留 EMA 位置。

## 6. GPU 执行

GPU 实现保持同一更新状态机，搜索用 PyTorch/CuBLAS 分块矩阵乘：

1. 默认把查询和质心转为 BF16，输出 FP32 分数。
2. 用两次 `min` 得到 top-2，不使用通常更慢的通用 `topk`。
3. CUDA Graph 捕获固定 batch 形状的 assignment、统计和 EMA 更新。
4. tail batch、复活检查和球形模式走 eager 路径。
5. 每 5 步的 cost revival 选择在主机完成，随后在 GPU 上向量化更新分裂双方。

Graph 捕获后必须立即 replay；CUDA Graph 的 capture 只记录内核，不执行内核。

## 7. Python 调用

Rust CPU 核心通过 PyO3 暴露为 `rust_emeans.Emeans`。Python 层把输入复制成连续
FP32 缓冲区后，在 `Python::allow_threads` 中运行完整训练，因此训练期间不持有 GIL。
返回值为 NumPy 数组：

```python
centroids, labels = model.train(x)
distances, labels = model.assign(x)
```

`recipe`、`obj`、`iteration_stats`、`n_splits` 和 handover 统计在训练后作为 Python
属性暴露。GPU 实现通过 `rust_emeans.GPUEMeans` 懒加载，避免纯 CPU 用户导入 PyTorch。

## 8. 与参考实现的差异

- 随机数生成器不同，因此质心编号可能因分裂而交换；最终 MSE 和聚类质量用于对照。
- Rust AVX2 点积、GPU BF16 搜索和归约顺序会产生 FP32 级微小差异。
- 当前没有复现分布式、sharded centroid、IVF、量化与 Triton/CuTe 内核。
