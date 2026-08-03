# Benchmark 记录

## 环境

- 机器：Apple M5 Pro，48GB RAM，macOS 26.4
- 工具链：rustc 1.97.1，release build（`--release`）
- 方法：同一确定性 LCG 伪随机块，50 次预热 + 2000 次计时取平均
  （`examples/bench.rs` 与 `tools/bench.py` 方法学完全对齐，输出概率已逐位核对一致）

## 优化后结果（当前 HEAD，2026-08）

> 测量说明：本机为共享开发机，后台负载导致单次 bench 波动 ±20%
> （短时进程还受频率爬升影响）。下表取**多次运行最小值**；典型分布在
> 16kHz 22–28 µs、8kHz 9.6–10.9 µs。

### 每块推理延迟（32ms 音频/块）

| 实现 | 16kHz (512 样本) | 8kHz (256 样本) |
|---|---|---|
| **Rust release — Accelerate 后端（默认）** | **22.1 µs → 1449× 实时** | **9.6 µs → 3333× 实时** |
| Rust release — matrixmultiply 后端 | 26.9 µs → 1191× 实时 | 14.2 µs → 2254× 实时 |

对比基线：Accelerate 16kHz **1.54×**、8kHz **1.56×**；matrixmultiply
16kHz **3.6×**、8kHz **4.3×**（NEON kernel 收益最大的后端）。

### 各优化项收益（16kHz / 8kHz，µs/块）

| 阶段 | 16kHz | 8kHz | 要点 |
|---|---|---|---|
| 基线 | 34.1 | 15.0 | |
| P0 编译配置 | 33.3 | 14.4 | `lto=fat` + `codegen-units=1` + `target-cpu=native` |
| P1 消除分配 | ~25.9 | ~13.8 | scratch 复用 + encoder ping-pong + Trace 按需构造 |
| P3 NEON LSTM | （该区间噪声大） | ~13.2 | 见下「关键测量结论」的 GEMV 取舍 |
| P4 NEON STFT+conv | **22.1** | **9.6** | 直接 kernel，跳过 im2col 与 cblas 小 GEMM 慢路径 |

### 阶段耗时分布（`--features profile`，P2 插桩，最终状态）

| 阶段 | 16kHz ns/块 | 占比 | 8kHz ns/块 | 占比 |
|---|---|---|---|---|
| stft | 6851 | 28.7% | 1536 | 12.5% |
| enc0 | 7403 | 31.0% | 3137 | 25.6% |
| enc1 | 3852 | 16.1% | 3427 | 27.9% |
| enc2 | 770 | 3.2% | 600 | 4.9% |
| enc3 | 1132 | 4.7% | 868 | 7.1% |
| lstm+head | 3676 | 15.4% | 2540 | 20.7% |

### NEON 近似精度（P3 硬要求：[-30,30] 对 f64 参考 ≤ 1e-6）

- sigmoid 最大绝对误差 **8.9e-8**，tanh **1.7e-7**（Cephes 式 exp 范围缩减
  + 6 阶多项式，`tests` 中 24000+ 采样点实测）

### 正确性锚点（golden vs onnxruntime，atol 要求 1e-4）

| 后端 | prob 最大误差 | state_c 最大误差 | layers（rtol 1e-5 语义内） |
|---|---|---|---|
| accelerate | 5.7e-8 (16k) / 1.2e-7 (8k) | 1.0e-5 / 1.3e-5 | ≤ 1.1e-3（相对 ~1e-6，kk 分组累加顺序差异） |
| matrixmultiply | 5.7e-8 / 1.1e-7 | 8.8e-6 / 1.1e-5 | ≤ 9.8e-4（同上） |

### 关键测量结论（优化决策依据）

1. **Accelerate 小 GEMM 慢路径**：n=2..3 的 tiny GEMM 每 MAC 比其 n=1
   GEMV 慢 ~20×（如 [128,3,387] 4.4µs vs [512,1,256] 1.0µs）。这是 P4 用
   NEON 直接 kernel 取代 im2col+cblas 的主因（enc2/enc3 的 t_out=1 仍走
   cblas GEMV，更快）。
2. **LSTM GEMV 取舍**：cblas GEMV（AMX 协处理器，~515GB/s 流权重）1.1µs，
   手写 NEON GEMV（8 行分块）5.1µs——NEON 单核流 512KiB 权重受 load
   带宽限制，无法赢 AMX。因此 accelerate 后端 = cblas GEMV + NEON 门更新
   （276ns vs 标量 900ns）；非 accelerate 的 aarch64 = 全 NEON（比
   matrixmultiply GEMV 32µs 快 6×）。
3. **NEON kernel 结构**：(a) 累加器按 (oc, kk) 拆分打破 FMA 延迟链
   （conv 9.9→4.4µs）；(b) 2 bin × 3 t 分块共享权重 load（stft 9.4→
   3.8µs）；(c) 权重加载时重排为 [cout, cin, 4] 配合 lane-FMA，.bin
   格式不变。
4. **kernel 孤立 vs 流水线内**：同一 NEON kernel 流水线内比孤立循环慢
   ~1.75×；双进程并行 bench 无互相减速，排除内存带宽瓶颈，属单核
   预测器/预取器在多热点循环间切换的开销。软件预取（prfm）实测无效。

## 基线结果（commit `800edec`）

### 每块推理延迟（32ms 音频/块）

| 实现 | 16kHz (512 样本) | 8kHz (256 样本) |
|---|---|---|
| Python (numpy 参考实现 `tools/ref_impl.py`) | 96.7 µs → 331× 实时 | 90.3 µs → 354× 实时 |
| **Rust release — Accelerate 后端（默认）** | **34.1 µs → 939× 实时** | **15.0 µs → 2129× 实时** |
| Rust release — matrixmultiply 后端 | 95.9 µs → 334× 实时 | 61.4 µs → 521× 实时 |

Rust/Accelerate vs Python 加速比：16kHz **2.8×**，8kHz **6.0×**。

### 正确性锚点（golden vs onnxruntime，atol 要求 1e-4）

| 后端 | prob 最大误差 | state_c 最大误差 | 真实 wav 16k (5286 块) |
|---|---|---|---|
| accelerate | ≤ 9.7e-8 | 2.6e-6 | 2.5e-6 |
| matrixmultiply | ≤ 6.7e-8 | 1.4e-5 | 2.1e-6 |

## 每块计算量参考（16kHz，约 56 万 MAC）

- STFT（basis [258,256] @ frames [256,3]）：~198k MAC
- Encoder 4 层：enc0 ~149k / enc1 ~49k / enc2 ~12k / enc3 ~25k
- LSTM（[512,256] GEMV + 512 次 sigmoid/tanh）：~131k MAC
- Head：~0.1k

矩阵都很小（t_out ≤ 3），推理是**调度/调用开销主导**而非 FLOPS 主导，
这是所有优化方向的基本出发点。

## 复现

```bash
cargo run --release --example bench                              # Rust（默认 accelerate）
cargo run --release --no-default-features --example bench        # matrixmultiply 后端
cargo run --release --features profile --example bench_stages    # 阶段耗时分布
.venv/bin/python tools/bench.py                                  # Python numpy
```
