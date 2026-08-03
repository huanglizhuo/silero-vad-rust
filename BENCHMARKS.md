# Benchmark 记录

## 环境

- 机器：Apple M5 Pro，48GB RAM，macOS 26.4
- 工具链：rustc 1.97.1，release build（`--release`）
- 方法：同一确定性 LCG 伪随机块，50 次预热 + 2000 次计时取平均
  （`examples/bench.rs` 与 `tools/bench.py` 方法学完全对齐，输出概率已逐位核对一致）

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
cargo run --release --example bench   # Rust
.venv/bin/python tools/bench.py       # Python numpy
```
