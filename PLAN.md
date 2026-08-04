# Silero VAD 纯 Rust 推理引擎 — 实现计划

## 0. 目标与硬约束

- 实现 silero-vad（v6.2 ONNX 模型）的**纯 Rust 推理引擎**：不依赖 ONNX Runtime / PyTorch / tract / candle 等任何推理框架，所有计算（STFT、Conv1d、LSTM、激活）由本 crate 自己实现。
- 矩阵乘通过 `sgemm` 抽象加速：macOS 默认走 Accelerate.framework（`accelerate-src`，系统自带、零第三方原生依赖），其他平台/特性关闭时回退到纯 Rust 的 `matrixmultiply`。
- 依赖白名单：`accelerate-src`（仅 macOS target）、`matrixmultiply`；dev-dependencies 允许 `serde` / `serde_json`（仅测试加载 golden 数据用）。**不得新增其他依赖**，确有需要先提出。
- `onnxruntime`（Python）只允许出现在 `tools/` 下用于生成 golden 参考数据，严禁进入 Rust 产物。
- 最终验收：`cargo test` 全绿（golden 逐层对比 + 真实 wav 端到端对比）。

## 1. 已验证的模型事实（来自对 `silero_vad.onnx` 的实际解析，勿再猜测）

工作目录已有模型文件 `silero_vad.onnx`（来自 snakers4/silero-vad master 分支 `src/silero_vad/data/silero_vad.onnx`）。

### 1.1 权重清单（fp32，共 235,648 参数，~0.9MB；图内 8k/16k 两分支权重完全相同，只用其中一份）

| 张量 | 形状 | 说明 |
|---|---|---|
| `stft.forward_basis_buffer` | `[130, 1, 128]` | 固定 DFT basis（含窗），Conv1d 权重，stride 64 |
| `encoder.0.reparam_conv.weight` / `.bias` | `[128, 65, 3]` / `[128]` | Conv1d k=3 pad=1 stride=1 |
| `encoder.1.reparam_conv.weight` / `.bias` | `[64, 128, 3]` / `[64]` | Conv1d k=3 pad=1 stride=2 |
| `encoder.2.reparam_conv.weight` / `.bias` | `[64, 64, 3]` / `[64]` | Conv1d k=3 pad=1 stride=2 |
| `encoder.3.reparam_conv.weight` / `.bias` | `[128, 64, 3]` / `[128]` | Conv1d k=3 pad=1 stride=1 |
| `decoder.rnn.weight_ih` | `[512, 128]` | LSTM，PyTorch 门序 **i, f, g, o**（各 128 行） |
| `decoder.rnn.weight_hh` | `[512, 128]` | 同上 |
| `decoder.rnn.bias_ih` / `bias_hh` | `[512]` / `[512]` | 两个 bias 都加 |
| `decoder.decoder.2.weight` / `.bias` | `[1, 128, 1]` / `[1]` | 输出头 Conv1d 1×1 |

### 1.2 前向流水线（16kHz，输入块 512 样本；8kHz 输入块 256 样本，其余完全相同）

1. **STFT**：对输入块两端各做 **reflect pad 64**（torch `F.pad(mode='reflect')` 语义：不重复边缘点，即左侧 `out[-k] = in[k]`），→ 长度 640（8k 为 384）。
   Conv1d：basis `[130,1,128]`，stride 64，无 pad → `[130, T]`，T=9（8k 为 5）。
   `re = rows[0:65]`，`im = rows[65:130]`（已从 Slice 常量验证）。
   `mag = sqrt(re² + im²)` → `[65, T]`。
2. **Encoder**：4 层 `Conv1d(k=3, pad=1) + ReLU`，stride 依次为 1, 2, 2, 1。
   时间轴：16k 时 9→9→5→3→3；8k 时 5→5→3→2→2。输出 `[128, T']`。
3. **LSTM**：单层，input_size=128，hidden=128，沿时间轴展开 T' 步（16k：3 步；8k：2 步）。
   标准 PyTorch 公式：`i,f,o = σ(...)`，`g = tanh(...)`，`c' = f⊙c + i⊙g`，`h' = o ⊙ tanh(c')`。
   状态 `(h, c)` 跨块保持，由调用方 `reset()` 清零。
4. **Head**：`ReLU → Conv1d(128→1, k=1) → Sigmoid` → 每块输出一个概率（取最后一个时间步；实际上对 T' 个位置都算再取输出，ONNX 输出形状 `[batch, 1]`，等价于取末步）。

### 1.3 每块计算量（16k）≈ 100 万 MAC

STFT 150k + Encoder 458k + LSTM 393k + Head 0.4k → 持续负载约 60 MFLOPS。**正确性优先于性能**，先做对再谈优化。

## 2. 交付物结构

```
silero-vad-rs/
├── PLAN.md                      # 本文件
├── silero_vad.onnx              # 已存在，tools 的输入
├── Cargo.toml
├── .gitignore                   # /target, .venv/
├── assets/
│   ├── silero_vad.bin           # 生成的权重 blob（见 §3，提交进仓库）
│   └── golden_16k.json          # 生成的 golden 数据（见 §4，提交进仓库）
│   └── golden_8k.json
│   └── golden_wav_16k.json      # 真实 wav 逐块概率参考
│   └── aepyx.wav / aepyx_8k.wav # 测试音频（从 silero-vad repo 下载）
├── tools/
│   ├── export_weights.py        # onnx → silero_vad.bin
│   └── gen_golden.py            # onnxruntime → golden json
└── src/
    ├── lib.rs                   # 公共 API 导出
    ├── weights.rs               # bin 格式解析 + Weights 结构
    ├── math.rs                  # sgemm 抽象（accelerate / matrixmultiply 后端）
    ├── stft.rs                  # reflect pad + STFT 幅谱
    ├── conv.rs                  # Conv1d + ReLU
    ├── lstm.rs                  # LSTM cell + 状态
    ├── vad.rs                   # SileroVad 状态机 API
    └── wav.rs                   # 极简 16-bit PCM wav 读取（测试/示例共用）
```

## 3. 权重导出与二进制格式

### 3.1 `tools/export_weights.py`

用已有的 `.venv`（已装 onnx 1.22 + numpy）解析 `silero_vad.onnx`，从图中 Constant 节点属性里提取 §1.1 的张量（两分支取其一，取后校验两分支对应张量逐字节相等，不等则报错），**按对 Rust 最顺手的布局**写出 `assets/silero_vad.bin`：

- `stft_basis`：`[130,128]`（去掉 channel 维，行主序）。
- `enc0_w..enc3_w`：保持 `[Cout, Cin, 3]` 行主序；`enc0_b..enc3_b`。
- `lstm_w`：`[512, 256]`，**导出时拼接**：第 r 行 = `weight_ih[r,:] ++ weight_hh[r,:]`（对应输入向量 `[x(128) | h(128)]`）。
- `lstm_b`：`[512]` = `bias_ih + bias_hh`（导出时预加）。
- `head_w`：`[128]`（压平），`head_b`：标量存为 `[1]`。

### 3.2 bin 格式（小端，极简自定义格式，不用 protobuf/serde）

```
offset 0:  4 字节 magic = "SVAD"
offset 4:  u32 version = 1
offset 8:  u32 n_tensors
然后每个张量：
  u32 name_len, name 的 UTF-8 字节
  u32 ndim, ndim 个 u32 dims
  prod(dims) 个 f32 小端数据
```

Rust 侧 `weights.rs` 手写解析（几十行），校验 magic/version/长度，`include_bytes!("../assets/silero_vad.bin")` 内嵌为默认权重；同时提供 `Weights::from_file(path)` 供外部加载。

## 4. Golden 参考数据（正确性的唯一保障）

### 4.1 `tools/gen_golden.py`

`.venv` 内 `pip install onnxruntime`（仅此用途）。生成两类数据：

1. **合成流（逐层 + 逐块）**，16k 与 8k 各一份（`golden_16k.json` / `golden_8k.json`）：
   - `chunks`：10 个连续块的输入。用 `numpy.random.default_rng(42)` 的 `standard_normal * 0.1`；其中第 5 块全零、第 6 块恒定 0.05，以覆盖静音/直流。
   - 逐块喂给 onnxruntime（state 跨块传递，sr 传对应值），记录：
     - `probs`：10 个最终概率；
     - `state_h` / `state_c`：每块后的最终 h/c（`[10][128]`）；
     - **第 0 块的逐层中间值**：用 onnxruntime 的 intermediate output 能力或按 §1.2 用 numpy 参考实现另算一遍（推荐后者，numpy 参考实现也就 30 行，同时充当可读规格）：`stft_mag [65][T]`、`enc0..enc3` 输出、`head_logits`（sigmoid 前）。
   - JSON 中浮点用 repr 全精度。
2. **真实 wav 端到端（`golden_wav_16k.json`）**：
   - 下载 `https://raw.githubusercontent.com/snakers4/silero-vad/master/examples/c%2B%2B/aepyx.wav` 与 `aepyx_8k.wav` 到 `assets/`。
   - 16k wav 按 512 切块（末尾不足一块的丢弃），逐块过 onnxruntime，输出 `probs` 数组。

### 4.2 容差

- 中间层：atol ≤ 1e-4（fp32 累加顺序差异量级）。
- 最终概率：atol ≤ 1e-4。
- 若实测需要放宽，最多放宽到概率 atol 1e-3，并在测试注释里写明原因。**禁止**为了过测试而放松到 1e-2 量级——那说明实现有 bug。

## 5. Rust 实现要点

### 5.1 `math.rs` — sgemm 抽象

```rust
pub(crate) fn sgemm(m: usize, n: usize, k: usize,
                    a: &[f32],  // [m, k] 行主序
                    b: &[f32],  // [k, n] 行主序
                    c: &mut [f32]); // [m, n]，覆盖写（beta=0）
```

- feature `accelerate`（**默认开启**）：`[target.'cfg(target_os = "macos")'.dependencies] accelerate-src = "0.3"`，用 `#[cfg(all(feature = "accelerate", target_os = "macos"))]` 调 `cblas_sgemm`（行主序 `CblasRowMajor, CblasNoTrans, CblasNoTrans`）。
- 否则走 `matrixmultiply::sgemm`（普通依赖，非 optional），保证任何平台可编译可测试。
- 再加一个 `sgemv` 便捷封装（n=1 情形直接调用 sgemm 即可，不强制）。

### 5.2 `conv.rs` — Conv1d(k=3, pad=1, stride∈{1,2}) + bias + ReLU

im2col 方案：对输出长度 T_out 构造 `[Cin*3, T_out]` 矩阵（pad 处补 0），`W [Cout, Cin*3] @ im2col` 一次 sgemm → `[Cout, T_out]`，再加 bias、ReLU。权重 `[Cout, Cin, 3]` 天然就是这个布局的视图，无需重排。T_out = floor((T_in + 2 - 3)/stride) + 1（与 ONNX 一致）。

STFT 的 basis 卷积（k=128, stride=64, 无 pad）复用同一函数（pad=0 情形）。

### 5.3 `stft.rs`

- `reflect_pad(chunk, 64)`：手写，注意 torch reflect 语义不重复边缘点（`left[i] = chunk[64 - i]` 即 `out` 左段是 `chunk[1..65]` 的逆序；右段对称）。
- 分帧 → `[T, 128]` 或直接在 im2col 里组织成 `[128, T]`，`sgemm(130, T, 128, basis, frames)` → `[130, T]`。
- `mag[i][t] = sqrt(out[i][t]² + out[i+65][t]²)` → `[65, T]`。

### 5.4 `lstm.rs`

- 状态：`h: [f32; 128]`、`c: [f32; 128]`。
- 每步：拼接 `xh = [x | h]`（256）→ `sgemv(lstm_w [512,256], xh) + lstm_b` → 门 `g[0:128]=i, [128:256]=f, [256:384]=g, [384:512]=o` → 按 §1.2 公式更新。sigmoid 用 `1/(1+(-x).exp())`，tanh 用 `f32::tanh`。
- `reset()` 清零。

### 5.5 `vad.rs` — 公共 API

```rust
pub enum SampleRate { Hz8000, Hz16000 }
pub struct SileroVad { /* weights, lstm state, config */ }
impl SileroVad {
    pub fn new(sample_rate: SampleRate) -> Self;           // 内嵌权重
    pub fn with_weights(sample_rate: SampleRate, path: &Path) -> Result<Self, Error>;
    pub fn reset(&mut self);
    pub fn chunk_size(&self) -> usize;                     // 512 / 256
    pub fn process(&mut self, chunk: &[f32]) -> Result<f32, Error>; // 长度不符返回 Err
}
```

- 错误类型：手写 `enum Error`，实现 `std::error::Error` + `Display`，不引 thiserror。
- `process` 内部：stft → encoder → 逐时间步 lstm → 末步 head（relu→dot(head_w)→+bias→sigmoid）。
- 不分配热路径上的重复内存：中间 buffer 作为结构体字段复用（可以在第一版先简单分配，性能非目标；但 API 设计要保证之后能改成复用）。

### 5.6 `wav.rs`

极简 RIFF/WAVE 解析：校验 "RIFF"/"WAVE"，找 `fmt ` 与 `data` chunk，只支持 PCM16 单声道（遇 stereo 报错即可），输出 `Vec<f32>`（/32768 归一化）+ 采样率。约 60 行。

### 5.7 测试 `tests/golden.rs`

- 合成流：load `assets/golden_{16k,8k}.json` → 逐块 `process` → 对比 probs（atol 1e-4）与最终 h/c（atol 1e-4）。
- 第 0 块逐层中间值对比：在 crate 内部把 stft/encoder 暴露为 `#[cfg(test)]` 可见或 `pub(crate)` + 集成测试改为单元测试也行——**方式不限，但必须能逐层断言**。
- 真实 wav：`aepyx.wav` 逐块 vs `golden_wav_16k.json` probs（atol 1e-4）；`aepyx_8k.wav`（8k）同样走 Hz8000 路径，参考值由 gen_golden 一并生成（可放进同一 json 或单独文件）。
- `cargo init --lib --vcs none` 初始化（不要建 git 仓库）。

## 6. 执行顺序（严格按序，每步验证后再继续）

1. `tools/export_weights.py` → 生成 `assets/silero_vad.bin`；打印各张量 shape/均值做 sanity check。
2. `tools/gen_golden.py` → 生成三份 golden json + 下载两个 wav。
3. `cargo init --lib --vcs none`，写 `math.rs` + `weights.rs`，单元测试（sgemm 后端 vs 朴素三重循环对比；weights 解析校验）。
4. `stft.rs` + `conv.rs` + `lstm.rs` + `vad.rs` 逐层实现，**每完成一层就接上 golden 第 0 块中间值断言**，不要攒到最后一起调。
5. 集成测试：合成流 10 块 + 真实 wav 端到端。
6. 收尾：`cargo clippy` 无 warning、`cargo fmt`；在 8k/16k 两条路径都验证；简单 benchmark（`examples/bench.rs` 打印每块耗时与实时倍率即可，不引 criterion）。

## 7. 验收清单

- [ ] `cargo test` 全绿（含逐层中间值、合成流、真实 wav 两条采样率路径）
- [ ] `cargo clippy -- -D warnings` 通过，`cargo fmt --check` 通过
- [ ] 关闭默认 feature（`--no-default-features`）在 matrixmultiply 后端下测试同样全绿
- [ ] 产物无任何推理框架依赖（`cargo tree` 里只有白名单依赖）
- [ ] bench 显示 ≥100× 实时（16k 单块 32ms 音频推理耗时应 < 0.3ms 量级）
