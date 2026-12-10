# QOM 架构说明（Architecture）

本文档介绍 QOM (Qwen 4 on MAC) 的推理引擎、投机解码、分层缓存、协议实现与 CPU 视觉编码设计。功能概述与使用方式见 [README.md](./README.md)。

---

## 1. 整体结构

```mermaid
flowchart LR
    Client["Claude Code / Codex / Cursor / SDK"] --> GW["Axum HTTP 网关<br/>Chat / Messages / Responses"]
    UI["cpui 桌面界面<br/>CPU 渲染 · 0 GPU 占用"] --> GW
    GW -->|"含图片请求"| VIS["CPU 视觉编码器 mmproj<br/>27 层 ViT · Accelerate SGEMM"]
    GW -->|"文本 / 视觉向量"| POOL["FlashKV 分层缓存<br/>Hot RAM LRU + NVMe SSD"]
    VIS --> POOL
    POOL --> ENG["Rust + MLX + Metal 4 引擎<br/>SamLookup + DFlash2 / MTP · JsonGrammar"]
    ENG --> WEIGHTS["14.5 GB Wired 权重 (IQ3_XXS)<br/>+ 21.8 GB SSD mmap PLE N-gram"]
```

设计取舍：
- **CPU 与 GPU 分工**：界面渲染（`cpui`）与视觉编码（`mmproj`）全部放在 CPU 上执行，避免与主模型争抢 GPU Wired 内存配额和带宽。
- **单二进制**：推理引擎、HTTP 网关、桌面 UI、分词器、JSON 语法约束和视觉编码器均编译为单个原生 Rust 可执行文件。

---

## 2. 推理引擎与 Metal 4 算子

针对 `Qwen4-35B-A3B`（`qwen4exp` 架构）在 `mlx-rs` 上实现了完整前向与自定义 Metal 算子：
- **权重与内存管理**：主模型（GSQ-RCO `IQ3_XXS` GGUF，约 14.5 GB）通过 `F_NOCACHE` 读取并锁定在 Metal Wired 内存，减少长时间空闲后的换页退化；21.8 GB 的 Q8_0 PLE N-gram 表留在 SSD 上通过 `mmap` 按 token 查表。
- **量化算子**：直接读取 18 种 ggml 量化格式（`IQ1_M` … `Q8_0` / `BF16` / `F32`），无需转换格式；包含融合 GEMV / GEMM 与 256-top8 MoE 路由聚合内核。
- **序列建模**：
  - Gated DeltaNet（GDN）：单次 kernel 完成卷积、门控与状态递推；
  - QSA 稀疏注意力：配合融合 `RMSNorm`、`RoPE`、`SiLU-Mul` 与无分配 `FastKernel` 派发。

---

## 3. 投机解码（SamLookup + DFlash2 + MTP）

三套草稿源按场景互补，所有草稿由主干单次前向并行验证，不匹配时回滚 KV Cache、DeltaNet 状态与卷积状态，在分布上等价于主干（批量验证与逐 token 解码在近似平票的 token 上可能因浮点舍入顺序产生细微差异）：

1. **DFlash2 块扩散草稿头（`src/model/dflash2.rs`）**：
   - 自动加载模型目录下的 `dflash2/`（兼容 `incoai/Qwen4-35B-A3B-DFlash2` 与 `RadixArk/Qwen4-35B-A3B-Dflash2`），从 Qwen4 主干第 `20, 24, 28, 32, 36` 层捕获 `attn_mix` 输出（与 SGLang `qwen4_exp.py` 一致，经本机 A/B 对照验证接受率显著高于原始残差均值与未偏移层），经 `fc` 投影后写入 5 层 2048 窗口滑动 KV Cache（上限约 10.5 MB），并随会话快照一并保存以保证超 2048 token 多轮回退不丢失缓存。
   - 加载时将 5 层线性权重并行量化为 `Q8_0`（约 284 MB GPU 占用，复用 Metal 4 `QTensor` 算子）；254 MB 的 `CandidateSelector` 词表码本保持 `mmap` 在 CPU 侧（0 GPU 显存），GPU 端通过 `argpartition` 仅回传每槽 top-16 候选（约 8 KB）。
   - 支持双 tap 分组动态卷积（`GroupedConv`）、自适应验证宽度（2–7）与低接受率止损：当近期接受长度偏低时自动退避到 MTP 或单步解码，高熵散文场景仍维持约 45 tok/s（优于 MTP `d=2` 的 44 tok/s，接近基线 48 tok/s）。
2. **SamLookup 后缀自动机（`src/sam.rs`）**：
   - O(1) 实时索引输入上下文与已生成序列，在大段代码编辑、重构和重复 JSON 场景下单步提出 6–12 个草稿 token。
3. **原生 MTP 草稿头（`--draft 1..3`）**：
   - 在 `Hybrid` 模式下与 DFlash2 并存作为自动兜底（用于 SSD 恢复会话或低接受率回退），未放置 `dflash2/` 时作为默认草稿源。

---

## 4. FlashKV 分层缓存与内存保护

参考 [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 实现内存与磁盘两级 KV 管理（`src/kv_store.rs`、`src/model/cache.rs`、`src/server.rs`）：

- **双层存储**：
  - **Hot RAM LRU 池**（1–4 槽）：活跃会话直接复用内存中的 KV 状态。
  - **共享前缀切分**：在 `System + Tools` 与首条 `user` 消息边界自动切分快照，并发子 Agent 可直接复用共同的系统提示词和工具定义。
  - **Cold NVMe SSD 落盘**：被淘汰的会话和检查点以 4 KiB 页对齐的 `.fkv` v2 格式异步写入 `~/Library/Caches/QOM/flashkv/`（支持配额 LRU 清理），唤醒时约 60 ms 恢复完整状态（Attention KV、DeltaNet 递推态、Conv 态与 MTP Cache）。
- **`Q8_0` KV 量化（默认开启）**：
  - 每个 KV 向量按 `max(|x|) / 127` 量化为 `INT8 + FP16 scale`，内存与磁盘体积较 FP16 减少约 48%。
  - QSA 稀疏解码先在 `INT8` 空间按索引 `gather` 约 2048 个 cell，再仅对选中部分反量化。
- **水位线与上下文上限**：
  - 按物理内存自动设定 Hot RAM KV 预算（24–32 GB 机型 1.5 GB，36–48 GB 为 2 GB，64 GB+ 为 4 GB），超限时异步落盘并释放旧槽与 Metal 缓冲。
  - `max_ctx`（默认 32K，可调至 128K）在 prefill 前拦截超长输入，返回 HTTP `400 context_length_exceeded`。

---

## 5. 工具调用与结构化输出

- **并行多工具调用（`src/tokenizer.rs`、`src/server.rs`）**：按 Qwen4 原生 `<tool_call><function=...><parameter=...>` 格式流式解析多个并行调用（兼容 JSON 与 Pythonic 回退格式），映射到三种 API 的工具返回结构。
- **`tool_choice` 约束**：统一支持 `none`、`auto`、`required`（Anthropic `any`）与指定函数名；非思考模式下注入 `<tool_call>\n<function=NAME>\n` 确定性前缀，保证触发目标函数。
- **RFC 8259 JSON 语法约束（`src/grammar.rs`）**：内置无外部依赖的 `JsonGrammar` 下推自动机，针对 `response_format`（`json_object` / `json_schema`）和 Responses `text.format` 对 logits 做合法性掩码（含 greedy 快速通道）。

---

## 6. 纯 CPU 视觉编码器（`mmproj`）

- 实现在 `src/vision.rs`，自动读取模型目录下的 `mmproj-Qwen4-35B-A3B-BF16.gguf`（约 860 MB 常驻 CPU 内存，0 字节 GPU 显存）。
- 完整实现 27 层 Qwen4 ViT（`patch_size=16`、`dim=1152`、`16 heads`、48×48 双线性插值位置编码、2D Vision M-RoPE、`post_ln`、2×2 空间合并与 `mm.0/mm.2` 投影至 2048 维）。
- 矩阵乘调用 macOS `Accelerate` 的 `cblas_sgemm`（走 Apple AMX），多头注意力由 `rayon` 并行执行；图片解码与 32px 对齐缩放使用系统自带 `sips`。
- HTTP 层在 `tokio::task::spawn_blocking` 中执行 CPU 编图，不阻塞 GPU 推理线程；含图片轮次自动跳过后半段 KV 缓存写入，避免不同图片在相同的 `<|image_pad|>` token 上发生前缀冲突。

---

## 7. 代码目录与自检

| 路径 | 说明 |
|---|---|
| `src/gui.rs` | 基于 `cpui` 的原生桌面界面（监控、配置、本地对话、日志、拖拽切模） |
| `src/discover.rs` | 本地模型与 `mmproj` 自动发现、`prefs.json` 读写 |
| `src/server.rs` | 三合一 Axum HTTP 网关（OpenAI Chat / Anthropic Messages / OpenAI Responses） |
| `src/tokenizer.rs` | Qwen4 分段编码、`ToolChoice` 前缀、多工具解析与视觉占位符注入 |
| `src/grammar.rs` | RFC 8259 JSON 语法约束采样器 |
| `src/vision.rs` | 纯 CPU 27 层 Qwen4 ViT 视觉编码器（`Accelerate` AMX） |
| `src/kv_store.rs` | `FlashKV` 磁盘缓存（4 KiB 页对齐读写与 LRU 配额） |
| `src/sam.rs` | 在线后缀自动机（`SamLookup`） |
| `src/engine.rs` | Prefill / Decode、`SamLookup + DFlash2 + MTP` 混合投机、止损回退与 `max_ctx` 检查 |
| `src/model/dflash2.rs` | DFlash2 5 层块扩散草稿模型、分组动态卷积、滑动 KV Cache 与 CPU 码本路径选择器 |
| `src/model/` | `qwen4exp` 前向、Hyper-Connection、GDN、QSA、`Q8_0/FP16` KV Cache、MoE、PLE 与 MTP |
| `src/kernels/` | 量化 GEMV/GEMM/MoE、GDN 递推及自定义 Metal 4 内核 |
| `src/gguf.rs`, `src/quant/` | mmap GGUF v3 解析与 18 种 ggml 量化格式参考实现 |
| `scripts/build-app.sh` | 打包并签名 `dist/QOM.app` |
| `scripts/download.sh` | 模型、PLE N-gram 表、`dflash2` 与 `mmproj` 下载脚本 |
| `scripts/bench_suite.py` | 可复现多场景速度、多轮思考回退、识图与物理内存测试脚本 |

```bash
cargo test --lib --release     # 单元测试
./run.sh selftest              # 正确性自检（内核、分块、回滚、困惑度、MTP 一致性）
./run.sh bench                 # 吞吐测试
```
