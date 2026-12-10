# QOM 架构与技术实现（Architecture）

本文档说明 **QOM (Qwen 4 on MAC)** 的底层推理引擎、无损加速、多 Agent 分层缓存、协议层高可用与纯 CPU 视觉编码设计。快速上手与实测对比请直接看 [README.md](./README.md)。

---

## 1. 整体架构

```mermaid
flowchart LR
    Client["Claude Code / Codex / Cursor / OpenAI SDK"] --> GW["Axum 三合一 HTTP 网关<br/>Chat / Messages / Responses"]
    UI["cpui 原生桌面界面<br/>100% CPU 渲染 · 0 GPU 占用"] --> GW
    GW -->|"含图片请求"| VIS["纯 CPU 视觉编码器 mmproj<br/>27 层 ViT · Apple AMX SGEMM · 0 显存"]
    GW -->|"纯文本 / 注入视觉向量"| POOL["FlashKV 分层缓存引擎<br/>Hot RAM LRU + Cold NVMe SSD"]
    VIS --> POOL
    POOL --> ENG["Rust + MLX + Metal 4 推理引擎<br/>SamLookup + MTP 混合投机 · JsonGrammar"]
    ENG --> WEIGHTS["14.5 GB Wired 权重 (IQ3_XXS)<br/>+ 21.8 GB SSD mmap PLE N-gram"]
```

核心设计原则：
- **CPU / GPU 职责完全隔离**：界面渲染（`cpui`）与视觉编码（`mmproj`）全部运行在 CPU 上，不与主模型争抢 Apple Silicon 统一内存的 GPU Wired 配额和显存带宽。
- **单二进制、零运行时依赖**：主引擎、HTTP 网关、桌面 UI、分词器、JSON 语法约束采样器、视觉编码器全部编译进同一个 Rust 原生二进制。

---

## 2. 推理引擎与 Metal 4 内核

基于 Apple Silicon 统一内存与 `mlx-rs`，针对 `Qwen4-35B-A3B`（`qwen4exp` 架构）实现了全链路定制算子：
- **权重与内存布局**：主干模型（GSQ-RCO `IQ3_XXS` GGUF，~14.5 GB）通过 `F_NOCACHE` 直读并锁定在 Metal Wired 内存（防止 macOS 隔夜换页掉速）；21.8 GB 的 Q8_0 PLE N-gram 词典保持在 NVMe SSD 上通过 `mmap` 按 token 按需查表，几乎零常驻内存开销。
- **手写量化算子**：原生直读 18 种 ggml 量化格式（`IQ1_M` … `Q8_0` / `BF16` / `F32`），无需权重转换；手写融合 GEMV / GEMM 与 256-top8 MoE 专家路由与聚合内核。
- **混合序列建模**：
  - **Gated DeltaNet（GDN）**：单次 Metal kernel 完成卷积、门控与状态递推，减少启动开销；
  - **QSA 稀疏注意力**：配合融合 `RMSNorm` + `RoPE` + `SiLU-Mul` 与零分配 `FastKernel` 派发。

---

## 3. 无损混合投机解码（SamLookup + 原生 MTP）

结合两套互补的草稿生成器，所有草稿均由主干网络单次前向并行验证，不匹配时精确回滚 KV Cache、DeltaNet 递推状态与卷积状态，贪心输出与关闭投机 **100% 逐 token 一致**：

1. **SamLookup 后缀自动机（`src/sam.rs`）**：
   - O(1) 实时索引整个对话、输入代码与已生成内容，命中历史最长后缀时单步爆发提出 4–12 个草稿 token（零额外权重）。
   - 在代码重构、文件编辑、重复结构与 JSON 场景下最高达到 **8.24 tok/step（144.2 tok/s）**。
   - **延迟批量 MTP 同步**：SAM 爆发期间跳过逐 token 的 MTP 维护，未命中回退时再一次性批量同步 MTP 状态，消除无谓开销。
2. **原生 MTP 草稿头（`--draft 1..3`）**：
   - 当上下文为全新原创文本、SamLookup 未命中时，自动回退至 Qwen4 内置 Multi-Token Prediction 草稿头，在常规推理与代码生成下保持 **66–85 tok/s**。

---

## 4. FlashKV 分层缓存与高可用内存防护

参考 [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 的多 Agent 冷热分层设计（`src/kv_store.rs`、`src/model/cache.rs`、`src/server.rs`）：

- **双层存储（Hot RAM + Cold NVMe SSD）**：
  - **Hot RAM LRU 池**（1–4 槽）：活跃 Agent 直接零拷贝命中内存 KV 状态。
  - **共享前缀自动切分**：在 `System + Tools` 与首个 `user` 边界自动零成本切分快照，多个并发子 Agent 首轮即可共享系统提示词与工具定义的 KV，避免重复 prefill。
  - **Cold NVMe SSD 落盘**：被淘汰的会话与检查点通过 4 KiB 页对齐的 `.fkv` v2 二进制格式异步写入 `~/Library/Caches/QOM/flashkv/`（支持配额 LRU 淘汰），暂停 Agent 唤醒时几十毫秒恢复完整状态（含 Attention KV、DeltaNet 递推态、Conv 态与 MTP Cache）。
- **`Q8_0` KV Cache 量化（默认开启）**：
  - 对每个 KV 向量按 `max(|x|) / 127` 量化为 `INT8 + FP16 scale`，相比 FP16 节省 **~48% 内存与 SSD 空间**。
  - QSA 稀疏解码阶段先在 `INT8` 空间按索引 `gather` 选中的 ~2048 个 cell，再仅对这小部分反量化，几乎不增加解码耗时。
- **Hot RAM 水位线与 `max_ctx` 硬上限**：
  - 自动按本机物理内存设定 Hot RAM KV 预算（24–32 GB 机型默认 1.5 GB，36–48 GB 为 2 GB，64 GB+ 为 4 GB），超限时自动异步落盘并释放旧槽与 Metal 缓冲池。
  - `max_ctx`（默认 32K，可调至 128K）在 prefill 前即拦截超长请求，返回标准 HTTP `400 context_length_exceeded`，杜绝 OOM 崩溃。

---

## 5. 工具调用与结构化输出高可用

- **并行多工具调用（`src/tokenizer.rs`、`src/server.rs`）**：完整支持 Qwen4 原生 `<tool_call><function=...><parameter=...>` XML 协议（并兼容 JSON / Pythonic 回退解析），流式拦截器支持单轮输出多个并行 `tool_calls` / `tool_use` / `function_call`。
- **三大协议统一 `tool_choice`**：支持 `none`、`auto`、`required`（Anthropic `any`）与指定函数名（OpenAI `{"type":"function",...}` / Anthropic `{"type":"tool","name":...}`）；非思考模式下直接注入 `<tool_call>\n<function=NAME>\n` 确定性前缀，保证 100% 触发目标函数。
- **RFC 8259 JSON 语法约束采样（`src/grammar.rs`）**：内置零依赖下推自动机 `JsonGrammar`，针对 OpenAI `response_format`（`json_object` / `json_schema`）和 OpenAI Responses `text.format` 逐 token 掩码非法 logits（含 greedy 快速通道），彻底杜绝 Markdown 代码围栏与非法 JSON 截断。

---

## 6. 纯 CPU 视觉编码器（`mmproj`，0 GPU 显存）

- 实现于 `src/vision.rs`，自动加载模型目录中的 `mmproj-Qwen4-35B-A3B-BF16.gguf`（~860 MB 驻留普通 CPU 内存，**0 字节 GPU 显存**）。
- 完整实现 Qwen4 27 层 ViT（`patch_size=16`, `dim=1152`, `16 heads`, 48×48 双线性插值位置编码 + 2D Vision M-RoPE + `post_ln` + 2×2 空间合并 + `mm.0/mm.2` 投影至 2048 维）。
- 矩阵乘全部调用 macOS `Accelerate` 框架的 `cblas_sgemm`（自动走 Apple AMX 矩阵协处理器）+ `rayon` 多核注意力；图像解码与 32px 对齐智能缩放调用 macOS 原生 `sips`。
- HTTP 层在 `tokio::task::spawn_blocking` 中异步完成 CPU 编图，不阻塞主 GPU 推理队列；图片轮次自动跳过后半段 KV 缓存写入，防止不同截图在相同 `<|image_pad|>` token 上发生前缀碰撞。

---

## 7. 代码结构与自检

| 路径 | 职责 |
|---|---|
| `src/gui.rs` | 基于 `cpui` 的原生 CPU 渲染桌面应用（监控、设置、本地对话、日志、拖拽切模） |
| `src/discover.rs` | 本地模型与 `mmproj` 自动发现、`prefs.json` 持久化 |
| `src/server.rs` | 三合一 Axum HTTP 网关（OpenAI Chat / Anthropic Messages / OpenAI Responses） |
| `src/tokenizer.rs` | Qwen4 分段编码、`ToolChoice` 前缀强制、并行多工具解析与视觉占位符注入 |
| `src/grammar.rs` | 零依赖 RFC 8259 JSON 下推自动机语法约束采样器 |
| `src/vision.rs` | 纯 CPU 27 层 Qwen4 ViT 视觉编码器（`Accelerate` AMX，0 显存） |
| `src/kv_store.rs` | `FlashKV` 多 Agent 分层存储（4 KiB 页对齐 NVMe SSD 落盘/恢复 + LRU 配额） |
| `src/sam.rs` | 在线后缀自动机（`SamLookup`） |
| `src/engine.rs` | Prefill / Decode / `SamLookup + MTP` 混合投机、状态回滚与 `max_ctx` 保护 |
| `src/model/` | `qwen4exp` 前向、4 路 Hyper-Connection、GDN、QSA、`Q8_0/FP16` KV Cache、MoE、PLE 与 MTP |
| `src/kernels/` | 融合量化 GEMV/GEMM/MoE、GDN 递推及自定义 Metal 4 内核 |
| `src/gguf.rs`, `src/quant/` | mmap GGUF v3 解析与 18 种 ggml 量化格式参考实现 |
| `scripts/build-app.sh` | 一键打包并签名 `dist/QOM.app` |
| `scripts/download.sh` | 模型、PLE N-gram 表与 `mmproj` 断点续传下载脚本 |

### 开发与自检命令

```bash
cargo test --lib --release     # 单元测试（JSON 语法、工具解析、SAM、FlashKV、Vision）
./run.sh selftest              # 端到端正确性自检（内核、分块、回滚、困惑度、MTP 无损）
./run.sh bench                 # Prefill / Decode 吞吐压测
```
