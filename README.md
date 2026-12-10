<p align="left">
  <img src="./assets/AppIcon.png" width="76" alt="QOM App Icon" />
</p>

# QOM (Qwen 4 on MAC) — Apple Silicon 原生 Rust + MLX 推理与桌面网关

> [GitHub](https://github.com/Quorafind/QOM) · [Linux.do 社区](https://linux.do) · [cpui 官网](https://cpui.io) · [模型权重（ISTA-DASLab GGUF）](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Qwen4 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Apple MLX](https://github.com/ml-explore/mlx)

一个**纯 Rust** 实现的 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)（[GSQ-RCO `IQ3_XXS` GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)）Apple Silicon 高性能推理引擎，结合原生 CPU 渲染界面框架 [**cpui**](https://cpui.io)（零 GPU 显存/算力抢占）与**三合一本地 API 网关**：

- **打开即选、零配置启动**：双击打开 `QOM.app`，直接通过原生文件选择器选中任意本地模型目录或 `.gguf` 文件（也支持直接拖进窗口），自动记住最近使用记录，无需手动挪动模型目录或敲命令行。
- **三大协议原生同开**（同一端口 `http://127.0.0.1:8080`，完整支持 Streaming SSE、Thinking/Reasoning 与原生 Tool Calling）：
  - **OpenAI Chat Completions**：`POST /v1/chat/completions`、`POST /v1/completions`、`GET /v1/models`（兼容 OpenAI SDK、Cursor、OpenCode）
  - **Anthropic Messages**：`POST /v1/messages`、`POST /v1/messages/count_tokens`（原生兼容 **Claude Code**、Anthropic SDK）
  - **OpenAI Responses**：`POST /v1/responses`（支持 `previous_response_id` 会话状态，兼容 **Codex CLI**、Responses SDK）
- **零 GPU 占用的原生桌面 UI（cpui）**：CPU 软渲染界面，不与 MLX / Metal 争抢 GPU 队列与显存带宽；内置实时吞吐/MTP 接受率监控、一键复制地址与配置片段、内置流式对话测试、实时请求日志、拖拽切换模型。
- **融合无损加速引擎（SamLookup + 原生 MTP + FlashKV + Q8_0 KV）**：
  - **SamLookup 后缀自动机**：O(1) 实时匹配对话与代码上下文，在代码改写、重构、JSON 场景单步爆发验证 4–12 个 token（零额外权重、100% 无损）；未命中时无缝回退至**原生 MTP 投机解码**（并采用延迟批量 MTP 同步，SAM 爆发期间零 MTP 开销）。
  - **FlashKV 多 Agent 分层 KV 引擎（Hot RAM + Cold NVMe SSD）**：参考 [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) 的冷热分层与 4 KiB 页对齐思路，内置 1–4 槽 Hot RAM LRU 池 + 异步 NVMe SSD 落盘（`~/Library/Caches/QOM/flashkv/`），并自动在共享 `System + Tools` 边界切分快照——子 Agent 首轮即命中共享前缀，被淘汰或重启后的暂停 Agent 几十毫秒无损恢复全量状态。
  - **高可用内存防护（`Q8_0` KV 量化 + Hot RAM 水位线 + `max_ctx`）**：默认开启逐向量 `Q8_0` INT8 量化 KV Cache（省 ~48% KV 内存与 SSD 空间，QSA 稀疏解码先在 INT8 空间 gather 再仅对选中 ~2048 cell 反量化）；叠加 Hot RAM KV 水位线（32 GB Mac 自动限制 1.5 GB，超限自动异步落盘并释放 Metal 缓冲）与硬上下文上限保护。
- **生产级工具调用与结构化输出**：
  - 支持**单轮并行多工具调用**（Parallel Tool Calls）、三大协议统一 `tool_choice` 强制约束（`none` / `auto` / `required` / 指定函数名，含前缀强制注入），以及零依赖 **RFC 8259 JSON 语法约束采样器（`JsonGrammar`）**，对 `response_format` (`json_object` / `json_schema`) 与 OpenAI Responses `text.format` 100% 保证合法 JSON 输出。
- **纯 CPU 视觉编码器（`mmproj`，0 GPU 显存占用）**：
  - 模型目录放入 `mmproj-Qwen4-35B-A3B-BF16.gguf` 即自动挂载，27 层 Qwen4 ViT 全部运行在 Apple AMX CPU（`Accelerate` `cblas_sgemm` + `rayon`），**0 字节 GPU 显存占用**；OpenAI `image_url`、Anthropic `image` 与 Responses `input_image` 均可直接传报错截图。
- **极致调优的 MLX + Metal 4 内核**：
  - 全链路手写融合量化 GEMV / GEMM / MoE 专家内核（原生直读 IQ1_M…Q8_0 / BF16 / F32 GGUF，无需转换）；
  - 单次 kernel 启动的 Gated DeltaNet 递推、融合 QSA / RMSNorm / RoPE / SiLU-Mul、零分配 `FastKernel` 派发。

---

## 即开即用（macOS `.app`）

### 1. 打包桌面应用

```bash
./scripts/build-app.sh
```

打包完成后会生成 `dist/QOM.app`（已自动 ad-hoc 签名）。

### 2. 双击打开并选择模型

1. 双击 `dist/QOM.app`（或运行 `open "dist/QOM.app"`）。
2. 在主界面点击 **「选择模型目录…」** 或 **「选择 `.gguf` 文件…」**（也可以直接将模型文件夹 / `.gguf` 文件拖入窗口）。
3. 选中模型后立即加载并同时启动三大 API（默认 `http://127.0.0.1:8080`），应用会自动记住你用过的模型与端口/MTP 配置（保存于 `~/Library/Application Support/Qwen4 MLX/prefs.json`），下次可一键加载或随时切换。

---

## 三合一 API 快速接入

默认监听 `http://127.0.0.1:8080`（默认模型 ID：`qwen4-35b-a3b`，兼容任意自定义模型名转发）。

### 1. OpenAI Chat Completions（`/v1/chat/completions`）

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "用一句话介绍你自己"}],
    "stream": true,
    "reasoning_effort": "low"
  }'
```

- 思考过程通过 `reasoning_content` 返回；支持 `tools` / `tool_calls`、前缀状态复用及完整采样参数（`temperature`、`top_p`、`top_k`、`min_p`、`presence_penalty`、`seed`、`max_tokens`、`reasoning_effort`、`enable_thinking`）。

### 2. Anthropic Messages（`/v1/messages`，直连 Claude Code）

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local claude
```

或直接请求：

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 512,
    "thinking": {"type": "enabled", "budget_tokens": 2048},
    "messages": [{"role": "user", "content": "解释下 Gated DeltaNet"}],
    "stream": true
  }'
```

- 完整输出 Anthropic SSE 事件流（`message_start`、`content_block_start/delta/stop` 覆盖 `thinking` / `text` / `tool_use`、`message_delta`、`message_stop`），并支持 `POST /v1/messages/count_tokens` 与 `cache_read_input_tokens`。

### 3. OpenAI Responses（`/v1/responses`，兼容 Codex CLI）

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "input": "写一个 Rust 的二分查找函数",
    "reasoning": {"effort": "low"},
    "stream": true
  }'
```

- 支持 `previous_response_id` 多轮续接、`tools` / `function_call` / `function_call_output` 及完整 Responses SSE 事件流（`response.created`、`response.output_text.delta`、`response.reasoning_summary_text.delta`、`response.function_call_arguments.delta`、`response.completed`）。

### 4. 原生并行 Tool Calling、JSON Grammar 与 CPU 视觉截图

- **并行多工具调用 + `tool_choice`**：按 Qwen4 原生模板（`<tool_call>` / `<function=...>` / `<parameter=...>`）流式拦截解析多个并行函数调用（同时兼容 JSON 与 Pythonic 回退格式），支持 `tool_choice: "none" | "auto" | "required" | {"type":"function","function":{"name":"..."}}`（OpenAI）与 `{"type":"any"|"tool","name":"..."}`（Anthropic）。
- **JSON 语法约束采样**：传入 OpenAI `response_format: {"type":"json_object"|"json_schema"}` 或 Responses `text.format`，解码器通过 RFC 8259 下推自动机掩码 logits，100% 输出合法 JSON，无 Markdown 围栏或多余废话。
- **纯 CPU 视觉编码（0 显存）**：在模型目录放入 `mmproj-Qwen4-35B-A3B-BF16.gguf`（`scripts/download.sh` 默认一并下载），即可通过 OpenAI `image_url`、Anthropic `image` 或 Responses `input_image` 直接传报错截图，27 层 ViT 全程走 Apple AMX CPU，不占主模型 GPU 显存。

---

## 实测性能（Apple M6，32 GB 统一内存）

权重模型为 `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`（~14.5 GB 锁定在 wired 内存 + SSD mmap PLE N-gram 表）：

| 场景 | 吞吐速度 |
|---|---|
| Prefill（首字填充） | **1,215 – 1,232 tok/s** |
| Decode（关闭投机，基线） | **48.1 – 48.9 tok/s**（1.00 tok/step） |
| Decode（原生 MTP `--draft 1 / 2 / 3`） | **71.0 – 85.1 tok/s**（代码/数学/推理） |
| Decode（**`SAM + MTP` 混合加速**，`sam=8, draft=1`） | 常规代码/问答 **66 – 72 tok/s**；代码改写/重构 **121.4 tok/s**（5.83 tok/step） |
| Decode（**`SAM + MTP` 混合加速**，`sam=12, draft=2`） | 代码改写/重构 **144.2 tok/s**（8.24 tok/step，较基线 **2.95×**） |
| 模型加载 | 5 – 8 秒 |

- **MTP / SAM 无损验证**：所有草稿均由主干单次并行验证，不匹配即时回滚 KV Cache、DeltaNet 与卷积状态，贪心输出与关闭投机 **100% 逐字一致**。
- **质量与稳定性**：`quant_selftest` 18 种量化格式 0 误差通过；`qwen4 selftest`（内核、分块、回滚、困惑度、MTP 无损）100% 通过。

---

## 推荐设置（界面内一键切换，自动保存）

| 使用场景 | 加速模式 | SamLookup 爆发 | MTP Draft | LRU 缓存槽位 | Reasoning Effort | 说明 |
|---|---|---:|---:|---:|---|---|
| **日常综合（默认推荐）** | **SAM + MTP 混合** | `8` | `1` | `3` | `High` / `Low` | 常规原创 66–72 tok/s，代码改写/JSON 自动爆发到 120+ tok/s |
| **Claude Code / Codex / 代码重构** | **SAM + MTP 混合** | `12` | `2` | `3` 或 `4` | `Low` / `High` | 大段代码编辑最高 **144+ tok/s**；多槽位防止主线程与子 Agent 互相清空 KV |
| **纯数学 / 复杂逻辑推理** | 原生 MTP 或 混合 | `8` | `2` 或 `3` | `2` | `High` / `XHigh` | 推理链接受率 ~90%+，MTP `2~3` 稳定 81–85 tok/s |
| **中文长文 / 散文写作** | 原生 MTP | — | `1` | `2` | `Off` / `Low` | 散文随机性较高，`draft=1` 收益最稳 |
| **24 GB 内存吃紧机型** | SamLookup（或混合 `draft=1`） | `8` | `0` 或 `1` | `1` 或 `2` | `Low` | 减少缓存槽位与 MTP Cache 占用，避免触发系统 swap |

### 客户端快速接入对照

| 客户端 / 工具 | 接口路径 | 推荐配置 |
|---|---|---|
| **Claude Code** | `POST /v1/messages`（含 `count_tokens`） | `ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local claude` |
| **Codex CLI** | `POST /v1/responses` | Base URL：`http://127.0.0.1:8080/v1`，API Key 任意（支持 `previous_response_id`） |
| **Cursor / OpenCode / Roo Code / Cline** | `POST /v1/chat/completions` | Base URL：`http://127.0.0.1:8080/v1`，Model：`qwen4-35b-a3b-gsq-rco-iq3_xxs` |
| **Cherry Studio / ChatBox / NextChat** | OpenAI 或 Anthropic 均可 | 填 `http://127.0.0.1:8080/v1`（OpenAI）或 `http://127.0.0.1:8080`（Anthropic） |

---

## 命令行用法（保留全部 CLI 能力）

```bash
./run.sh                    # 首次自动检查环境/下载模型/编译，并打开 cpui 桌面应用
./run.sh serve              # 仅启动命令行版三合一 API 服务（http://127.0.0.1:8080）
./run.sh chat               # 终端交互对话
./run.sh run "你好"          # 单次生成
./run.sh bench              # 性能压测（prefill / decode）
./run.sh selftest           # 正确性自检（内核、分块、回滚、困惑度、MTP 无损）
./run.sh --draft 2 serve    # 指定 MTP 草稿步数（0 关闭 / 1 默认 / 2-3 代码数学更快）
./run.sh --effort off chat  # 指定思考强度（xhigh / high / low / off）
```

运行要求：
- Apple Silicon Mac，macOS 14+，建议 32 GB 及以上内存；
- 编译需要 Xcode（含 Metal 编译器）、`cmake` 与 Rust 工具链；
- 磁盘预留约 40 GB（用于模型权重与 Q8_0 N-gram 表；默认下载目录 `~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF`，可通过 `HF_BASE=https://hf-mirror.com` 走镜像）。

---

## 代码结构

| 路径 | 说明 |
|---|---|
| `src/gui.rs` | 基于 `cpui` 的原生 CPU 渲染桌面应用（零 GPU 占用、实时监控、对话测试、日志与拖拽切模） |
| `src/discover.rs` | 本地模型解析、最近模型与偏好持久化（`prefs.json`）及 CLI 路径回退 |
| `src/server.rs` | 三合一 Axum HTTP 网关（OpenAI Chat + Anthropic Messages + OpenAI Responses + 并行 Tool Calling + 截图输入） |
| `src/grammar.rs` | 零依赖 RFC 8259 JSON 下推自动机语法约束采样器（`response_format` 100% 合法 JSON 保证） |
| `src/vision.rs` | 纯 CPU Qwen4 27 层 ViT + 2×2 空间合并视觉编码器（`Accelerate` AMX `cblas_sgemm`，0 GPU 显存） |
| `src/tokenizer.rs` | Qwen4 分段编码、`ToolChoice` 强制前缀、多工具解析与视觉 `<\|image_pad\|>` 注入 |
| `src/kv_store.rs` | `FlashKV` 多 Agent 分层 KV 引擎（支持 Q8_0 / FP16 的 4 KiB 页对齐 NVMe SSD 落盘/恢复 + LRU 配额） |
| `src/sam.rs` | 在线后缀自动机（`SamLookup`），O(1) 上下文最长后缀检索爆发草稿 |
| `src/engine.rs` | Prefill / Decode / `SamLookup + MTP` 混合无损投机解码与前缀状态复用 |
| `src/model/` | `qwen4exp` 完整前向（4 路 Hyper-Connection、GDN、QSA 稀疏注意力、256-top8 MoE、PLE、MTP 与回滚） |
| `src/kernels/` | 融合量化 GEMV/GEMM/MoE、GDN 递推及自定义 Metal 4 内核 |
| `src/gguf.rs`, `src/quant/` | mmap GGUF v3 解析与 18 种 ggml 量化格式 CPU 参考实现 |
| `scripts/build-app.sh` | 一键打包并签名 `dist/QOM.app` |
| `scripts/download.sh` | 模型与 PLE N-gram 表断点续传下载脚本 |

## 相关链接与社区参考

- 社区讨论：[Linux.do](https://linux.do)
- 原生 CPU UI 框架：[cpui](https://cpui.io)（[DEEIX-AI/cpui](https://github.com/DEEIX-AI/cpui)）
- 模型权重与分词器：[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- 底层框架：[Apple MLX](https://github.com/ml-explore/mlx) · [mlx-rs](https://github.com/oxideai/mlx-rs)
- 社区同类灵感参考：[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) · [srbryers/sinter](https://github.com/srbryers/sinter) · [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) · [oMLX](https://omlx.ai) · [panbanda/higgs](https://github.com/panbanda/higgs) · [Pushkinist/rMLX](https://github.com/Pushkinist/rMLX) · [ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve)

## License

[MIT](./LICENSE)
