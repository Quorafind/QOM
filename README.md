<p align="left">
  <img src="./assets/AppIcon.png" width="76" alt="QOM App Icon" />
</p>

# QOM (Qwen 4 on MAC)

> [GitHub](https://github.com/Quorafind/QOM) · [架构说明](./ARCHITECTURE.md) · [Linux.do 社区](https://linux.do) · [cpui 官网](https://cpui.io) · [模型权重（GGUF）](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Qwen4 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B)

面向 Apple Silicon Mac 的 Qwen4-35B-A3B 本地推理桌面工具与 API 网关。

打开 `QOM.app` 后选择本地模型目录即可运行，支持在 32 GB 内存 Mac 上提供 OpenAI Chat、Anthropic Messages 和 OpenAI Responses 三种接口，可直接接入 Claude Code、Codex CLI、Cursor 等客户端，并支持传入图片截图。

---

## 做了什么

- **图形界面启动**：原生 macOS 桌面应用（界面运行在 CPU 上，不占 GPU 资源）。打开后选择模型目录或拖入窗口即可加载，并自动保存上次配置。
- **单端口支持三种接口**：默认监听 `http://127.0.0.1:8080`，同时提供：
  - OpenAI Chat（`/v1/chat/completions`）：兼容 Cursor、OpenCode、Cherry Studio 等；
  - Anthropic Messages（`/v1/messages`）：兼容 Claude Code、Anthropic SDK；
  - OpenAI Responses（`/v1/responses`）：兼容 Codex CLI、Responses SDK。
- **面向 32 GB 内存的内存控制**：
  - 主模型权重常驻内存（约 14.5 GB），21.8 GB 词典放在磁盘按需读取，长时间静置不易换页掉速；
  - 默认启用 Q8 压缩缓存与内存上限保护（KV 占用减少约 48%），超出上下文上限的请求会直接返回 400 错误。
- **多会话与多 Agent 缓存复用**：内置内存多槽位 + 磁盘缓存，多个 Agent 可共享相同的系统提示词和工具定义，切换会话时从磁盘恢复状态，减少重复计算。
- **工具调用与 JSON 输出**：支持单轮并行调用多个工具、按指定函数名调用，以及严格 JSON 格式约束。
- **纯 CPU 图片编码**：将视觉权重放入模型目录后自动启用，图像编码在 CPU 上完成，不占用模型显存。

---

## 与社区方案的指标与优劣对比

> 注：单流解码速度主要受芯片内存带宽限制（基础版 M6 ~150 GB/s、M2 Pro 200 GB/s、M4 Max 546 GB/s、M3 Ultra 800 GB/s），对比时需结合对应测试硬件和权重格式一起看。

| 方案 | 测试硬件与权重 | 公开 / 实测速度（Decode） | 协议与形态 | 主要优势 | 局限 / 不足 |
|---|---|---|---|---|---|
| **QOM（本项目）** | M6 基础版 32 GB<br>Qwen4-35B `IQ3_XXS` | 48.1–48.9（关投机）<br>66–85（常规混合加速）<br>121–144（代码改写/JSON） | 原生 `.app` + CLI<br>OpenAI / Anthropic / Responses | 32 GB 机型内存占用低（约 16.7 GB 锁定）；三合一接口原生同开；支持内存+磁盘多 Agent 缓存、纯 CPU 识图（0 显存）和严格 JSON 约束 | 仅专注 Qwen4-35B-A3B，不是通用多模型引擎；暂未引入持久 Metal 循环和 DFlash2，高带宽 Max/Ultra 机型极限并发吞吐不及 `sinter` |
| **`llama.cpp`** | M4 Pro / Max 等<br>GGUF（UD-IQ4_XS / Q4 等） | 60–120+（配 MTP，视芯片带宽） | CLI + Web UI<br>以 OpenAI 为主 | 模型生态最全、工程成熟度高、支持 Q4_0 KV / 128K–256K 超长上下文和跨平台部署 | 需要手动配置词典卸载、锁内存、`mmproj` 与 KV 参数；Anthropic / Responses 协议支持不如专用网关完整 |
| **`srbryers/sinter`** | M3 Ultra 96 GB (800 GB/s)<br>Qwen4-35B `4-bit` | ~96.8（无投机）<br>162（均值）/ 216（JSON）<br>362（代码编辑，DFlash2） | Rust 引擎 / 服务端 | Metal 4 持久内核 + DFlash2 块扩散投机，高带宽 Ultra/Max 机型与 8 路并发（186 tok/s）吞吐领先 | 更偏大内存高带宽机型（4-bit 权重占用更大），无三合一桌面工具和磁盘分层缓存 |
| **`chenwainuo/qwen4_fast`** | M2 Pro 16 GB (200 GB/s)<br>Qwen4-35B `IQ3_XXS` | 56.6（HumanEval，DFlash2 + SamLookup） | C++17 CLI / 服务端（Metal & CUDA） | 跨 Apple Silicon 与 NVIDIA GPU（3090 达 482–560 tok/s，5090 峰值 1,679 tok/s），16 GB 机型也可运行 | 偏命令行与极客调优形态，无桌面界面和三合一多 Agent 网关 |
| **`oMLX`** | M4 Pro 24 GB<br>MLX 权重（如 Qwen 27B 级） | ~15.8（贴近原生 `mlx_lm`） | macOS 菜单栏 / 服务端<br>OpenAI + Anthropic | SSD KV 缓存成熟，长上下文复用首字延迟（TTFT）下降明显，支持常见 MLX 模型 | 底层走通用 MLX 路径，跑 Qwen4-35B 缺少专用融合内核，单流解码速度较慢 |
| **`panbanda/higgs`** | Apple Silicon Max / Ultra<br>Qwen3.6-35B `4-bit` MLX | 109（单路）<br>326（8 路连续批处理） | Rust + MLX CLI / 路由仪表盘 | 多路连续批处理吞吐高，自带模型路由与监控面板，支持通用 MLX 模型 | 不支持直读 GGUF（如 IQ3_XXS）和 Qwen4 词典硬盘卸载，无桌面 `.app` 和 CPU 识图 |
| **`ddalcu/mlx-serve`** | Apple Silicon 多机型<br>4-bit MLX / GGUF | 比同权重 LM Studio +26%<br>M4/M5 Max+Ultra 开投机 200–450+ | Zig + MLX / llama.cpp 服务端 | 通用多后端加速，启动轻快，在高带宽 Max/Ultra 机型上配合投机解码速度高 | 命令行服务端形态，未针对 Qwen4 32 GB 机型做三合一桌面端与磁盘多 Agent 分层缓存 |
| **`Pushkinist/rMLX`** | Apple Silicon<br>通用 MLX 模型 | 23.8 – 25.6（Prefill ~725） | Rust + MLX 单二进制服务端<br>OpenAI + Anthropic | 纯 Rust 单文件部署简单，脱离 Python 环境 | 仅支持通用 MLX 权重，无 GGUF 直读、无 Qwen4 专属融合内核与桌面界面 |
| **原版 `mlx_lm`** | M3 Ultra 96 GB (800 GB/s)<br>Qwen4-35B | ~31.2 | Python CLI / 简单服务 | 官方参考实现，上手改动模型代码方便，支持全系列 MLX 模型 | 跑 Qwen4-35B 时 Python 调度与零散 kernel 开销较大，即使在 M3 Ultra 上单流吞吐也偏低 |

### 本机实测指标（M6 基础版 32 GB，IQ3_XXS）

| 项目 | 实测值 |
|---|---|
| 首字填充速度 | 1,215 – 1,232 tok/s |
| 关闭投机基线 | 48.1 – 48.9 tok/s |
| 日常对话 / 推理（混合加速） | 66 – 85 tok/s |
| 代码改写 / 重构 / JSON（混合加速） | 121.4 – 144.2 tok/s |
| 锁定内存占用 | 约 16.7 GB（主权重 14.5 GB + 预留，词典留在 SSD） |
| 冷启动加载时间 | 约 6.5 秒（含纯 CPU 视觉 1.25 秒） |
| 磁盘缓存恢复耗时 | 约 62.9 ms |
| 截图识别（512×192 PNG，纯 CPU 编图） | 编图 0.40s，端到端 0.88 – 0.96s，0 GPU 显存 |
| 工具调用与 JSON 约束 | 并行工具调用、OpenAI/Anthropic 指定工具名、`json_object` 均通过验证 |

---

## 使用方法

### 1. 下载模型

运行下载脚本（支持断点续传，默认包含主模型、词典与 860 MB 视觉权重）：

```bash
./scripts/download.sh
# 使用镜像：HF_BASE=https://hf-mirror.com ./scripts/download.sh
# 跳过视觉权重：MMPROJ=0 ./scripts/download.sh
```

默认保存至 `~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF`，约需 40 GB 磁盘空间。

### 2. 打包并打开应用

```bash
./scripts/build-app.sh
open dist/QOM.app
```

打开后点击 **「选择模型目录…」** 选中模型文件夹（或直接拖入窗口），加载完成后服务会监听在 `http://127.0.0.1:8080`。

### 3. 接入客户端

| 客户端 | 配置方式 |
|---|---|
| Claude Code | `ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local claude` |
| Codex CLI | Base URL：`http://127.0.0.1:8080/v1`，API Key 任意 |
| Cursor / OpenCode / Cline / Roo Code | OpenAI 兼容模式，Base URL：`http://127.0.0.1:8080/v1`，模型名：`qwen4-35b-a3b-gsq-rco-iq3_xxs` |
| Cherry Studio / ChatBox | 填 `http://127.0.0.1:8080/v1`（OpenAI）或 `http://127.0.0.1:8080`（Anthropic） |

### 推荐配置（可在应用「设置」页调整）

| 场景 | 加速模式 | KV 精度 | 上下文上限 | 内存槽位 | 思考强度 |
|---|---|---|---|---:|---|
| 日常使用（默认） | SAM + MTP 混合（8 / 1） | `Q8_0` | `32K` | `3` | `High` / `Low` |
| 代码编辑 / Claude Code | SAM + MTP 混合（12 / 2） | `Q8_0` | `32K` 或 `64K` | `3` 或 `4` | `Low` / `High` |
| 长上下文对话 | SAM + MTP 混合（8 / 1） | `Q8_0` | `64K` 或 `128K` | `2` | `Low` |
| 24 GB 内存机型 | SamLookup（或混合 8 / 1） | `Q8_0` | `16K` 或 `32K` | `1` 或 `2` | `Low` |

### 命令行用法（可选）

```bash
./run.sh                    # 启动桌面应用
./run.sh serve              # 仅启动命令行 HTTP 服务
./run.sh chat               # 终端对话
./run.sh bench              # 吞吐测试
```

环境要求：Apple Silicon Mac（macOS 14+），建议 32 GB 及以上内存；自行编译需安装 Xcode 与 Rust 工具链。

---

## 相关文档与链接

- 架构与代码说明：[ARCHITECTURE.md](./ARCHITECTURE.md)
- 社区讨论：[Linux.do](https://linux.do)
- 桌面框架：[cpui](https://cpui.io) · 模型权重：[ISTA-DASLab GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- 参考项目：[MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) · [sinter](https://github.com/srbryers/sinter) · [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) · [oMLX](https://omlx.ai) · [higgs](https://github.com/panbanda/higgs) · [rMLX](https://github.com/Pushkinist/rMLX) · [mlx-serve](https://github.com/ddalcu/mlx-serve)

## License

[MIT](./LICENSE)
