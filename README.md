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

## 与常见方案的指标对比

测试环境：Apple Silicon 32 GB 统一内存，模型为 `Qwen4-35B-A3B-IQ3_XXS`（约 14.5 GB）。其余方案数据为同档 32 GB 机型上的常见实测区间，供参考。

| 维度 | QOM | `llama.cpp` | 常见 Python / MLX 服务端 |
|---|---|---|---|
| 常规生成速度 | 66 – 85 tok/s | 45 – 65 tok/s | 40 – 55 tok/s |
| 代码改写 / 重构速度 | 121 – 144 tok/s（无损） | 50 – 75 tok/s | 40 – 55 tok/s |
| 首字填充（Prefill） | 1,215 – 1,232 tok/s | 900 – 1,200 tok/s | 700 – 1,000 tok/s |
| 冷启动加载时间 | 约 6.5 秒（含 CPU 视觉 1.25 秒） | 约 8 – 15 秒 | 约 10 – 20 秒 |
| 32 GB 机型内存占用 | 约 16.7 GB 锁定（词典在磁盘，KV 压缩） | 需手动配置词典卸载与 KV 量化 | 4-bit 常见需 20+ GB |
| 协议支持 | OpenAI Chat / Anthropic / Responses | 以 OpenAI 为主 | 多数仅 OpenAI |
| 多 Agent 缓存 | 内存多槽 + 磁盘恢复（约 63 ms） | 纯内存单/多槽 | 多数为单会话前缀缓存 |
| 截图输入 | 自动挂载纯 CPU 视觉（约 0.4s，0 显存） | 需手动配置 `--mmproj` 与卸载参数 | 多数不支持 GGUF 视觉或占用显存 |
| 使用方式 | 桌面应用选目录启动，同时保留 CLI | 命令行启动 | 命令行 + Python 环境 |

### 本机实测指标

| 项目 | 实测值 |
|---|---|
| 首字填充速度 | 1,215 – 1,232 tok/s |
| 关闭投机基线 | 48.1 – 48.9 tok/s |
| 日常对话 / 推理（混合加速） | 66 – 85 tok/s |
| 代码改写 / 重构 / JSON（混合加速） | 121.4 – 144.2 tok/s |
| 磁盘缓存恢复耗时 | 约 62.9 ms |
| 截图识别（512×192 PNG，纯 CPU 编图） | 编图 0.40s，端到端 0.88 – 0.96s，0 GPU 显存 |
| 工具调用与 JSON 约束 | 并行工具调用、指定工具名、`json_object` 均通过验证 |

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
