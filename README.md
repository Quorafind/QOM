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

> 注：单流解码速度主要受芯片内存带宽影响（M6 基础版 ~150 GB/s、M2 Pro 200 GB/s、M4 Pro 273 GB/s、M4 Max 546 GB/s、M3 Ultra 800 GB/s）。

| 方案 | 实测 / 公开速度（括号内为硬件与权重） | 优势 | 不足 |
|---|---|---|---|
| **QOM（本项目）** | 48 tok/s 关投机 / **61–110 tok/s** 常规（DFlash2）/ **45 tok/s** 高熵中文散文（M6 32 GB, IQ3_XXS） | 进程物理内存约 15–17 GB；原生 `.app`；三接口同开；内置 DFlash2 + SAM + MTP 自动兜底、内存+SSD 多 Agent 缓存、纯 CPU 识图（0 显存） | 仅支持 Qwen4-35B-A3B；未引入持久 Metal 循环，高带宽 Max/Ultra 机型极限并发不及 `sinter` |
| **`llama.cpp`** | 60–120+ tok/s（M4 Pro / Max, 配 MTP） | 模型生态全；支持 Q4 KV 与 128K–256K 超长上下文；跨平台成熟 | 需手动调参（词典卸载/锁内存/mmproj）；桌面与 Anthropic/Responses 支持弱于专用网关 |
| **`srbryers/sinter`** | 97 tok/s 无投机 / 162–362 tok/s（M3 Ultra 96 GB, 4-bit, DFlash2） | Metal 4 持久内核 + DFlash2，高带宽大内存机型与多路并发吞吐最高 | 偏高配大内存机型（4-bit 占内存大）；无桌面端与磁盘分层缓存 |
| **`chenwainuo/qwen4_fast`** | 56.6 tok/s（M2 Pro 16 GB, IQ3_XXS, DFlash2+SAM） | 支持 Metal 与 CUDA（3090 482–560 / 5090 1,679 tok/s）；16 GB 可跑 | 纯命令行形态；无桌面端与三合一多 Agent 网关 |
| **`oMLX`** | ~15.8 tok/s（M4 Pro 24 GB, 27B MLX） | SSD KV 缓存成熟，长上下文复用首字快；支持常见 MLX 模型 | 走通用 MLX 路径，跑 Qwen4 缺少专用内核，解码偏慢 |
| **`panbanda/higgs`** | 109 tok/s 单路 / 326 tok/s 8 路（Max/Ultra, 35B 4-bit MLX） | 连续批处理吞吐高；带模型路由与监控面板 | 不支持 GGUF 直读与词典磁盘卸载；无桌面 `.app` |
| **`ddalcu/mlx-serve`** | 比 LM Studio +26% / 200–450+ tok/s（M4/M5 Max+Ultra, 开投机） | Zig 轻量化多后端，高带宽机型速度快 | 命令行服务端；无 Qwen4 专属桌面端与多 Agent 磁盘缓存 |
| **`Pushkinist/rMLX`** | 23.8–25.6 tok/s（Apple Silicon, 通用 MLX） | 纯 Rust 单二进制，不依赖 Python | 仅通用 MLX 权重，无 GGUF 与 Qwen4 专用算子 |
| **原版 `mlx_lm`** | ~31.2 tok/s（M3 Ultra 96 GB, Qwen4-35B） | 官方参考实现，易改代码，模型覆盖全 | Python 与碎 kernel 开销大，单流速度明显偏低 |

### 本机可复现实测（M6 基础版 32 GB，IQ3_XXS，Q8_0 KV）

以下数据均可通过仓库内的 [`scripts/bench_suite.py`](./scripts/bench_suite.py) 一键复现（热身后单轮 256 tokens，`temperature=0.0`；OpenAI Chat 响应的 `timings` 中含 SAM / DFlash2 / MTP 分来源草稿计数）：

| 场景 | 关闭加速 | 原生 MTP (`d=2`) | DFlash2 | Hybrid (`SAM+DFlash2+MTP`) |
|---|---:|---:|---:|---:|
| 数学推导（`math`） | 47.6 tok/s | 75.2 tok/s | 109.6 tok/s | 107.5 tok/s |
| 原创 Rust 编码（`rust_code`） | 48.3 tok/s | 75.3 tok/s | 90.7 tok/s | 78.8 tok/s |
| 中文技术问答（`zh_qa`） | 48.0 tok/s | 65.7 tok/s | 62.8 tok/s | 61.3 tok/s |
| 高熵中文散文（`zh_prose`） | 47.3 tok/s | 43.8 tok/s | 44.4 tok/s | 45.1 tok/s |
| 进程物理内存占用（`top mem`，含最多 2 GB MLX 缓冲缓存，会有波动） | 14 GB | 15 GB | 15–17 GB | 16 GB |

其他实测参考：
- 首字填充（Prefill，512 tok）：约 1,215 tok/s（`./run.sh bench`）；
- 冷启动加载：主模型约 5.6 秒，DFlash2 约 0.32 秒，纯 CPU 视觉约 1.25 秒；
- 多轮思考回归（首轮生成 2,250 tokens，后续轮次剥离思考内容触发快照回退）：第 2 / 3 轮仍保持缓存命中，DFlash2 继续起草（与 MTP 交替），55.1 / 55.3 tok/s；
- 截图识别（512×192 PNG，纯 CPU 编图）：编图约 0.40 秒，端到端约 0.88–0.96 秒，不占 GPU 显存；
- 工具调用与 JSON 约束：并行多工具调用、OpenAI/Anthropic 指定工具名、`json_object` 均通过验证；
- 投机验证在**分布上等价于主干**（同模式下重复运行确定一致；批量验证与逐 token 解码在近似平票的 token 上可能因浮点舍入顺序产生细微差异）。

---

## 使用方法

### 1. 下载模型

运行下载脚本（支持断点续传，默认包含主模型、词典、790 MB DFlash2 草稿权重与 860 MB 视觉权重）：

```bash
./scripts/download.sh
# 使用镜像：HF_BASE=https://hf-mirror.com ./scripts/download.sh
# 跳过视觉或 DFlash2：MMPROJ=0 DFLASH2=0 ./scripts/download.sh
```

默认保存至 `~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF`，约需 40 GB 磁盘空间。

### 2. 打包并打开应用

```bash
./scripts/build-app.sh
open dist/QOM.app
```

也可以直接从 [Releases](https://github.com/Quorafind/QOM/releases) 下载打包好的 `QOM.app`（Apple Silicon，ad-hoc 签名）：首次打开若被拦截，到「系统设置 → 隐私与安全性」点「仍要打开」，或执行 `xattr -dr com.apple.quarantine /Applications/QOM.app`。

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
| 日常综合 / Claude Code（默认） | 混合加速（有 `dflash2/` 时用 SAM + DFlash2 + MTP 兜底；否则 SAM + MTP） | `Q8_0` | `32K` 或 `64K` | `3` | `High` / `Low` |
| 数学推理 / 编程为主 | DFlash2（或混合加速） | `Q8_0` | `32K` 或 `64K` | `3` | `High` / `Low` |
| 纯中文长文写作 | 原生 MTP（`draft=1`）或关闭 | `Q8_0` | `64K` | `2` | `Off` / `Low` |
| 24 GB 内存机型 | SamLookup（或 MTP `draft=1`，可加 `--no-dflash2`） | `Q8_0` | `16K` 或 `32K` | `1` 或 `2` | `Low` |

### 命令行用法（可选）

```bash
./run.sh                         # 启动桌面应用
./run.sh serve                   # 仅启动命令行 HTTP 服务
./run.sh chat                    # 终端对话
./run.sh bench                   # 固定英文吞吐测试
python3 scripts/bench_suite.py   # 复现多场景 + 多轮 + 内存占用测试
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
