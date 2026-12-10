<p align="left">
  <img src="./assets/AppIcon.png" width="76" alt="QOM App Icon" />
</p>

# QOM (Qwen 4 on MAC)

> [GitHub](https://github.com/Quorafind/QOM) · [架构与技术细节](./ARCHITECTURE.md) · [Linux.do 社区](https://linux.do) · [cpui 官网](https://cpui.io) · [模型权重（GGUF）](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Qwen4 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B)

**专为 Mac（Apple Silicon）打造的 Qwen4-35B-A3B 开箱即用桌面工具与本地 API 网关。**

双击打开 `QOM.app`，选一下本地模型文件夹，立刻就能在 **32 GB 内存的 Mac** 上稳定跑起 35B 模型，同时兼容 **Claude Code、Codex CLI、Cursor、OpenCode** 等主流客户端，并且支持**直接传报错截图**。

---

## 做了什么

- **打开就能用**：原生 macOS 桌面应用（零 GPU 抢占），不用背命令行、不用挪模型目录，点一下选文件夹（或直接拖进窗口）立即启动，自动记住上次配置。
- **一个端口，三大接口全兼容**：默认 `http://127.0.0.1:8080` 同时提供：
  - **OpenAI Chat**（`/v1/chat/completions`）— 接 Cursor / OpenCode / Cherry Studio
  - **Anthropic Messages**（`/v1/messages`）— 直连 **Claude Code**
  - **OpenAI Responses**（`/v1/responses`）— 直连 **Codex CLI**
- **32 GB Mac 长时间稳定跑，不易爆内存**：
  - 权重常驻内存（约 14.5 GB），21.8 GB 词典放在硬盘按需读取，隔夜不掉速；
  - 默认开启压缩缓存与内存水位保护（省近一半缓存内存），超长请求自动报错拦截而不是把整机卡死。
- **多 Agent 并发不互相冲缓存**：内置「内存 + 硬盘」双层缓存，主线程和子 Agent 共享系统提示词与工具列表，切换任务几乎不用重算。
- **写代码与工具调用更稳**：支持单轮并行调多个工具、按指定函数名强制调用，以及严格合法 JSON 输出（不会夹带多余文字或 Markdown 符号）。
- **直接发报错截图，0 显存占用**：把视觉文件放到模型目录里即可自动开启，纯 CPU 识图（约 0.4 秒），完全不占模型显存。

---

## 与常见方案的实测指标对比

测试基准：Apple Silicon 32 GB 统一内存，运行 `Qwen4-35B-A3B-IQ3_XXS`（~14.5 GB）。

| 对比维度 | **QOM (本项目)** | 通用 `llama.cpp` | 常见 Python / MLX 服务端 |
|---|---|---|---|
| **常规生成速度** | **66 – 85 tok/s** | ~45 – 65 tok/s（同 32 GB 机型） | ~40 – 55 tok/s |
| **代码改写 / 重构速度** | **121 – 144 tok/s**（无损加速，最高 2.95×） | ~50 – 75 tok/s | ~40 – 55 tok/s |
| **首字填充（Prefill）** | **1,215 – 1,232 tok/s** | ~900 – 1,200 tok/s | ~700 – 1,000 tok/s |
| **冷启动加载时间** | **6.5 秒**（含 CPU 视觉 1.25 秒） | ~8 – 15 秒 | ~10 – 20 秒 |
| **32 GB Mac 内存占用** | **~16.7 GB 锁定**（词典走硬盘 + KV 省 48%） | 需手动调参卸载词典/压 KV，否则易 OOM | 常见 4-bit 需 20+ GB，32 GB 吃紧 |
| **三合一 API（含 Claude Code / Codex）** | **原生内置**（OpenAI + Anthropic + Responses） | 仅 OpenAI 为主（Anthropic/Responses 需反代） | 多数仅 OpenAI |
| **多 Agent 缓存复用** | **内存多槽 + 硬盘 60ms 极速恢复** | 单/多槽纯内存（淘汰即重算） | 多数单会话前缀缓存 |
| **报错截图识图（0 显存）** | **内置纯 CPU 识图（~0.4s，0 GPU 显存）** | 需额外配 `--mmproj` 与 `--no-mmproj-offload` | 多数不支持 GGUF 视觉或占显存 |
| **桌面界面与上手门槛** | **双击 `.app` 选模型即用（界面 0 GPU 占用）** | 命令行参数配置 | 命令行 + Python 环境配置 |

### 核心实测指标一览

| 指标 | 实测数据 |
|---|---|
| 首字填充速度 | **1,215 – 1,232 tok/s** |
| 关闭加速基线 | 48.1 – 48.9 tok/s |
| 日常问答 / 逻辑推理（混合加速） | **66 – 85 tok/s** |
| 代码改写 / 重构 / JSON（混合加速） | **121.4 – 144.2 tok/s**（100% 无损一致） |
| 硬盘缓存唤醒耗时 | **~62.9 ms**（比重新计算快一个量级） |
| 纯 CPU 识图耗时（512×192 报错截图） | **0.40s 编图 / 0.88–0.96s 端到端出结果**（0 GPU 显存） |
| 工具调用与 JSON 约束 | 并行多工具、OpenAI/Anthropic 强制指定工具、严格 JSON 100% 通过 |

---

## 怎么用

### 第一步：准备模型文件

运行一键下载脚本（支持断点续传，自动下载主模型、词典与 860 MB 视觉文件）：

```bash
./scripts/download.sh
# 国内可加镜像：HF_BASE=https://hf-mirror.com ./scripts/download.sh
# 不需要识图可加：MMPROJ=0 ./scripts/download.sh
```

默认下载到 `~/models/Qwen4-35B-A3B-GSQ-RCO-GGUF`（约需 40 GB 磁盘空间）。

### 第二步：打包并打开桌面应用

```bash
./scripts/build-app.sh
open dist/QOM.app
```

打开窗口后，点击 **「选择模型目录…」** 选中刚才下载的文件夹（也可以直接把文件夹拖进窗口），等待约 6–8 秒加载完成，服务就自动在 `http://127.0.0.1:8080` 就绪了。

### 第三步：接入你的常用客户端

| 客户端 | 怎么配 |
|---|---|
| **Claude Code** | 终端运行：`ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local claude` |
| **Codex CLI** | Base URL 填 `http://127.0.0.1:8080/v1`，API Key 随便填 |
| **Cursor / OpenCode / Cline / Roo Code** | OpenAI 兼容模式，Base URL：`http://127.0.0.1:8080/v1`，模型名：`qwen4-35b-a3b-gsq-rco-iq3_xxs` |
| **Cherry Studio / ChatBox** | 选 OpenAI（填 `http://127.0.0.1:8080/v1`）或 Anthropic（填 `http://127.0.0.1:8080`）均可 |

### 推荐设置（应用「设置」页一键切换）

| 使用场景 | 加速模式 | KV 精度 | 上下文上限 | 内存槽位 | 思考强度 |
|---|---|---|---|---:|---|
| **日常综合（默认）** | SAM + MTP 混合（8 / 1） | `Q8_0` | `32K` | `3` | `High` / `Low` |
| **Claude Code / 代码重构** | SAM + MTP 混合（12 / 2） | `Q8_0` | `32K` 或 `64K` | `3` 或 `4` | `Low` / `High` |
| **长文档 / 超长对话** | SAM + MTP 混合（8 / 1） | `Q8_0` | `64K` 或 `128K` | `2` | `Low` |
| **24 GB 内存机型** | SamLookup（或混合 8 / 1） | `Q8_0` | `16K` 或 `32K` | `1` 或 `2` | `Low` |

### 命令行快捷方式（可选）

如果更习惯终端，不打开界面也能直接跑：

```bash
./run.sh                    # 启动桌面应用
./run.sh serve              # 仅启动命令行版三合一 API 服务
./run.sh chat               # 终端直接对话
./run.sh bench              # 跑一次速度测试
```

环境要求：Apple Silicon Mac（macOS 14+），建议 32 GB 及以上内存；从源码编译需 Xcode 与 Rust 工具链。

---

## 更多文档与链接

- 底层实现与代码结构见 [**ARCHITECTURE.md**](./ARCHITECTURE.md)
- 社区讨论：[Linux.do](https://linux.do)
- 桌面框架：[cpui](https://cpui.io) · 权重：[ISTA-DASLab GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- 社区灵感参考：[MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) · [sinter](https://github.com/srbryers/sinter) · [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) · [oMLX](https://omlx.ai) · [higgs](https://github.com/panbanda/higgs) · [rMLX](https://github.com/Pushkinist/rMLX) · [mlx-serve](https://github.com/ddalcu/mlx-serve)

## License

[MIT](./LICENSE)
