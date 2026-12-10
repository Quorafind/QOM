# uu-keepalive：内存耗尽时保住 UU 远程

模型这类大进程把内存撑爆时，macOS 会陷入 swap 抖动：所有进程都在等换页，UU 远程也跟着卡住、掉线，但它的进程其实一个都没死（launchd 本来就会拉起死掉的 UU 进程）。所以保活的关键是不让系统卡到那一步。`uu-keepalive` 是一个 root 守护进程，做三件事：

1. **内存紧急刹车**：每秒检查一次，满足以下任一条件就杀掉一个进程：
   - 可用内存连续 3 秒 ≤ 5%，或系统内存压力为“严重”；
   - 可用内存 ≤ 10% 的同时，swap 换入速率连续 5 秒 ≥ 64 MB/s（正在抖动）；
   - 可用内存 ≤ 10% 的同时，磁盘可用空间不足 2 GB（swap 没处扩）。

   被杀的顺序是：
   - 先杀“可牺牲”进程里最大的一个（qwen4、python、ollama 等，占用 ≥ 512 MB）；
   - 没有的话，再杀最大的普通用户进程（≥ 1 GB）；
   - 先发 SIGTERM，3 秒不退出再发 SIGKILL；
   - 杀完冷却 15 秒，再决定要不要杀下一个。

   **永远不杀**：
   - UU 的所有进程；
   - root 和系统账户的进程；
   - `/System`、`/usr` 下的程序；
   - 登录窗口、Dock、Finder、终端（iTerm2、Terminal）、sshd、claude。
2. **swap 磁盘预留**：
   - 平时在 `/var/db/uu-keepalive/reserve` 预占 6 GB 磁盘，只分配不写入；
   - 可用空间低于 4 GB 时立刻删掉，让 swap 能继续扩；
   - 空间恢复到 26 GB 以上、并且过了半小时后，再重新预占。
3. **UU 存活检查**：
   - `UURemoteDaemon` 或 `UURemoteService` 缺失超过 30 秒，就让 launchd 重新启动对应的任务；
   - `UURemoteServer` 缺失超过 5 分钟，就重启 UU 的用户代理；
   - 同一项最多每 10 分钟处理一次。

守护进程自己要在系统卡顿时照常工作：
- 循环里不启动任何外部命令；
- 只用静态缓冲区；
- 在锁定的栈上运行，代码段和数据段也锁在内存里；
- 调度优先级和磁盘 IO 优先级都调高了。

## 安装 / 卸载

```bash
sudo scripts/uu-keepalive/install.sh     # 编译、安装成开机自启的 LaunchDaemon，并打印当前状态
sudo scripts/uu-keepalive/uninstall.sh   # 停止并删除（日志保留）
```

改了 `uu-keepalive.c` 或 `local.uu-keepalive.plist`（比如可牺牲进程、保护名单）后，重新运行 `install.sh` 即可。

## 查看

```bash
sudo /usr/local/sbin/uu-keepalive --status   # 当前内存状态、现在触发的话会杀谁、UU 进程是否在
tail -f /var/log/uu-keepalive.log            # 每次动作都有记录；正常时每小时一行，内存低时每 30 秒一行
/usr/local/sbin/uu-keepalive --help          # 全部阈值参数
```

想先观察、不动手，可以在 plist 的参数里加 `--dry-run`：它只记录“会做什么”。

## 局限

- 如果吃内存的是受保护的系统进程（比如内核或 WindowServer 泄漏），它不会动手，只会记录日志。
- UU 依赖图形会话。万一 WindowServer 本身卡死，UU 也无能为力。建议在“系统设置 → 通用 → 共享”里打开“远程登录”（SSH），作为第二条通道：`ssh` 能连上的话，可以手动杀进程，或执行 `sudo reboot`。
