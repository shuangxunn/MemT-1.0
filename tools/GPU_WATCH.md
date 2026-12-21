# GPU 空闲监控与 Codex 会话恢复

本机运行监控脚本，通过 `ssh zh@154.8.195.211`，只在 `memt-dev` 容器内执行 GPU 查询。每次启动自动同步 Python 脚本到容器的 `/workspace/tools/watch_idle_gpus.py` 并校验 SHA-256。无需安装 Python 第三方包。

默认等待 **2 张**空闲 GPU，未满足时等待 **180 秒**再次查询。单张卡必须同时满足：

- 已用显存 ≤ 1024 MiB；
- GPU 利用率 ≤ 5%；
- `nvidia-smi --query-compute-apps` 未报告该卡的计算进程。

容器内可能看不到其他容器的进程，因此进程列表是补充条件；显存与利用率也必须同时满足阈值。

查询失败、指标缺失或异常时，不唤醒 Codex，180 秒后重试。这里判断的是瞬时空闲，不会预留 GPU；恢复任务后应重新检查，优先使用 GPU UUID 指定设备。

## 启动

在本项目根目录 `memT` 中执行：

```powershell
# 当前 Codex 会话中执行，自动读取 CODEX_THREAD_ID / CODEX_SESSION_ID。
.\MemT-1.0\tools\Start-GpuWatch.ps1

# 等待 1 张 GPU，仍然每三分钟检查一次。
.\MemT-1.0\tools\Start-GpuWatch.ps1 -K 1

# 普通 PowerShell 中执行时，明确传入目标会话 UUID。
.\MemT-1.0\tools\Start-GpuWatch.ps1 -K 1 -SessionId '<会话 UUID>'
```

启动器在后台运行并返回 PID、会话 ID、日志目录和停止命令。本机需要保持运行及联网，SSH 需要已有免交互登录能力，Codex CLI 需要已登录。首次 SSH 的主机密钥校验遵循已有 OpenSSH 配置。

在当前会话仍在生成回复时启动，可加 `-InitialDelaySeconds 60`，让当前回复先结束。脚本固定目标 UUID，不使用可能选错会话的 `--last`。不要在同一会话仍有其他任务运行时提交第二次恢复。

满足条件后执行官方 CLI 接口：

```text
codex exec --cd <workspace> resume --skip-git-repo-check --json --output-last-message <file> <session UUID> -
```

GPU 编号、UUID、查询时间通过标准输入传入新的恢复回合。恢复提示要求继续该会话内已授权且尚未完成的工作；没有待续工作时只报告 GPU 就绪。CLI 沿用已有配置，不额外开启权限绕过。每个监控进程只尝试提交一次恢复回合，Codex 结束后监控退出；恢复失败保留日志，不自动重复提交。

此方式通过本机 CLI 延续同一个会话的历史。它不负责聚焦桌面窗口，也不保证已打开的 Codex 桌面视图会实时显示 CLI 的新回合；可查看 `wake_reply.txt` 和 `codex.jsonl` 确认执行结果。

如果 VS Code 携带的 CLI 与 `CODEX_VERSION` 一致，脚本优先使用该版本；否则查找 PATH 中 Codex 的原生可执行文件。Python 命令也支持用 `--codex-bin` 显式指定。

## 查询、日志与停止

```powershell
# 只查询一次，不唤醒；退出码 0=满足、2=不足、1=查询失败。
python -X utf8 .\MemT-1.0\tools\watch_idle_gpus.py check -k 2

# 前台轮询，只验证空闲条件，不提交恢复回合。
python -X utf8 .\MemT-1.0\tools\watch_idle_gpus.py watch -k 1 --dry-run --session-id '<会话 UUID>'

# 调整阈值或轮询周期。
.\MemT-1.0\tools\Start-GpuWatch.ps1 -K 2 -MaxMemoryMiB 512 -MaxUtilization 0 -IntervalSeconds 180

# 用启动器输出的实际 PID 停止后台监控。
Stop-Process -Id <PID>

# 查看实时日志。
Get-Content -Wait '.\MemT-1.0\.gpu-watch\<会话 UUID>\watch.log'
```

`MemT-1.0/.gpu-watch/<会话 UUID>/` 已加入 Git 忽略，包含：

| 文件 | 内容 |
| --- | --- |
| `status.json` | 当前状态、PID、最近一次 GPU 快照及错误 |
| `watch.log` / `watch.stderr.log` | 后台监控输出 |
| `wake_prompt.txt` | 实际发送给 Codex 的恢复提示 |
| `codex.jsonl` / `codex.stderr.log` | Codex 恢复回合及错误 |
| `wake_reply.txt` | 恢复回合最终回复 |

同一工作目录中的同一会话有进程锁，防止重复监控同时唤醒。停止后可重新启动；新启动代表一次新的监控请求。强制停止可能使 `status.json` 保留旧状态，以实际进程状态为准。

## 验证

```powershell
python -X utf8 -m unittest discover -s .\MemT-1.0\tools -p 'test_watch_idle_gpus.py' -v
```

官方恢复命令说明：<https://developers.openai.com/codex/noninteractive/>。
