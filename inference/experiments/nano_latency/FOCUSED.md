# 固定单一维度的请求计时

用户在暂停旧矩阵后要求继续，仅做两组扫描，沿用物理 0 号 H20 单卡、TP1 / EP1 / DP1、单并发，每点 5 次：

| 扫描 | 固定设置 | 变化设置 | 正式样本 |
|---|---|---|---:|
| TTFT | 输出 16 token | 输入 128、512、2048、4096、8192、16384、32768、65536 token | 40 |
| TPOT | 输入 16384 token | 输出 32、128、512、2048、8192 token | 25 |

每种输入在首次测量前做两次输出 16 token 的预热。正式请求之前用固定 2048-token 文档初始化非零 Mem；扫描期间 Mem 已驻留、只读。关闭 retained KV、radix cache、chunked prefill、overlap 与可选 graph。软件、后端、显存比例沿用上一轮统一配置。输出 min_new_tokens=max_new_tokens，ignore_eos=False；保存 SSE token 时间并核对实际输出数量。

TTFT 从容器内 loopback HTTP 发送到第一个含输出 token 的 SSE 帧，排除 tokenization、创建会话、lease 与状态检查。TPOT=(末 token 到达−首 token 到达)/(实际输出数−1)，排除 TTFT。若确认 CUDA OOM，记录该档并继续其他组合；其他失败先中止检查，防止将采集错误当作显存限制。

本轮只跑请求计时，种子 commit 不纳入计时。不重复 Mem commit 长度扫描或迁移计时。旧运行 `20261219-224656` 保持暂停，结果独立保留；新目录以 `-focused` 结尾。可用 `focused.py --resume-run <目录>` 续跑同一方案，跳过已完成样本。每条完成后落盘；手动中断会保存请求描述，清理自身服务。

本机准备、同步、等待和启动：

```powershell
python MemT-1.0/inference/experiments/mem_fairness/sync_container.py
python -u -X utf8 MemT-1.0/inference/experiments/nano_latency/drive.py --gpu-indices 0 --focused
```

等待器每 180 秒查询，仅在 0 号卡显存不超过 100 MiB、利用率不超过 5%、没有可见计算进程时启动；服务启动前重新核对 UUID。所有远程操作均通过 `docker exec memt-dev`，不停止他人任务。查询不是预留。单条 8192-token 输出可能持续约九分钟，五次重复会占本轮主要时间。

完成后用 `collect.py <运行目录名>` 取回并核对哈希，使用 `report_focused.py <本机结果目录>` 生成中文 Markdown、两张 PNG/SVG 图、TTFT/TPOT CSV 和验证 JSON。
