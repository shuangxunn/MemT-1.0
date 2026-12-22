# IMR 干扰反馈、异步清洗与单队列准入

代码基于官方 `main` 的 `8581cb1`（2026-12-21），分支为 `feature/imr-fairness`。旧实现完整保留在 `snapshot/current-code-20261221`。

2026-12-22 已完成 48 项 CPU 回归、3 项真实 CUDA 测试，以及 Nano TP1/TP2 的真实 HTTP 功能验收，见 [验收记录](ACCEPTANCE.md)。TP1 使用 `mem_fraction_static=0.80`，TP2 使用 0.60，以分别满足权重加载后的 Mem/KV 预算。

## 已确定的行为

- query 和新 begin 各在成功准入时记录一次访问。actual 与 shadow 使用同一批样本；IMR 为 `max(0, (actual_misses - base_expected_misses) / (N + 2))`。首次影子访问是 compulsory miss；create、commit、publish、fence、status 不产生 IMR 样本。失败尝试与重复 begin 不推进栈。
- 参考集合由 GPU 占用、队列等待和最近 IMR 窗口访问组成；参考份额仅用于计量。每租户 LRU 栈不随参考份额变化重建。
- 全局按 `w*(1+gain*IMR**power)*exp(-idle/tau)+dirty_penalty*dirty` 逐出最低值，锁定 published/candidate 不可回收；同分按归一化占用、更早空闲、session ID 决胜。仅前台生命周期刷新 idle，status 和清洗不刷新。
- 单队列按 **等待秒数 / 租户权重降序**，同值 FIFO。较大权重在此队列公式中会降低同等等待时间请求的优先级；逐出评分中的较大权重仍增加保留价值。这是用户选定的两种权重用法。
- 热 query 也排队，队首 SlotWait 阻塞后续普通请求。已开事务的 commit 和重复 begin 不再次申请槽；commit、publish、abort、fence 及取消直接处理，不受队首阻塞。
- begin 原子预检 published+candidate 的完整工作集，不再检查单独的开放事务数量上限。新事务只在 begin 竞争共享槽；事务结束后保留一个 published，多占用的槽释放。
- 低优先级 clean_stream 向 pinned CPU 缓冲异步 D2H，就地保留 GPU 状态。完成 Event、slot、version 与 TP 共识确认后才能标 clean。前台回收等待已有复制，不重复 D2H。
- CPU 后备容量包含后台清洗预留；满额前台交换允许一份有界临时 victim 状态，单独报告峰值。CPU 备份保存在进程内，不承诺服务重启后恢复。

## 配置和接口

继续使用顶层 `memt_runtime` JSON 覆盖，以及创建会话时的可选 `tenant_id`；旧调用归入 default，克隆继承租户。

| 字段 | 默认值 |
| --- | ---: |
| age_tau_seconds | 60 |
| imr_window_seconds | 120 |
| imr_smoothing_count | 2 |
| imr_gain | 4 |
| imr_power | 2 |
| dirty_penalty | 0.25 |
| max_inflight_cleans | 1，设 0 可关闭后台清洗 |

不再接受 fairness_alpha、active_window_seconds、min_residency_seconds。原容量字段继续有效；实际共享槽总数为 `max_sessions_per_rank + max_inflight_commits_per_rank`，逻辑会话可超额订阅。`max_inflight_commits_per_rank` 仅保留为兼容旧配置的容量组成项，不再限制开放事务数量。例如配置 5+1 共 6 槽时，可以同时开启 3 个各占 2 槽的事务；槽不足或被锁定时才等待。CPU 后备默认 `16 * max_sessions_per_rank * state_bytes_per_session`，可显式覆盖。

status 返回策略版本、逐租户 IMR/样本/参考份额/占用、队列及阻塞原因、清洗状态和迁移统计。query 结果新增 `memt_mem`，包含本次准入计时和 TP 各 rank 数据；已开事务 commit 的该字段为空对象，表示未再次排 Mem 队列。

`O_seconds` 从 worker 入队到 Mem 就绪，分为不重叠的 `W_admit_seconds`、`T_wb_seconds`、`T_restore_seconds`。W 包含剩余控制与 candidate 准备开销，不含原生计算排队和 prefill；后台清洗只把前台实际等待的尾段计入 T_wb。完整后台复制时间单列。组关键路径选择 O 最大的同一 rank，其三项组成保持一致；字节数逐 rank 报告。

在线 session LRU 影子是策略反馈；candidate 的额外占用单独记录。没有配对隔离执行时，不将其视为完整的反事实 Mem 路径开销，也不报告 ΔO/Jain 或声称分享激励已经成立。首版不启用 MRU-Guard、双车道或 Fairway。

## 运行和验收

开发在本机进行，`sync_container.py` 把整个源码同步至 **memt-dev:/workspace/imr-v1**，核对 SHA-256，并保留源码提交与清单。旧 `/workspace` 及历史结果不覆盖。同步排除 Git、缓存、虚拟环境和实验结果。

```powershell
python inference/experiments/mem_interference/sync_container.py
```

在容器内 `/workspace/imr-v1/inference`、`/opt/memt-venv/bin/python` 环境执行：

```sh
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
python -m experiments.mem_interference.run_live --gpus GPU-UUID-1,GPU-UUID-2
```

先完成同步和启动命令准备，再检查两张空闲 GPU；不足则同一任务每 180 秒重查，启动前再次确认。验收脚本顺序执行 CUDA Event/拷贝计算重叠测试、Nano TP1 与 TP2 的真实 HTTP 功能场景：状态与确定性生成恢复、clean TP 共识、队首阻塞热 query、已开事务 commit 直通、断连取消不迟到执行。仅清理脚本自己启动的服务进程组，并验证端口关闭。

结果写入本目录忽略的 results 文件夹，保留 server.log、CUDA 日志、逐请求准入证据、张量哈希和清理状态。本轮不运行完整 W0/W1、公平性基线或参数搜索；Nano 的验收结论不外推为 Flash/Pro 的真实 GPU 验证。
