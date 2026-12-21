# Mem 槽分配骨架：端到端功能验收

本文件对应用户要求的五步骨架。测试通过 NativeClient / HTTP → tokenizer 服务 → 控制通道 → worker 调度及槽池 → Nano GPU 状态的真实路径执行。使用实际会话、事务、CPU 备份和张量快照，不替换策略或时钟。

测试程序：[run_skeleton.py](run_skeleton.py)。默认完整执行 9 个场景。功能断言包括受害 session、租户占用、实际 free 槽、candidate 数、写回字节、排队及恢复后的状态哈希；HTTP 200 本身不是通过条件。

## 覆盖映射

| 骨架规则 | 场景 | 关键断言 |
| --- | --- | --- |
| 1. 有空闲槽直接用 | 01、09 前半段 | free 恰好减 1；无逐出、无写回；即使已有合格陈旧状态也先使用 free |
| 2. 先回收陈旧租户空闲状态 | 09 后半段 | 默认 H=300 秒真实到期；查询状态不会维持其活跃；陈旧 dirty 状态优先于活跃租户 clean 状态，之后可恢复原状态 |
| 3. 请求方低于正保底时选让出者 | 02 | M=8、α=0.5，A:3 槽/权重1，B:5 槽/权重2；请求方 J 权重1、保底1，A 的 Mᵢ/wᵢ 更大，因此从 A 回收 |
| 3. 保护让出方底线、排除不可回收对象 | 03、07 | candidate 计占用但不能做 victim；事务固定 published；归一化占用最大的租户无合格对象时跳过；处于正保底的空闲租户不得被侵占 |
| 4. clean 优先、再按 LRU | 04、05 | 前台 query 改变 LRU，status 不改变；最新的有效 CPU 备份 clean 状态仍优先于较老的 dirty；同为 dirty 时回收真正最久未访问者 |
| 4. dirty 写回与实际归还量 | 05 | 每次成功逐出一个 dirty 写回 40 MiB；回收和分配后容量守恒；CPU 预算满导致写回失败时，GPU 驻留、free、逐出数、写回量均不变化 |
| 5. 无跨租户候选时替换自己 | 06 | 请求方已到正保底，即使邻居仍有富余也只替换自己的空闲 LRU，会话数不强行拉齐 |
| 5. 仍不足则排队、释放后继续 | 07 | 请求方需要 candidate 且低于正保底，但其他可回收状态在底线，其余由事务固定；保持排队；abort 释放 1 槽后只分配该槽，无额外逐出 |
| Q 阻塞后的队列推进 | 08 | 所有驻留状态未满默认 Q=2 秒时排队；之后不发送新控制请求、不释放状态，Q 定时推进即可完成准入 |

## 固定条件及复现

- α=0.5、H=300 秒、Q=2 秒，均使用现有配置入口。
- M=8：max_sessions_per_rank=4，max_inflight_commits_per_rank=4。后者保证场景 07 的第四个 candidate 申请受槽约束，而不是先撞事务并发上限。
- CPU 持久状态预算为 2 × 40 MiB，用于确定触发写回预算耗尽的负分支；不改变默认运行配置。
- 每个场景清理其全部 session，防止上一个场景残留的租户需求影响下一个场景。
- 仅选择当时显存小于 100 MiB 的空闲 GPU；两张空闲时用 TP2，一张时用 TP1。DP=1、EP=1，使用完整 Nano BF16 模型。
- H 测试真实等待超过 300 秒，并且每 30 秒发起一次其他租户的前台访问，同时查询陈旧租户状态。
- 实验脚本在结束或失败时只清理自己启动的服务器进程组。

在本机同步源码后，仅在 memt-dev 内执行：

```sh
cd /workspace/inference
/opt/memt-venv/bin/python experiments/mem_fairness/run_skeleton.py
```

结果写入 results/<北京时间>-skeleton/ 下的 skeleton_result.json、tests.log 和 server.log。JSON 逐场景记录前后驻留集合、租户份额/保底/占用、传输字节和清理情况。快照留在容器中 state/，本机取得张量哈希和日志。

## 范围

这是功能验收；不运行 W0/W1、公平性指标、吞吐或尾延迟实验。默认五步骨架覆盖于单 DP 服务；TP 副本一致性、跨 DP 隔离和恢复带宽长期比例不由本轮验收结论外推。

## 本轮实测结果

2026-12-17 12:37:14 启动 Nano BF16，TP1/DP1/EP1，使用唯一空闲的 GPU-af3829de-878e-7996-416e-b8e7f297d851。9 个场景全部通过，测试执行共 344.281 秒，所有场景清理错误数均为 0。H=300 秒真实经过，Q 定时准入无需新流量或释放操作。

| 场景 | 结果 | 功能测试耗时（秒） |
| --- | --- | --- |
| 01_free_slot_uses_capacity_without_eviction | 通过 | 17.35 |
| 02_weighted_positive_guarantee_selects_normalized_max | 通过 | 2.22 |
| 03_candidate_and_transaction_pins_filter_donors | 通过 | 2.22 |
| 04_clean_lru_is_foreground_order_and_status_does_not_touch | 通过 | 2.14 |
| 05_backed_clean_precedes_dirty_and_failed_writeback_frees_nothing | 通过 | 11.81 |
| 06_at_guarantee_replaces_own_session_without_cross_tenant_churn | 通过 | 2.22 |
| 07_donor_floor_queues_then_release_resumes_exact_allocation | 通过 | 2.39 |
| 08_q_wait_resumes_on_timer_without_any_release_or_new_traffic | 通过 | 2.02 |
| 09_real_h_stale_precedes_active_and_free_slot_precedes_stale | 通过 | 301.92 |

这些时间用于记录功能等待条件，不是性能评测。

- [原始断言日志](results/20261217-123714-skeleton/tests.log)
- [完整前后状态与计数](results/20261217-123714-skeleton/skeleton_result.json)
- [服务器日志](results/20261217-123714-skeleton/server.log)

场景 05 的可变状态在 dirty 写回、clean 回收及恢复后哈希一致；场景 09 的状态在 H 到期后换出恢复也逐张量验证哈希一致。
