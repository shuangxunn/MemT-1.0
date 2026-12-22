# IMR 干扰公平实现验收记录

验收于北京时间 **2026-12-22 08:30:51–08:32:36** 在 `memt-dev` 完成，运行目录为 `/workspace/imr-v1/inference/experiments/mem_interference/results/20261222-083051`。

本轮实现与验收基于原仓库最新 `main` 的 `8581cb1a43a06122f8ef188070bba1487a299c4c`；验收结束后再次查询，上游仍为此提交。开发分支为 `feature/imr-fairness`，实际运行源码提交为 **`745e18db586d1c42be6dd5f5acd080b63796732e`**。此前完整代码保留于 `snapshot/current-code-20261221`。

## 验收结果

| 检查 | 结果与证据 |
| --- | --- |
| 容器 unittest 回归 | 48 项通过；另 3 项 CUDA 测试在此阶段跳过，随后在真实 H20 上全部通过 |
| CUDA pinned 异步备份与恢复 | 全部张量恢复一致；clean 逐出不重复 D2H |
| CUDA 清洗与独立计算重叠 | Event 记录：复制在计算开始后 1.834 ms 开始、2.043 ms 结束；计算在 101.365 ms 结束 |
| CUDA reset/槽复用 | 等待已有复制完成，旧备份失效，新槽保持正确零状态 |
| Nano TP1 / DP1 / EP1 | 五组真实 HTTP 功能检查全部通过，含启动的运行时间 51.325 秒 |
| Nano TP2 / DP1 / EP1 | 相同五组检查全部通过，含启动的运行时间 49.939 秒 |
| 源码与结果一致性 | 本机与容器 163 个源码文件 SHA-256 一致；取回 17 个结果文件，哈希无差异 |
| 资源清理 | 两次服务进程组已退出；31021、31022 端口关闭；最终两张使用卡均为 1 MiB、0% |

模型为已有的 `/home/zh/models/MemT-1.0-Nano`，运行环境为 PyTorch 2.11.0、SGLang 0.5.16、Transformers 5.12.1，使用 BF16 权重、FP32 Mem 状态。使用 GPU UUID `GPU-eb1ca555-7262-3aeb-464b-6ce0468529c9`、`GPU-f6c2e798-9516-70de-d5f0-21652cdac5b9`；TP1 使用其中第一张，TP2 使用两张。每组共享 Mem 池为 2+1=3 个物理槽，开放事务上限为 1。

TP1 的 `mem_fraction_static` 使用 0.80，TP2 使用 0.60。首次 TP1 尝试沿用 0.60，模型权重加载后无法满足 Mem/KV 预算而退出；已修正验收启动参数，保留失败日志 `results/20261222-082820`，随后完整重跑成功。未改变公平策略参数来适应验收。

## 真实 HTTP 场景

1. **异步清洗与 TP 共识**：真实 commit 写入后生成 CPU 备份，GPU 状态就地转 clean；TP2 两个 rank 的状态版本、驻留、备份有效性、占用及 IMR 样本一致。
2. **状态与生成恢复**：通过其他租户的新会话产生压力，确认目标状态不驻留，再执行 query 恢复；每层张量摘要及确定性生成 token 均与恢复前相同。TP1 前后状态摘要均为 `63c9b2c7ea2b83923305a7863c491391807debf4c3d49c1ff12bc6b86f1ca99c`；TP2 前后均为 `22488b32cb1d312b91a755e1d3d2598ffc2cfbfb6be1e00f9e808f0b827685d0`。这里只比较各自运行的前后状态，不要求 TP1 与 TP2 相同。
3. **单队列队首阻塞**：冷 begin 在队首等待，后续热 query 保持排队。两组记录中冷 begin 位于索引 16、热 query 位于索引 17，未发生热请求越过队首续锁。
4. **已开事务 commit 直通**：上述队首阻塞期间，已持有 published/candidate 的 commit 成功执行，`memt_mem` 为空对象，表示未重新进入 Mem 准入队列；publish 释放 candidate 的额外占用后，冷 begin 和后续 query 依次推进。
5. **断连精确取消**：断开排队 begin 的 HTTP 连接，确认队列撤销；释放阻塞事务后没有迟到 begin，同一会话可恢复租约并重新 begin/abort。

独立审计还检查了所有已保存准入记录的非负计时、`O = W_admit + T_wb + T_restore` 分项和、TP 各 rank 计时，以及组关键路径来自 O 最大的同一个 rank。

## 复核入口与结论范围

- [实现与配置说明](README.md)
- [原始验收结果](results/20261222-083051/acceptance.json)、[CUDA 日志](results/20261222-083051/cuda_tests.log)
- [独立审计](results/20261222-083051/independent_audit.json)、[最终源码及清理检查](results/20261222-083051/final_verification.json)
- [CPU 回归日志](results/unit_tests.log)、[结果收集校验](results/collection_verification.json)

`results/` 保存在本机与容器中，按 Git 忽略规则不提交原始日志或状态文件；每次运行保留独立源码清单与提交号。

本轮确认机制和真实 Nano 服务路径可运行。这里的 CUDA 重叠测试使用独立计算流，未证明所有推理负载均能完全隐藏清洗成本；功能样本也不用于吞吐或尾延迟统计。尚未执行完整 W0/W1 与配对静态隔离基线，不据此宣称普遍公平性、分享激励或性能提升。Flash、Pro 和多 DP 真实服务仍需单独验收。

## 后续修订：取消独立事务数量上限

2026-12-22 的修订 `9054b02884b7eff2bb8795f3e15f7fdc4fec3974` 删除了 begin 的 `max_commits` 检查，以及状态池中的对应限额字段。`max_inflight_commits_per_rank` 为兼容旧配置继续参与总槽数计算，但不再限制开放事务数量。上文“开放事务上限为 1”描述的是旧版 GPU 验收配置，不适用于本次修订后的准入行为。

本次在 `memt-dev` 中执行完整 CPU 回归：共 53 项，50 项通过、3 项 CUDA 专项跳过。新增回归覆盖：5+1 和 4+2 两种配置下均可开启 3 个事务并占满同一 6 槽池；多个事务提交或回滚后状态正确；4 槽全部被事务锁定时冷 begin 保持排队，abort 释放后恢复完整 published/candidate 工作集。本次未重新运行 GPU 验收。

本机与容器 164 个源码文件哈希一致，测试日志与源码清单位于 [本次验证目录](results/transaction_shared_pool_20261222T064147Z/validation.json) 和 [回归日志](results/transaction_shared_pool_20261222T064147Z/unit_tests.log)。此前 GPU 验收日志与运行源码记录保留原样。
