# MemT 租户空间管理实现与验证

已按指定 PPT 第 2、3 页实现，默认配置为 α=0.5、H=300 秒、Q=2 秒。开发在本机完成，远程同步与执行全部通过 `docker exec memt-dev`，目标目录为容器内 `/workspace`。

## 接口与行为

创建接口新增可选 `tenant_id`，旧调用为 `default`；克隆继承源租户。服务端通过 `memt_runtime.tenant_weights` 配置权重，未配置为 1。`fairness_alpha`、`active_window_seconds`、`min_residency_seconds` 可通过现有 JSON runtime 覆盖入口调整。

总槽数 M = max_sessions_per_rank + max_inflight_commits_per_rank，published 和 candidate 均计费。开放事务同时固定 published 和 candidate；开始事务前预检完整工作集。近期需求按最近 H 内访问或尚未完成访问的 session 加开放/等待创建的 candidate 计算。状态查询不更新前台 LRU 与活跃窗口。

准入使用空闲槽，优先回收陈旧租户的合格 published；低于保底的请求方按归一化占用选让出者，并保护让出者底线。同租户回收 clean 优先、再 LRU。没有可回收槽则排队；零整数保底时按近期归一化槽时间轮换。换入采用每租户字节 DRR。状态返回 `mem_fairness`，记录保底、占用、近期槽时间、等待和迁移字节。

CPU 备份保持有效版本，clean 回收无需重复写回；publish 使旧备份失效。CPU 满载时支持已有状态交换，传输失败回滚。零状态可直接重建。内存备份不跨服务进程存续。

## 验证结果

- 容器内完整 unittest：36 项通过，包含原有 Nemotron 配置测试；详见 [unit_tests.log](results/unit_tests.log)。
- 本机 Ruff、Python 编译及 Git diff 空白检查通过；容器启动配置 dry-run 通过。
- Nano TP2/DP1/EP1 真实请求：2026-12-17 12:10:56 开始，运行约 51.63 秒，结果见 [live_result.json](results/20261217-121056/live_result.json)。
- 40 MiB 会话状态写入、换出与恢复后，各层张量的 SHA-256 一致；恢复前后确定性生成 token 一致。
- 快照导入 candidate 后 publish，张量哈希与原状态一致。
- 开放事务占用两个槽时，新创建请求进入队列；abort 后恢复准入，实测等待约 0.216 秒。
- 客户端在准入等待中断连，队列清空；Q 到期后没有迟到创建。随后可重新创建同名 session。
- 同组 TP 使用 leader 时钟，传输成功先执行跨 rank 一致性确认；单元测试注入本地上传失败和 peer 失败，验证原映射/状态保留。
- 测试服务器已关闭，使用的两张 GPU 已恢复到约 1 MiB 空闲状态。
- 源码以 SHA-256 清单核对同步，结果在 [sync_verification.json](results/sync_verification.json)。

## 复现

在本机运行 `sync_container.py`，直接将文件流送入容器并核对哈希。脚本排除 Git 元数据、缓存、虚拟环境和实验结果，不删除容器已有文件。

在 `memt-dev` 中使用 `/opt/memt-venv/bin/python`：

```sh
cd /workspace/inference
python -m unittest discover -s tests -v
python experiments/mem_fairness/run_live.py
```

`run_live.py` 只选择当时显存占用小于 100 MiB 的两张 GPU，验证端口空闲后启动自身服务器，结束时只清理自身进程组。模型默认使用容器内已有的 `/home/zh/models/MemT-1.0-Nano`。日志和 JSON 写入本目录 results。运行 `collect_validation.py` 将日志及结果取回本机；已完成检查时传 `--reuse-checks` 仅刷新结果。

## 五步骨架端到端验收

新增 [骨架验收说明](SKELETON_TESTS.md) 与 [run_skeleton.py](run_skeleton.py)。2026-12-17 运行的 9 个真实 HTTP/GPU 功能场景全部通过，使用 M=8、α=0.5、H=300 秒、Q=2 秒；覆盖正保底、非等权让出者、clean/LRU、dirty 成功与失败写回记账、自租户替换及排队恢复。H 使用实际 300 秒等待。本轮仅一张 GPU 空闲，使用 Nano TP1/DP1/EP1；此前的 TP2 smoke test 单独保留。

## 验证边界

已完成机制单元测试、此前的 Nano TP2 smoke test，以及新增的五步骨架真实 HTTP/GPU 功能验收。另已按原 W1 同段执行 α=1、H=120 秒、Q=1 秒、M=6 的离线策略回放，脚本为 [replay_w1_fairness.py](replay_w1_fairness.py)，结果为 [W1 JSON](results/w1_alpha1_h120_q1_m6.json)，中文对照报告位于工作区 `.research/rq2_lru/w1_alpha1_h120_q1_m6.md`。回放直接复用 MemFairness 的保底、回收与队列顺序，保留全段所有请求及原服务时长；不模拟物理恢复带宽或推理吞吐。尚未进行公平策略的 W0 在线对照、吞吐/尾延迟评估或多 DP 真实服务测试。DRR 长期比例仍只由计数测试覆盖；H 到期已在骨架验收中按真实时间验证。功能验收和单段回放不代表普遍公平性或性能保证。

保底向下取整。例如 M=3、两个等权活跃租户、α=0.5 时，二者 b 均为 0；此前 smoke test 覆盖了这一时分分支。新增骨架验收使用 M=8、两个等权活跃租户、需求足够时，b 均为 2。H/Q 为选定的起始配置，尚未调优。

Q 仅是最短驻留时间。开放事务、长请求或让出者底线可能继续阻止回收；事务申请还需同时满足完整工作集。因此不能据此承诺最大排队时长。等待超过控制超时会返回结果不确定错误，需要按现有租约恢复流程处理。租户身份由调用方提供，现有认证未增加到独立租户鉴权系统。
