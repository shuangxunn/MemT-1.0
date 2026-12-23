# Nano 请求与 Mem 操作计时

最新一次继续实验按用户要求改为两组扫描：输出固定 16 token、改变输入测 TTFT；输入固定 16384 token、改变输出测 TPOT。配置和复现方式见 [FOCUSED.md](FOCUSED.md)。新结果目录为 `20261220-085539-focused`，使用 `report_focused.py` 汇总；下文记录此前暂停的矩阵方案。

用户最新要求改用服务器物理 0 号 GPU 单卡，执行 TP1 / EP1 / DP1。长度组合、重复次数与计时项目不变；单卡每次状态传输为 40 MiB。旧双卡启动失败记录独立保留，不混入单卡结果。脚本根据指定 GPU UUID 数量确定 TP，单卡默认 `mem_fraction_static=0.80`，报告根据 manifest 中的实际 TP 汇总。首次 TP1 以 0.88 运行，131072-token commit OOM；该先导记录独立保留，降低静态比例后重新运行统一配置。

本实验测量现有 Nano BF16 checkpoint 在 0 号 H20 上的单并发性能。代码在本机完成，通过 `mem_fairness/sync_container.py` 同步到 `memt-dev:/workspace`，所有远程操作均在该容器内进行。

## 长度与运行顺序

- 输入 token：128、512、2048、4096、8192、16384、32768、65536。另尝试 131072、245760 的完整 commit，均发生 OOM；用户随后明确允许放弃超显存的超长档，故正式 query 矩阵跳过这两档。
- 输出 token：32、128、512、2048、8192，与八种保留输入做笛卡尔积，每点正式重复 5 次，共 200 个请求。
- 已核对 checkpoint 上下文上限为 262144；此值是结构上限，不代表单卡能够承载所有长度。本轮最大保留组合为 65536+8192=73728。
- 每个输入长度先预热两次 32-token 解码；预热记录单独保存，不进入统计。
- 输出设置 `min_new_tokens == max_new_tokens`，`ignore_eos=False`，并核对实际输出 token 数。保存每帧累计 token 数及时间，不能以输出预算冒充实际生成长度。
- 请求使用固定合成文本和完整聊天模板，按 token ID 精确控制总输入长度。tokenization 在计时区外。关闭 retained KV 和 radix cache；每个请求重新 prefill。
- 先测真实 dirty 写回和恢复，再测不同长度的单次完整 commit，最后测 Mem 已驻留时的 TTFT、TPOT。长输出可能使整轮持续数小时，原始记录逐请求落盘，支持 `--resume-run`。

## 指标边界

1. TTFT：容器内客户端开始发送 loopback HTTP 请求，到收到第一个含输出 token 的 SSE 帧。会话创建、lease 获取、tokenization 不计入；服务端 Mem 准入与排队计入。查询阶段仅一个请求，状态预先驻留。
2. TPOT：`(最后一个新增 token 的到达时间 - 第一个 token 的到达时间)/(实际输出 token 数-1)`。最终重复的完成元数据不延长 TPOT。SSE 合帧数量保留，不能把合帧间隔当作逐 token 延迟。
3. commit HTTP：一个完整 token 序列通过单次 `request(..., operation='commit')` 提交，不使用会按 2048 token 拆成多个 HTTP 请求的 `client.commit()` 作为长度扫描。另计 begin→commit→publish 的事务时间。
4. commit 完整前向：在真实模型 forward 前后记录 CUDA events，包含骨干计算、Mem 与 TP 通信。
5. Mem 分支：十层 `MemoryRuntime.run_layer` 的 CUDA-event 区间之和，包含 Mem 投影、读取、更新和槽位读写；不是只计算单个更新 kernel。TP1 直接报告 rank 0；若复用脚本测多卡，以各 rank 的最大值代表临界路径，不将副本耗时相加。
6. Mem 写回和换入：在真实 `StatePool._host`（GPU→CPU）和 `_upload`（CPU→GPU）处同步计时，同时记录 wall 和 CUDA-event 时间。TP1 为十个 FP32 张量、共 40 MiB；TP2 时则每 rank 各一份，总 80 MiB。写回 wall 包括当前实现的 CPU 分配成本；沿用 pageable CPU 内存和逐层阻塞复制。换入时已有 CPU 备份。dirty 写回与 clean 回收分开。
7. 传输记录每方向、每 rank 前 10 次作为预热剔除；对后续实际复制报告 rank 统计。第一轮真实恢复在计时区外做完整 SHA-256 核对。
8. CUDA events 测量对应 stream 上的时间跨度，可能包含 kernel 发射间隙；不是对 profiler kernel 时长的求和。拷贝与 commit 的探针只在对应操作触发，驻留 query 不增加 CUDA event 或同步。

## 配置与产物

使用 TP1 / EP1 / DP1、BF16 权重、Triton attention / linear attention / MoE、PyTorch sampling。并发上限为 1；上下文上限与 KV token 预算 262144；max-prefill-tokens 245760；`mem_fraction_static=0.80`；关闭 overlap、chunked prefill 与各项可选 graph。Mem 池每 rank 3+1 槽，最短驻留时间 Q=1 ms（当前 runtime 要求严格为正）；复制计时区间不包含此前的策略等待。

实验探针通过当前实验目录的 `sitecustomize.py` 注入自身服务子进程，不编辑生产 runtime。每次启动前重新检查指定 UUID 的空闲状态，只清理自身创建的服务进程组。GPU 空闲判定为显存占用不超过 100 MiB、利用率不超过 5%、没有可见 compute process；查询不代表资源预留。若某档失败，会保存错误、日志、未完成组合和重启记录，不能将未执行项报告为成功。

产物位于 `results/<北京时间>/`：manifest、服务器命令、日志、GPU 采样、逐请求 SSE 时间、逐 rank CUDA/传输记录、汇总 JSON/CSV、图表和中文结果报告。该实验使用启动时空闲的指定 GPU 测串行延迟；服务器 CPU、互连和其他 GPU 并未独占，不据此声称并发吞吐或公平性。

运行记录：`20261219-224656` 为 0.80 统一配置。超长 commit OOM 后的服务重启日志保留。SSE 初始采集遇到的客户端 epoch 读取错误已修复，并有回归检查；错误请求在发送前结束，无有效 query 样本。正式成功记录按唯一输入/输出/重复编号汇总，不混入这些错误和预热。

```sh
/opt/memt-venv/bin/python -u /workspace/inference/experiments/nano_latency/run.py \
  --gpu-uuids GPU-eb1ca555-7262-3aeb-464b-6ce0468529c9
```

## Radix KV 前缀命中 TTFT

`kv_cache.py` 测前缀长度和追加长度各为 `64、512、2048、8192、32768` token 的 5×5 组合，固定输出 1 token。每组先完成恰好包含前缀的请求，再以不同后缀预热完整输入长度，然后测 5 个追加后缀各异的请求。报告从 SGLang 的 `meta_info.cached_tokens` 记录实际命中 token。最长总输入为 65536 token。

该实验显式开启 radix cache，是通用 MemT 配置（默认禁用 radix cache）的隔离实验选项。所有请求使用同一个已初始化的 Nano 会话，其 Mem 状态保持驻留且只读；因此结果不能用于推断跨不同 Mem 状态的会话共享 KV 是否安全。普通 launcher 的默认行为不变。

```powershell
python MemT-1.0/inference/experiments/mem_fairness/sync_container.py
python -u -X utf8 MemT-1.0/inference/experiments/nano_latency/drive.py --gpu-indices 0 --kv-cache
```

取回结果后运行 `python report_kv_cache.py <运行目录>` 生成报告、CSV 和热图。
