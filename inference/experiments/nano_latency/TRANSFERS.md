# Mem 容量扩展的传输补测

补测 40、80、160、320、640、1024、1280 MiB 的 H2D/D2H，物理 0 号 H20 单卡。M/G 沿用此前 FP32 Mem 状态的二进制单位，1280 MiB=1.25 GiB。

直接复用当前 `StatePool._upload` 和 `_host`。H2D 从已初始化的 pageable CPU 状态逐层 `copy_` 到预分配 GPU slot；D2H 对 GPU 各层执行 `detach().to(device='cpu',copy=True)`，包含 CPU 目的内存分配。每次在对应 stream 前后同步，记录 wall 和 CUDA-event 时间。CPU 释放、数据初始化、完整内容校验在计时外。

两种布局：

- `mem_layers`：40 MiB=10×4 MiB，1280 MiB=20×64 MiB，匹配 Nano/Flash 状态层字节布局；其余大小按十层等分。
- `contiguous`：同总容量的单个连续 FP32 张量，用于对照分块复制开销。

每大小、布局、方向预热 10 次，再测 30 次，方向执行次序交替。正式样本共 `7×2×2×30=840` 条。每布局的测量前后用完整逐元素比较核对 CPU→GPU→CPU。源数据为固定种子的非零随机 FP32 值。

这是独立传输微基准：不加载大模型，不含会话调度、替换、slot 清零和事务，不当作完整端到端恢复时延。CPU 为 pageable，没有额外引入 pinned/non_blocking 优化。记录 nvidia-smi 拓扑和软件版本。运行前本机开发同步并核对哈希；仅在 memt-dev 内操作。

```powershell
python MemT-1.0/inference/experiments/mem_fairness/sync_container.py
python -u -X utf8 MemT-1.0/inference/experiments/nano_latency/drive.py --gpu-indices 0 --transfers
```

`drive.py` 保持当前任务，每隔 180 秒检查指定 0 号卡，满足条件后按 UUID 启动。`transfer_sweep.py` 启动前再复查。代码不停止其他任务。完成后使用 `collect.py` 取回新 `-transfers` 结果目录，`report_focused.py ... --commit-run ... --transfer-run ...` 将历史 commit 和本轮传输数据补入已完成的 TTFT/TPOT 报告。

为区分 D2H 的目标内存分配/首次触页与复制，再运行 `drive.py --gpu-indices 0 --reuse-control`。同七档分层布局，对比已分配且已触页 CPU 目标的 `copy_` 和原 `_host` 路径，预热 10 次、测量 30 次，模式次序交替，共 420 条正式样本；同步记录进程 minor faults，并逐元素检查预分配复制。报告通过 `--reuse-run` 接入。该对照不将两条路径的时间差直接认作纯分配器耗时，也不代表 pinned/异步 DMA 带宽。
