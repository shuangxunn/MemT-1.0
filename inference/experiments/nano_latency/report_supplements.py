"""Add provenance-preserving commit and transfer tables to the focused report."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

from metrics import summary
from report import number, table
from run import read_lines


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def build(run, commit_run=None, transfer_run=None, reuse_run=None):
    sources_file = run / "supplemental_sources.json"
    sources = (
        json.loads(sources_file.read_text(encoding="utf-8"))
        if sources_file.exists()
        else {}
    )
    for key, value in (
        ("commit_run", commit_run),
        ("transfer_run", transfer_run),
        ("reuse_run", reuse_run),
    ):
        if value is not None:
            path = Path(value).resolve()
            sources[key] = (
                (Path("..") / path.relative_to(run.parent)).as_posix()
                if path.is_relative_to(run.parent)
                else str(path)
            )

    def source_path(key):
        path = Path(sources[key])
        return path if path.is_absolute() else (run / path).resolve()
    if not sources:
        return {}, []
    sources_file.write_text(json.dumps(sources, indent=2), encoding="utf-8")
    result = {}
    lines = []
    if sources.get("commit_run"):
        source = source_path("commit_run")
        data = json.loads((source / "summary.json").read_text(encoding="utf-8"))
        if not data["validation"]["commit_profiles_valid"]:
            raise ValueError("Prior commit profile validation did not pass")
        result["commit"] = dict(
            source_run=source.name,
            source_summary_sha256=hashlib.sha256(
                (source / "summary.json").read_bytes()
            ).hexdigest(),
            rows=data["commits"],
            total_samples=sum(row["forward_cuda_ms"]["n"] for row in data["commits"]),
        )
        shutil.copy2(source / "commit_summary.csv", run / "commit_summary.csv")
        shutil.copy2(source / "commit_latency.png", run / "commit_latency.png")
        shutil.copy2(source / "commit_latency.svg", run / "commit_latency.svg")
        lines += [
            "## 补充：此前测得的 Mem commit",
            "",
            f"来源：`{source.name}`，Nano BF16、物理 0 号 H20、TP1 / EP1 / DP1、单并发、mem_fraction_static=0.80。沿用此前已完成的 40 条有效样本，每档 5 次；本轮未重新测量 commit。",
            "",
            "一次完整输入通过单次 commit 请求提交。完整前向 GPU 时间包含骨干和 Mem；Mem 分支是十层 MemoryRuntime.run_layer 的 CUDA-event 区间累计，含投影、读取、状态更新和槽位读写。CUDA event 是对应 stream 时间跨度，可能包含 CPU 发射间隙；它不是单独更新 kernel 的 profiler 求和。",
            "commit HTTP 为 /generate 往返；完整事务为 begin→commit→publish，lease 获取排除。单位 ms，均为预热后的中位数。",
            "",
        ]
        lines += table(
            [
                "输入 token",
                "样本数",
                "完整前向 GPU",
                "Mem 分支 GPU",
                "commit HTTP",
                "完整事务",
            ],
            [
                [
                    row["input_tokens"],
                    row["forward_cuda_ms"]["n"],
                    number(row["forward_cuda_ms"]["median"]),
                    number(row["memory_cuda_ms"]["median"]),
                    number(row["generate_http_ms"]["median"]),
                    number(row["transaction_ms"]["median"]),
                ]
                for row in data["commits"]
            ],
        )
        lines += ["", "![commit](commit_latency.png)", ""]
    if sources.get("transfer_run"):
        source = source_path("transfer_run")
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        status = json.loads((source / "status.json").read_text(encoding="utf-8"))
        raw = read_lines(source / "transfers.jsonl")
        checks = read_lines(source / "correctness.jsonl")
        rows = []
        for size in manifest["sizes_mib"]:
            for layout in manifest["layouts"]:
                for direction in ("H2D", "D2H"):
                    selected = [
                        row
                        for row in raw
                        if not row["warmup"]
                        and row["size_mib"] == size
                        and row["layout"] == layout
                        and row["direction"] == direction
                    ]
                    if (
                        len(selected) != manifest["repeats"]
                        or len({row["repeat"] for row in selected})
                        != manifest["repeats"]
                    ):
                        raise ValueError("Incomplete transfer repeats")
                    rows.append(
                        dict(
                            size_mib=size,
                            layout=layout,
                            direction=direction,
                            chunk_count=selected[0]["chunk_count"],
                            wall_ms=summary([row["wall_ms"] for row in selected]),
                            cuda_ms=summary([row["cuda_ms"] for row in selected]),
                            bandwidth_gib_s=summary(
                                [row["effective_gib_per_second"] for row in selected]
                            ),
                        )
                    )
        audit = dict(
            expected_samples=len(manifest["sizes_mib"])
            * len(manifest["layouts"])
            * 2
            * manifest["repeats"],
            observed_samples=sum(not row["warmup"] for row in raw),
            correctness_cases=len(checks),
            all_round_trips_equal=all(row["full_round_trip_equal"] for row in checks),
            all_pageable=all(not row["cpu_pinned"] for row in checks),
            run_complete=status["phase"] == "complete",
        )
        assert (
            audit["expected_samples"] == audit["observed_samples"]
            and audit["all_round_trips_equal"]
            and audit["all_pageable"]
            and audit["run_complete"]
        )
        assert len(checks) == len(manifest["sizes_mib"]) * len(manifest["layouts"])
        transfer = dict(
            source_run=source.name,
            manifest=manifest,
            status=status,
            rows=rows,
            validation=audit,
            raw_sha256=hashlib.sha256(
                (source / "transfers.jsonl").read_bytes()
            ).hexdigest(),
        )
        result["transfers"] = transfer
        (run / "transfer_summary.json").write_text(
            json.dumps(transfer, indent=2), encoding="utf-8"
        )
        write_csv(
            run / "transfer_summary.csv",
            [
                "size_mib",
                "layout",
                "chunks",
                "direction",
                "n",
                "wall_median_ms",
                "wall_p95_ms",
                "cuda_median_ms",
                "effective_gib_s",
            ],
            [
                [
                    row["size_mib"],
                    row["layout"],
                    row["chunk_count"],
                    row["direction"],
                    row["wall_ms"]["n"],
                    row["wall_ms"]["median"],
                    row["wall_ms"]["p95"],
                    row["cuda_ms"]["median"],
                    row["bandwidth_gib_s"]["median"],
                ]
                for row in rows
            ],
        )
        lines += [
            "## 补测：40 MiB～1.25 GiB 的 H2D / D2H",
            "",
            f"来源：`{source.name}`，0 号 H20。这里 M/G 沿用状态容量的二进制单位：40 MiB=41,943,040 bytes，1.25 GiB=1280 MiB。每个大小、布局、方向先预热 {manifest['warmups']} 次，再测 {manifest['repeats']} 次。两方向次序交替；表中 P95 使用 nearest-rank。",
            "",
            "直接调用当前 runtime 的 StatePool._upload / _host，CPU 内存为 pageable，逐块阻塞复制，当前 CUDA stream 前后同步。H2D 使用已存在的 CPU 源和预分配 GPU 目的槽。D2H 沿用 detach().to(cpu,copy=True)，wall 时延包含 CPU 目的内存的分配，释放在计时外。",
            "这是独立的传输微基准，未加载 Nano/Flash 模型，不包含会话准入、选牺牲者、GPU slot 清零或事务操作。测量结果不能直接当作完整请求换入/写回端到端开销。主表为分层布局：40 MiB 对应 10×4 MiB，1280 MiB 对应 20×64 MiB；中间大小为十层等分，不能将端点差异全部归因于字节数。",
            "",
            "每档逐元素完整往返校验通过；校验在计时外。下表为 CPU 可观察 wall 时间，单位 ms。CUDA-event 辅助时间与有效带宽见 CSV。",
            "",
        ]
        for layout, title in [
            ("mem_layers", "分层布局"),
            ("contiguous", "单个连续张量对照"),
        ]:
            lines += [f"### {title}", ""]
            display = []
            for size in manifest["sizes_mib"]:
                h = next(
                    row
                    for row in rows
                    if row["size_mib"] == size
                    and row["layout"] == layout
                    and row["direction"] == "H2D"
                )
                d = next(
                    row
                    for row in rows
                    if row["size_mib"] == size
                    and row["layout"] == layout
                    and row["direction"] == "D2H"
                )
                display.append(
                    [
                        size,
                        h["chunk_count"],
                        number(h["wall_ms"]["median"]),
                        number(h["wall_ms"]["p95"]),
                        number(d["wall_ms"]["median"]),
                        number(d["wall_ms"]["p95"]),
                    ]
                )
            lines += table(
                ["容量 MiB", "块数", "H2D P50", "H2D P95", "D2H P50", "D2H P95"],
                display,
            ) + [""]
        lines += [
            "![H2D D2H](transfer_by_size.png)",
            "",
            "原始传输样本、布局和逐元素校验记录保存在独立传输目录；主目录同时提供 `transfer_summary.json`、`transfer_summary.csv` 和本图。",
            "",
        ]
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained")
        for axis, direction in zip(axes, ("H2D", "D2H"), strict=True):
            for layout, label in [
                ("mem_layers", "Layered Mem layout"),
                ("contiguous", "Single tensor"),
            ]:
                selected = [
                    row
                    for row in rows
                    if row["layout"] == layout and row["direction"] == direction
                ]
                axis.plot(
                    [row["size_mib"] for row in selected],
                    [row["wall_ms"]["median"] for row in selected],
                    "o-",
                    label=label,
                )
            axis.set_xlabel("Payload (MiB)")
            axis.set_ylabel("Median wall time (ms)")
            axis.set_title(
                direction + " / pageable CPU / H20"
                + ("\nCPU allocation + copy" if direction == "D2H" else "")
            )
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
            axis.set_ylim(bottom=0)
        fig.savefig(run / "transfer_by_size.png", dpi=180)
        fig.savefig(run / "transfer_by_size.svg")
        plt.close(fig)
    if sources.get("reuse_run"):
        control, control_lines = build_reuse(run, source_path("reuse_run"))
        result["d2h_reuse_control"] = control
        lines += control_lines
    return result, lines


def build_reuse(run, source):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    status = json.loads((source / "status.json").read_text(encoding="utf-8"))
    raw = read_lines(source / "transfers.jsonl")
    checks = read_lines(source / "correctness.jsonl")
    modes = ("preallocated", "allocate_and_copy")
    rows = []
    for size in manifest["sizes_mib"]:
        for mode in modes:
            selected = [
                row for row in raw
                if not row["warmup"] and row["size_mib"] == size
                and row["mode"] == mode
            ]
            if (
                len(selected) != manifest["repeats"]
                or {row["repeat"] for row in selected}
                != set(range(manifest["repeats"]))
            ):
                raise ValueError("Incomplete reuse-control repeats")
            rows.append(dict(
                size_mib=size,
                mode=mode,
                wall_ms=summary([row["wall_ms"] for row in selected]),
                cuda_ms=summary([row["cuda_ms"] for row in selected]),
                minor_faults=summary([row["minor_faults"] for row in selected]),
            ))
    audit = dict(
        expected_samples=len(manifest["sizes_mib"]) * 2 * manifest["repeats"],
        observed_samples=sum(not row["warmup"] for row in raw),
        correctness_cases=len(checks),
        all_preallocated_copies_correct=bool(checks) and all(
            row["preallocated_d2h_all_elements_correct"] for row in checks
        ),
        all_pageable=all(not row["cpu_pinned"] for row in checks),
        run_complete=status["phase"] == "complete" and status["ok"],
    )
    assert audit["expected_samples"] == audit["observed_samples"]
    assert audit["correctness_cases"] == len(manifest["sizes_mib"])
    assert {row["size_mib"] for row in checks} == set(manifest["sizes_mib"])
    assert all(audit[key] for key in (
        "all_preallocated_copies_correct", "all_pageable", "run_complete"
    ))
    result = dict(
        source_run=source.name, manifest=manifest, status=status,
        rows=rows, validation=audit,
        raw_sha256=hashlib.sha256((source / "transfers.jsonl").read_bytes()).hexdigest(),
    )
    (run / "d2h_reuse_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    write_csv(run / "d2h_reuse_summary.csv", [
        "size_mib", "mode", "n", "wall_median_ms", "wall_p95_ms",
        "wall_min_ms", "wall_max_ms", "cuda_median_ms",
        "minor_faults_median", "minor_faults_p95", "minor_faults_max",
    ], [[
        row["size_mib"], row["mode"], row["wall_ms"]["n"],
        *[row["wall_ms"][key] for key in ("median", "p95", "minimum", "maximum")],
        row["cuda_ms"]["median"],
        *[row["minor_faults"][key] for key in ("median", "p95", "maximum")],
    ] for row in rows])
    lines = [
        "### D2H 对照：预分配 CPU 缓冲区与分配加复制",
        "",
        f"来源：`{source.name}`，同一 0 号 H20、相同分层布局、pageable CPU 内存；每档两种模式各预热 {manifest['warmups']} 次、测量 {manifest['repeats']} 次，次序交替。预分配目标先写零以落实物理页，然后用 copy_ 接收 GPU 内容；分配加复制仍调用原 StatePool._host。两种模式的计时边界均包含同步，不包含 CPU 释放。",
        "",
        "单位 ms。minor faults 是每次操作前后进程 ru_minflt 的差值，包含整个操作期间的观测；不是单独的分配器耗时。两条路径之差也不能直接解释为纯 malloc 时间。",
        "",
    ]
    display = []
    for size in manifest["sizes_mib"]:
        pre, alloc = [next(
            row for row in rows if row["size_mib"] == size and row["mode"] == mode
        ) for mode in modes]
        display.append([
            size, number(pre["wall_ms"]["median"]), number(pre["wall_ms"]["p95"]),
            number(alloc["wall_ms"]["median"]), number(alloc["wall_ms"]["p95"]),
            number(pre["minor_faults"]["median"]),
            number(alloc["minor_faults"]["median"]),
        ])
    lines += table([
        "容量 MiB", "预分配 P50", "预分配 P95", "分配加复制 P50",
        "分配加复制 P95", "预分配 minor faults P50", "分配加复制 minor faults P50",
    ], display)
    lines += [
        "",
        "![D2H reuse control](d2h_reuse_control.png)",
        "",
        "本轮预分配目标的 D2H 中位数为 2.86～77.75 ms，而主实验分配加复制为 17.36～535.80 ms；对照实验再次观察到大量 minor faults 集中于分配加复制路径，说明新目标内存分配及首次触页显著影响当前测量。CPU 页面状态、缓存和 NUMA 放置仍可能带来差异，不能把该数值称为 PCIe 总线的纯传输时延。",
        "此前服务内真实 40 MiB Mem 写回中位数约 2.56 ms、恢复约 2.43 ms，属于模型服务已运行后的独立测量。虽然都使用 pageable CPU 内存，其分配器和物理页状态可能不同；应保留来源与计时边界，不能混为一组样本或用旧值替换本轮值。",
        "预分配对照的七档逐元素检查全部通过。160 MiB 预分配组有一个 77.93 ms 的最大值，伴随 51219 次 minor faults；P50 为 10.32 ms、P95 为 11.37 ms。原始样本和 CSV 保留了这一离群点。",
        "对照进程退出前仍有 128 MiB 被 Python 循环变量引用；进程正常退出后独立复查 GPU0 为 1 MiB / 0%，无可见计算进程。已执行版本保存在对照目录 executed_sources，便于与后续脚本修改区分。",
        "",
        "完整统计见 `d2h_reuse_summary.json` / `d2h_reuse_summary.csv`；原始样本、校验和已执行脚本在对应来源目录。",
        "",
    ]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for mode, label in [
        ("preallocated", "Copy into existing CPU buffer"),
        ("allocate_and_copy", "Allocate CPU buffer + copy"),
    ]:
        selected = [row for row in rows if row["mode"] == mode]
        axis.plot(
            [row["size_mib"] for row in selected],
            [row["wall_ms"]["median"] for row in selected], "o-", label=label,
        )
    axis.set_xlabel("Payload (MiB)")
    axis.set_ylabel("Median D2H wall time (ms)")
    axis.set_title("D2H destination reuse / pageable CPU / layered layout / H20")
    axis.set_ylim(bottom=0)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=9)
    fig.savefig(run / "d2h_reuse_control.png", dpi=180)
    fig.savefig(run / "d2h_reuse_control.svg")
    plt.close(fig)
    return result, lines
