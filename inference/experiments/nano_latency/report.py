"""Aggregate actual records and produce a Chinese report and exportable plots."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from metrics import summary


def load_lines(path):
    return (
        [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        if path.exists()
        else []
    )


def table(header, rows):
    return ["| " + " | ".join(map(str, header)) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(map(str, row)) + " |" for row in rows
    ]


def number(value):
    return "—" if value is None else f"{value:.3f}"


def main(run):
    manifest = json.loads((run / "manifest.json").read_text())
    tp = manifest["tp"]
    status = json.loads((run / "status.json").read_text())
    queries = load_lines(run / "queries.jsonl")
    commits = load_lines(run / "commits.jsonl")
    profile = [
        row
        for path in sorted((run / "profile").glob("*.jsonl"))
        for row in load_lines(path)
    ]
    by_rid = defaultdict(list)
    by_session_length = defaultdict(list)
    for row in profile:
        if row["kind"] == "commit_forward":
            for rid in row["rids"]:
                by_rid[rid].append(row)
                fields = rid.split("|")
                by_session_length[(fields[1], row["tokens"])].append(row)
    query_rows = []
    for length in manifest["inputs"]:
        for output in manifest["outputs"]:
            rows = [
                row
                for row in queries
                if row.get("ok")
                and not row["warmup"]
                and row["input_tokens"] == length
                and row["requested_output_tokens"] == output
            ]
            # A resumed run may contain a repeated observation; keep one success per repeat.
            rows = list({row["repeat"]: row for row in rows}.values())
            query_rows.append(
                dict(
                    input_tokens=length,
                    output_tokens=output,
                    ttft_ms=summary([row["ttft_ms"] for row in rows]),
                    tpot_ms=summary([row["tpot_ms"] for row in rows]),
                    coalesced_frames=sum(row["coalesced_frames"] for row in rows),
                )
            )
    commit_rows = []
    commit_validation = []
    for length in manifest["inputs"]:
        rows = [
            row
            for row in commits
            if row.get("ok") and not row["warmup"] and row["input_tokens"] == length
        ]
        rows = list({row["repeat"]: row for row in rows}.values())
        forwards, memory = [], []
        for row in rows:
            # Admission replaces the caller nonce with an internal RID. Each
            # measured session has exactly one commit, so session and exact
            # input length provide a unique join, validated against TP count.
            traces = by_rid[row["rid"]] or by_session_length[(row["session"], length)]
            valid = (
                len(traces) == tp
                and len({trace["rank"] for trace in traces}) == tp
                and all(
                    trace["success"]
                    and len(trace["layers"]) == 10
                    and trace["tokens"] == length
                    for trace in traces
                )
            )
            commit_validation.append(
                dict(rid=row["rid"], valid=valid, traces=len(traces))
            )
            if valid:
                forwards.append(max(trace["cuda_ms"] for trace in traces))
                memory.append(max(trace["memory_cuda_ms"] for trace in traces))
        commit_rows.append(
            dict(
                input_tokens=length,
                forward_cuda_ms=summary(forwards),
                memory_cuda_ms=summary(memory),
                generate_http_ms=summary([row["generate_http_ms"] for row in rows]),
                transaction_ms=summary([row["transaction_ms"] for row in rows]),
            )
        )

    phases = load_lines(run / "phases.jsonl")
    start = next(
        (
            row["time_ns"]
            for row in phases
            if row["phase"] == "transfer" and row["event"] == "start"
        ),
        0,
    )
    finish = next(
        (
            row["time_ns"]
            for row in phases
            if row["phase"] == "transfer" and row["event"] == "end"
        ),
        0,
    )
    transfers = {}
    for kind in ("writeback_copy", "restore_copy"):
        grouped = defaultdict(list)
        for row in profile:
            if (
                row["kind"] == kind
                and start <= row["time_ns"] <= finish
                and (kind != "writeback_copy" or row["dirty"])
            ):
                grouped[row["rank"]].append(row)
        grouped = {
            rank: sorted(rows, key=lambda row: row["time_ns"])[10:]
            for rank, rows in grouped.items()
        }
        ranks = sorted(grouped, key=str)
        paired = []
        counts = {rank: len(rows) for rank, rows in grouped.items()}
        aligned = len(ranks) == tp and len(set(counts.values())) == 1
        if aligned:
            paired = [
                max(pair["wall_ms"] for pair in pairs)
                for pairs in zip(*(grouped[rank] for rank in ranks), strict=True)
            ]
        transfers[kind] = dict(
            paired=aligned,
            paired_wall_ms=summary(paired),
            per_rank={
                str(rank): dict(
                    wall_ms=summary([row["wall_ms"] for row in rows]),
                    cuda_ms=summary([row["cuda_ms"] for row in rows]),
                    nbytes=sorted({row["nbytes"] for row in rows}),
                    cpu_pinned=sorted({row["cpu_pinned"] for row in rows}),
                )
                for rank, rows in grouped.items()
            },
        )
    verification = [row for row in profile if row.get("verified") is not None]
    validation = dict(
        expected_query_samples=len(manifest["inputs"])
        * len(manifest["outputs"])
        * manifest["repeats"],
        successful_query_samples=sum(row["ttft_ms"]["n"] for row in query_rows),
        output_lengths_match=all(
            row["output_tokens"] == row["requested_output_tokens"]
            for row in queries
            if row.get("ok")
        ),
        commit_profiles_valid=bool(commit_validation)
        and all(row["valid"] for row in commit_validation),
        commit_profile_details=commit_validation,
        restore_verified_ranks=sorted(
            {row["rank"] for row in verification if row["verified"]}
        ),
        all_observed_restore_checks_pass=bool(verification)
        and all(row["verified"] for row in verification),
        server_cleaned_up=status.get("server_cleaned_up", False),
    )
    result = dict(
        manifest=manifest,
        status=status,
        queries=query_rows,
        commits=commit_rows,
        transfers=transfers,
        validation=validation,
        failures=load_lines(run / "failures.jsonl"),
    )
    (run / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (run / "query_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "input_tokens",
                "output_tokens",
                "n",
                "ttft_median_ms",
                "ttft_p95_ms",
                "tpot_median_ms",
                "tpot_p95_ms",
            ]
        )
        for row in query_rows:
            writer.writerow(
                [
                    row["input_tokens"],
                    row["output_tokens"],
                    row["ttft_ms"]["n"],
                    row["ttft_ms"]["median"],
                    row["ttft_ms"]["p95"],
                    row["tpot_ms"]["median"],
                    row["tpot_ms"]["p95"],
                ]
            )
    with (run / "commit_summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "input_tokens",
                "n",
                "forward_cuda_median_ms",
                "memory_cuda_median_ms",
                "http_median_ms",
                "transaction_median_ms",
            ]
        )
        for row in commit_rows:
            writer.writerow(
                [
                    row["input_tokens"],
                    row["forward_cuda_ms"]["n"],
                    row["forward_cuda_ms"]["median"],
                    row["memory_cuda_ms"]["median"],
                    row["generate_http_ms"]["median"],
                    row["transaction_ms"]["median"],
                ]
            )

    lines = [
        f"# Nano TP{tp} 请求与 Mem 操作计时结果",
        "",
        f"实验开始：{manifest['started_at']}。配置为 Nano BF16、TP{tp} / EP1 / DP1，单并发，{tp} 张 H20。",
        f"正式 query 完成 {validation['successful_query_samples']}/{validation['expected_query_samples']} 条；每种输入/输出组合计划 {manifest['repeats']} 次。",
        f"当前状态：{status['phase']}。"
        + (
            "用户要求暂停，当前未完成请求不计入有效样本；已完成记录和重启信息均保留，可按重复编号续跑。"
            if status["phase"] == "paused"
            else ""
        ),
        "",
        "## 计时口径与环境",
        "",
        "TTFT 从容器内 loopback HTTP 发送开始，到首个含输出 token 的 SSE 帧；不含 tokenization、创建会话和获取 lease。Mem 已预先驻留，查询不写入 Mem。",
        "TPOT=(最后一个新增 token 到达时间−第一个 token 到达时间)/(实际生成 token 数−1)。输出通过 min_new_tokens=max_new_tokens 固定，并核对实际数量。关闭 retained KV、radix cache、overlap、chunked prefill 与可选 graph。",
        "每个输入长度先做两次 32-token 输出预热。正式请求按输入、输出、重复次数依次串行执行。固定合成输入与聊天模板，输入总 token 数精确匹配表中长度。",
        "每点仅 5 次，本文 P95 使用 nearest-rank，在 n=5 时等于最大样本，仅作描述；不能据此建立稳定的尾延迟结论。",
        "",
        "GPU UUID：`"
        + ", ".join(manifest["gpu_uuids"])
        + f"`。上下文上限 {manifest['context_limit']}，本轮最大输入 {max(manifest['inputs'])}，最大输出 {max(manifest['outputs'])}。",
        "软件："
        + "；".join(f"{key}={value}" for key, value in manifest["packages"].items())
        + "。",
        "",
        "## TTFT 与 TPOT",
        "",
        "单位均为 ms；P50 为样本中位数。空项表示该组合未得到有效样本，原因见失败记录。",
        "",
    ]
    lines += table(
        [
            "输入 token",
            "输出 token",
            "样本数",
            "TTFT P50",
            "TTFT P95",
            "TPOT P50",
            "TPOT P95",
        ],
        [
            [
                row["input_tokens"],
                row["output_tokens"],
                row["ttft_ms"]["n"],
                number(row["ttft_ms"]["median"]),
                number(row["ttft_ms"]["p95"]),
                number(row["tpot_ms"]["median"]),
                number(row["tpot_ms"]["p95"]),
            ]
            for row in query_rows
        ],
    )
    lines += [
        "",
        "![请求计时](query_latency.png)",
        "",
        "## Mem commit",
        "",
        "每条为一次完整 token 序列的单次 commit 请求；内部仍按模型的 2048-token 写入事件更新。未把多个独立 HTTP commit 的时间伪装成一次请求。",
        f"完整前向 CUDA 时间包含骨干与 Mem；Mem 分支累计十层投影、读取、更新和槽位读写的 CUDA-event 时间。两列均取 {tp} 个 TP rank 的最大值，不累加副本。CUDA event 是 stream 区间，可能包含发射间隙。",
        "HTTP 列仅为 commit 的 /generate 往返；事务列包括 begin→commit→publish，lease 获取在计时外。单位 ms。",
        "",
    ]
    lines += table(
        [
            "输入 token",
            "GPU 样本数",
            "完整前向 GPU P50",
            "Mem 分支 GPU P50",
            "commit HTTP P50",
            "完整事务 P50",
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
            for row in commit_rows
        ],
    )
    lines += [
        "",
        "![Commit 计时](commit_latency.png)",
        "",
        "## Mem 换入与写回",
        "",
        f"直接测量本轮真实服务触发的 StatePool 拷贝，不使用 TTFT 差值估计。Nano 每 rank 为十个 FP32 状态张量、共 40 MiB；TP{tp} 每次共 {tp} 份物理副本、合计 {40 * tp} MiB。",
        "写回为 GPU→CPU，wall 时间包含当前实现的 CPU 分配与逐层阻塞复制；换入为 CPU→GPU。CPU 内存是否 pinned 以原始记录为准。这里只统计 dirty 写回；有有效备份的 clean 回收另行记录，不混为一次写回。",
        f"每方向、每 rank 前十次复制剔作预热。聚合列按同方向操作顺序配对，取 {tp} 个 rank 各次 wall 最大值；只在事件数一致时报告。第一个真实恢复另在计时区外做完整状态 SHA-256 核对。",
        "",
    ]
    transfer_table = []
    for kind, name in [
        ("writeback_copy", "写回 GPU→CPU"),
        ("restore_copy", "换入 CPU→GPU"),
    ]:
        entry = transfers[kind]
        for rank, stats in entry["per_rank"].items():
            transfer_table.append(
                [
                    name,
                    "rank " + rank,
                    stats["wall_ms"]["n"],
                    number(stats["wall_ms"]["median"]),
                    number(stats["wall_ms"]["p95"]),
                    number(stats["cuda_ms"]["median"]),
                ]
            )
        stats = entry["paired_wall_ms"]
        transfer_table.append(
            [
                name,
                f"{tp} rank 最大值",
                stats["n"],
                number(stats["median"]),
                number(stats["p95"]),
                "—",
            ]
        )
    lines += table(
        ["方向", "统计对象", "样本数", "wall P50 ms", "wall P95 ms", "CUDA P50 ms"],
        transfer_table,
    )
    lines += [
        "",
        "![传输计时](transfer_latency.png)",
        "",
        "## 核验与边界",
        "",
        f"- 输出长度全部一致：{validation['output_lengths_match']}。",
        f"- commit 的 {tp} rank、十层 profile 完整：{validation['commit_profiles_valid']}。",
        f"- 完整状态恢复 SHA-256 通过的 rank：{validation['restore_verified_ranks']}。",
        f"- 自身服务清理完成：{validation['server_cleaned_up']}。",
        f"- 本轮是共享服务器上 {tp} 张空闲 GPU 的串行测量；未声明服务器 CPU、互连和其他 GPU 的独占，也不代表并发吞吐或公平性。",
        "- 固定长度合成输入与强制长度输出用于控制计算规模，不用于评价答案质量。不同长度的固定状态仍为每 rank 40 MiB，因此传输独立测量，不按请求长度虚构不同状态尺寸。",
        "",
        "## 失败和未完成项目",
        "",
    ]
    failures = result["failures"]
    lines += [
        "以下为历次失败尝试的原始记录，包含后来已修复并重跑的请求。最终有效覆盖以本报告的成功样本表为准；历史的“未运行剩余组合”描述对应当时尝试，不表示后续重跑也未完成。",
        "",
    ]
    if manifest.get("skipped_inputs"):
        lines += [
            f"用户允许跳过超显存输入：{manifest['skipped_inputs']} token。此前在相同单卡配置中尝试其完整 commit 均 OOM，不再重试这些超长输入。其余正式矩阵保持 5 次重复。",
            "",
        ]
    if failures:
        for row in failures:
            lines += [
                "```json",
                json.dumps(
                    {
                        key: value
                        for key, value in row.items()
                        if key not in ("token_frames", "server_meta")
                    },
                    ensure_ascii=False,
                ),
                "```",
                "",
            ]
    else:
        lines += ["没有记录到失败。", ""]
    lines += [
        "## 原始数据",
        "",
        "- `queries.jsonl`：逐请求 SSE token 时间。",
        "- `commits.jsonl`：逐次 commit HTTP/事务时间。",
        "- `profile/`：逐 rank CUDA 与真实复制时间。",
        "- `summary.json`、`query_summary.csv`、`commit_summary.csv`：汇总及核验。",
        "- `manifest.json`、`command-*.json`、`server-*.log`、`gpu_usage.jsonl`：配置、日志和设备状态。",
        "- `collection_verification.json`：从容器取回后的文件哈希核对。",
        "- `pause_checkpoint.json`、`resume.sh`：暂停时进度、未完成请求和续跑命令（若已暂停）。",
        "",
    ]
    (run / "实验结果.md").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    if status["phase"] == "paused":
        fig.suptitle(
            "Paused run: partial coverage; sample counts are listed in the report"
        )
    for output in manifest["outputs"]:
        rows = [
            row
            for row in query_rows
            if row["output_tokens"] == output and row["ttft_ms"]["n"]
        ]
        for axis, metric in zip(axes, ("ttft_ms", "tpot_ms"), strict=True):
            axis.plot(
                [row["input_tokens"] for row in rows],
                [row[metric]["median"] for row in rows],
                "o-",
                label=f"Output {output}",
            )
    for axis, title in zip(axes, ("TTFT median (ms)", "TPOT median (ms)"), strict=True):
        axis.set_xscale("log", base=2)
        axis.set_xlabel("Input tokens")
        axis.set_ylabel(title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_yscale("log")
    fig.savefig(run / "query_latency.png", dpi=180)
    fig.savefig(run / "query_latency.svg")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4.6), layout="constrained")
    for key, label in [
        ("forward_cuda_ms", "Full forward"),
        ("memory_cuda_ms", "Mem branch"),
        ("transaction_ms", "Transaction HTTP"),
    ]:
        rows = [row for row in commit_rows if row[key]["n"]]
        axis.plot(
            [row["input_tokens"] for row in rows],
            [row[key]["median"] for row in rows],
            "o-",
            label=label,
        )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("Commit input tokens")
    axis.set_ylabel("Median duration (ms)")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(run / "commit_latency.png", dpi=180)
    fig.savefig(run / "commit_latency.svg")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 4.4), layout="constrained")
    names, values = [], []
    for kind, label in [
        ("writeback_copy", "GPU to CPU"),
        ("restore_copy", "CPU to GPU"),
    ]:
        for rank, entry in transfers[kind]["per_rank"].items():
            if entry["wall_ms"]["median"] is not None:
                names.append(f"{label}\nRank {rank}")
                values.append(entry["wall_ms"]["median"])
    axis.bar(
        names,
        values,
        color=["#31688e" if "GPU to CPU" in name else "#35b779" for name in names],
    )
    axis.set_ylabel("Median copy wall time (ms), 40 MiB/rank")
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(run / "transfer_latency.png", dpi=180)
    fig.savefig(run / "transfer_latency.svg")
    plt.close(fig)
    print(
        json.dumps(
            dict(
                report=str(run / "实验结果.md"),
                validation={
                    key: value
                    for key, value in validation.items()
                    if key != "commit_profile_details"
                },
            ),
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
