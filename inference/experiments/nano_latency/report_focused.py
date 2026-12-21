"""Summarize the two focused scans without combining earlier matrix runs."""

import argparse
import csv
import json
from pathlib import Path

from metrics import summary
from report import number, table
from run import read_lines


def main(run, commit_run=None, transfer_run=None, reuse_run=None):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    raw = read_lines(run / "queries.jsonl")
    valid = [row for row in raw if row.get("ok") and not row["warmup"]]
    unique = {
        (
            row["scan"],
            row["input_tokens"],
            row["requested_output_tokens"],
            row["repeat"],
        ): row
        for row in valid
    }
    rows = []
    for case in manifest["cases"]:
        samples = [
            row
            for key, row in unique.items()
            if key[:3] == (case["scan"], case["input_tokens"], case["output_tokens"])
        ]
        rows.append(
            dict(
                **case,
                samples=len(samples),
                ttft_ms=summary([row["ttft_ms"] for row in samples]),
                tpot_ms=summary([row["tpot_ms"] for row in samples]),
                http_ms=summary([row["http_ms"] for row in samples]),
                coalesced_frames=sum(row["coalesced_frames"] for row in samples),
            )
        )
    validation = dict(
        expected_queries=len(manifest["cases"]) * manifest["repeats"],
        successful_queries=len(unique),
        every_case_complete=all(row["samples"] == manifest["repeats"] for row in rows),
        actual_output_lengths_match=bool(valid)
        and all(
            row["output_tokens"] == row["requested_output_tokens"] for row in valid
        ),
        duplicate_success_records=len(valid) - len(unique),
        ttft_output_fixed=all(
            row["requested_output_tokens"] == 16
            for row in valid
            if row["scan"] == "ttft"
        ),
        tpot_input_fixed=all(
            row["input_tokens"] == 16384 for row in valid if row["scan"] == "tpot"
        ),
        gpu_count_matches_tp=len(manifest["gpu_uuids"]) == manifest["tp"],
        server_cleaned_up=status.get("server_cleaned_up", False),
        server_port_closed=status.get("server_port_closed", False),
    )
    result = dict(
        manifest=manifest,
        status=status,
        rows=rows,
        validation=validation,
        failures=read_lines(run / "failures.jsonl"),
        skipped_cases=read_lines(run / "skipped_cases.jsonl"),
    )
    from report_supplements import build

    supplements, supplement_lines = build(run, commit_run, transfer_run, reuse_run)
    if supplements:
        result["supplements"] = supplements
    (run / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for scan in ("ttft", "tpot"):
        with (run / f"{scan}_summary.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "input_tokens",
                    "output_tokens",
                    "samples",
                    f"{scan}_median_ms",
                    f"{scan}_mean_ms",
                    f"{scan}_min_ms",
                    f"{scan}_max_ms",
                ]
            )
            for row in rows:
                if row["scan"] == scan:
                    stats = row[f"{scan}_ms"]
                    writer.writerow(
                        [
                            row["input_tokens"],
                            row["output_tokens"],
                            row["samples"],
                            stats["median"],
                            stats["mean"],
                            stats["minimum"],
                            stats["maximum"],
                        ]
                    )
    lines = [
        "# Nano 单卡推理与状态传输计时"
        if supplements
        else "# Nano 单卡 TTFT 与 TPOT 定向扫描",
        "",
        f"开始时间：{manifest['started_at']}。GPU 0 H20，Nano BF16，TP{manifest['tp']} / EP1 / DP1，单并发。",
        f"状态：{status['phase']}。正式请求完成 {len(unique)}/{validation['expected_queries']}，每点计划 {manifest['repeats']} 次。",
        "",
        "## 测量设置",
        "",
        "- TTFT：输出固定 16 token，改变输入长度。",
        "- TPOT：输入固定 16384 token，改变输出长度。",
        "- 每种输入长度先预热两次 16-token 输出；预热单独保留，不计入统计。固定 2048-token 文档预先写入非零 Mem，正式请求只读，状态始终驻留。",
        "- 输入包含聊天模板，按 token ID 精确控制长度；tokenization 在计时区外。输出设置 min_new_tokens=max_new_tokens，ignore_eos=False，并核对实际生成数。",
        "- TTFT 为容器内 loopback HTTP 发送到第一个含输出 token 的 SSE 帧；lease、状态检查、会话创建和种子 commit 不计入。TPOT=(末 token 到达−首 token 到达)/(实际输出 token 数−1)，不包含 TTFT。",
        "- 沿用 Triton attention/linear-attention/MoE、PyTorch sampling、mem_fraction_static=0.80，关闭 retained KV、radix cache、chunked prefill、overlap 和可选 CUDA Graph；这是 eager 串行配置。",
        "- 131072、245760-token 完整 commit 曾在前轮配置下 OOM，本轮沿用用户允许跳过的范围。这是该配置的观察，不是模型的普适长度上限。",
        "- TTFT/TPOT 来自独立的新运行；历史 commit 与新增传输实验在补充章节中注明各自来源，原始结果独立保留。",
        "- GPU 空闲检查不代表全服务器独占；CPU、互连及其他 GPU 上的任务可能带来波动。每点 5 次，报告中位数和观察范围，不作稳定尾延迟保证。",
        "",
        "## TTFT：输出固定 16 token",
        "",
        "单位 ms。",
        "",
    ]
    lines += table(
        ["输入 token", "样本数", "TTFT 中位数", "最小值", "最大值"],
        [
            [
                row["input_tokens"],
                row["samples"],
                number(row["ttft_ms"]["median"]),
                number(row["ttft_ms"]["minimum"]),
                number(row["ttft_ms"]["maximum"]),
            ]
            for row in rows
            if row["scan"] == "ttft"
        ],
    )
    lines += [
        "",
        "![TTFT](ttft_by_input.png)",
        "",
        "## TPOT：输入固定 16384 token",
        "",
        "单位 ms/token。",
        "",
    ]
    lines += table(
        ["输出 token", "样本数", "TPOT 中位数", "最小值", "最大值"],
        [
            [
                row["output_tokens"],
                row["samples"],
                number(row["tpot_ms"]["median"]),
                number(row["tpot_ms"]["minimum"]),
                number(row["tpot_ms"]["maximum"]),
            ]
            for row in rows
            if row["scan"] == "tpot"
        ],
    )
    lines += [
        "",
        "![TPOT](tpot_by_output.png)",
        "",
        "## 核验与原始数据",
        "",
        f"- 实际输出长度全部一致：{validation['actual_output_lengths_match']}。",
        f"- TTFT 固定输出 / TPOT 固定输入检查：{validation['ttft_output_fixed']} / {validation['tpot_input_fixed']}。",
        f"- 所有组合达到计划重复次数：{validation['every_case_complete']}。",
        f"- 自身服务清理 / 端口关闭：{validation['server_cleaned_up']} / {validation['server_port_closed']}。",
        "- `queries.jsonl` 保存每条请求完整的 SSE 累计 token 数、时间和服务器元数据。",
        "- `manifest.json`、`command-*.json`、`server-*.log`、`gpu_usage.jsonl` 保存配置、软件版本、日志和设备采样。",
        "- `summary.json`、`ttft_summary.csv`、`tpot_summary.csv` 为可复核汇总；PNG/SVG 图可独立导出。",
        "",
    ]
    if result["failures"] or result["skipped_cases"]:
        lines += [
            "## 失败与跳过项",
            "",
            "```json",
            json.dumps(
                dict(failures=result["failures"], skipped=result["skipped_cases"]),
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
        ]
    lines += supplement_lines
    (run / "实验结果.md").write_text("\n".join(lines), encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for scan, xkey, xlabel, title in [
        ("ttft", "input_tokens", "Input tokens (output fixed at 16)", "TTFT (ms)"),
        (
            "tpot",
            "output_tokens",
            "Output tokens (input fixed at 16384)",
            "TPOT (ms/token)",
        ),
    ]:
        subset = [row for row in rows if row["scan"] == scan and row["samples"]]
        stats = [row[f"{scan}_ms"] for row in subset]
        fig, axis = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
        if subset:
            axis.errorbar(
                [row[xkey] for row in subset],
                [stat["median"] for stat in stats],
                yerr=[
                    [stat["median"] - stat["minimum"] for stat in stats],
                    [stat["maximum"] - stat["median"] for stat in stats],
                ],
                fmt="o-",
                capsize=4,
                label="Median; bars show observed min/max",
            )
        axis.set_xscale("log", base=2)
        axis.set_xticks(
            [row[xkey] for row in rows if row["scan"] == scan],
            [str(row[xkey]) for row in rows if row["scan"] == scan],
            rotation=25,
        )
        axis.set_xlabel(xlabel)
        axis.set_ylabel(title)
        axis.grid(alpha=0.25)
        axis.set_title(f"Nano BF16 / TP{manifest['tp']} / H20 / concurrency 1")
        if scan == "ttft":
            axis.set_yscale("log")
        if subset:
            axis.legend(fontsize=8)
        name = "ttft_by_input" if scan == "ttft" else "tpot_by_output"
        fig.savefig(run / f"{name}.png", dpi=180)
        fig.savefig(run / f"{name}.svg")
        plt.close(fig)
    print(
        json.dumps(
            dict(report=str(run / "实验结果.md"), validation=validation),
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--commit-run", type=Path)
    parser.add_argument("--transfer-run", type=Path)
    parser.add_argument("--reuse-run", type=Path)
    args = parser.parse_args()
    main(args.run.resolve(), args.commit_run, args.transfer_run, args.reuse_run)
