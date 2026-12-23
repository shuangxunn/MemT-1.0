"""Audit KV cache hits and report prefix/append TTFT measurements."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from metrics import summary
from report import number, table
from run import read_lines


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def build(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    raw = read_lines(run / "queries.jsonl")
    formal = [row for row in raw if not row["warmup"] and row.get("ok")]
    warmups = [row for row in raw if row["warmup"] and row.get("ok")]
    rows = []
    for case in manifest["cases"]:
        samples = [
            row
            for row in formal
            if row["prefix_tokens"] == case["prefix_tokens"]
            and row["append_tokens"] == case["append_tokens"]
        ]
        if len(samples) != manifest["repeats"]:
            raise ValueError("Missing formal KV-cache samples")
        rows.append(
            dict(
                **case,
                samples=len(samples),
                ttft_ms=summary([row["ttft_ms"] for row in samples]),
                cached_tokens=summary([row["cached_tokens"] for row in samples]),
                cache_fraction=summary(
                    [row["cached_prefix_fraction"] for row in samples]
                ),
                full_prefix_hit_count=sum(row["full_prefix_hit"] for row in samples),
                total_input_tokens=case["prefix_tokens"] + case["append_tokens"],
            )
        )
    expected_keys = {
        (prefix, added, repeat)
        for prefix in manifest["prefix_lengths"]
        for added in manifest["append_lengths"]
        for repeat in range(manifest["repeats"])
    }
    actual_keys = [
        (row["prefix_tokens"], row["append_tokens"], row["repeat"])
        for row in formal
    ]
    suffix_keys = [
        (row["prefix_tokens"], row["append_tokens"], row["suffix_sha256"])
        for row in formal
    ]
    warmup_keys = Counter(
        (row["prefix_tokens"], row["append_tokens"], row.get("warmup_type"))
        for row in warmups
    )
    expected_warmup_keys = {
        (case["prefix_tokens"], case["append_tokens"], kind)
        for case in manifest["cases"]
        for kind in ("prefix_insert", "full_input_shape")
    }
    validation = dict(
        expected_formal_samples=len(expected_keys),
        observed_formal_samples=len(formal),
        exact_formal_grid=Counter(actual_keys) == Counter({key: 1 for key in expected_keys}),
        warmup_cases=len(warmups),
        both_warmups_per_case=(
            warmup_keys == Counter({key: 1 for key in expected_warmup_keys})
        ),
        output_length_exact=all(row["output_tokens"] == 1 for row in formal + warmups),
        prompt_lengths_exact=all(
            row["server_meta"].get("prompt_tokens")
            == row["prefix_tokens"] + row["append_tokens"]
            for row in formal
        ),
        every_formal_query_reports_cache_hit=all(
            type(row.get("cached_tokens")) is int and row["cached_tokens"] > 0
            and row.get("cache_hit_verified")
            for row in formal
        ),
        no_cached_tokens_beyond_shared_prefix=all(
            row["cached_tokens"] <= row["prefix_tokens"] for row in formal
        ),
        unique_append_per_repeat=len(set(suffix_keys)) == len(suffix_keys),
        server_cleaned_up=status.get("server_cleaned_up", False),
        server_port_closed=status.get("server_port_closed", False),
        phase_complete=status.get("phase") == "complete" and status.get("ok"),
    )
    if not all(validation[key] for key in (
        "exact_formal_grid",
        "both_warmups_per_case",
        "output_length_exact",
        "prompt_lengths_exact",
        "every_formal_query_reports_cache_hit",
        "no_cached_tokens_beyond_shared_prefix",
        "unique_append_per_repeat",
        "server_cleaned_up",
        "server_port_closed",
        "phase_complete",
    )):
        raise ValueError("KV cache experiment validation failed: " + json.dumps(validation))

    result = dict(manifest=manifest, status=status, rows=rows, validation=validation)
    (run / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_csv(
        run / "kv_cache_ttft.csv",
        [
            "prefix_tokens",
            "append_tokens",
            "total_input_tokens",
            "samples",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "ttft_min_ms",
            "ttft_max_ms",
            "cached_tokens_p50",
            "cached_tokens_p95",
            "prefix_fraction_p50",
            "full_prefix_hits",
        ],
        [
            [
                row["prefix_tokens"],
                row["append_tokens"],
                row["total_input_tokens"],
                row["samples"],
                row["ttft_ms"]["median"],
                row["ttft_ms"]["p95"],
                row["ttft_ms"]["minimum"],
                row["ttft_ms"]["maximum"],
                row["cached_tokens"]["median"],
                row["cached_tokens"]["p95"],
                row["cache_fraction"]["median"],
                row["full_prefix_hit_count"],
            ]
            for row in rows
        ],
    )
    write_csv(
        run / "kv_cache_samples.csv",
        [
            "prefix_tokens",
            "append_tokens",
            "repeat",
            "ttft_ms",
            "cached_tokens",
            "cached_prefix_fraction",
            "full_prefix_hit",
            "prompt_tokens",
            "suffix_sha256",
        ],
        [
            [
                row["prefix_tokens"],
                row["append_tokens"],
                row["repeat"],
                row["ttft_ms"],
                row["cached_tokens"],
                row["cached_prefix_fraction"],
                row["full_prefix_hit"],
                row["server_meta"]["prompt_tokens"],
                row["suffix_sha256"],
            ]
            for row in formal
        ],
    )
    lines = [
        "# Nano KV cache 命中下的 TTFT",
        "",
        f"运行时间：{manifest['started_at']}。单卡 H20，Nano BF16，TP{manifest['tp']} / EP1 / DP1，并发 1。Radix prefix cache 显式启用。正式请求 {len(formal)}/{validation['expected_formal_samples']} 条，每组做 2 次不计时预热。",
        "",
        "前缀和追加长度分别取 64、512、2048、8192、32768 token，组合为 5×5。每组先发送长度恰为前缀的请求以写入 prefix KV，再发送一条同样的前缀加指定长度的独立后缀预热完整输入形状；随后测 5 条后缀首 token 不同的正式请求。这样每条正式请求只命中共享前缀，且输入形状已预热。输入 ID 精确控制长度；不同组合使用独立前缀。输出固定 1 token。",
        "",
        "为了避免 Mem 状态改变 KV 的计算语义，整个扫描只用一个已初始化的 Nano Mem 会话；开始前提交一次固定种子，之后会话状态驻留且只读。SGLang 响应的 `meta_info.cached_tokens` 是每条正式请求的实际命中证据。`cached_tokens` 不超过指定共享前缀，否则该记录被拒收。TTFT 在客户端 loopback HTTP 请求开始后计至首个带输出 token 的 SSE 帧；会话 lease 和状态检查在计时区外。",
        "",
        "Radix cache 是显式实验配置。MemT 通用 launcher 默认仍关闭它；本实验的共享前缀只在同一个不变 Mem 状态会话内复用。结果适用于该限制下的前缀缓存请求，不代表跨 Mem 状态会话共享缓存是安全的。",
        "",
        "下表为 TTFT 中位数 / P95，单位 ms；另列实际命中的缓存 token 中位数和完整前缀命中数（每组共 5 次）。",
        "",
    ]
    display = [
        [
            row["prefix_tokens"],
            row["append_tokens"],
            row["total_input_tokens"],
            number(row["ttft_ms"]["median"]),
            number(row["ttft_ms"]["p95"]),
            number(row["cached_tokens"]["median"]),
            f"{row['full_prefix_hit_count']}/{row['samples']}",
        ]
        for row in rows
    ]
    lines += table(
        [
            "前缀 token",
            "追加 token",
            "总输入 token",
            "TTFT P50",
            "TTFT P95",
            "命中 token P50",
            "完整前缀命中",
        ],
        display,
    )
    lines += [
        "",
        "## TTFT 矩阵",
        "",
        "每格为 TTFT 中位数 / 实际命中缓存 token 中位数。",
        "",
    ]
    lines += table(
        ["前缀\\追加"] + manifest["append_lengths"],
        [
            [prefix]
            + [
                f"{number(next(row for row in rows if row['prefix_tokens'] == prefix and row['append_tokens'] == added)['ttft_ms']['median'])} / "
                f"{number(next(row for row in rows if row['prefix_tokens'] == prefix and row['append_tokens'] == added)['cached_tokens']['median'])}"
                for added in manifest["append_lengths"]
            ]
            for prefix in manifest["prefix_lengths"]
        ],
    )
    lines += [
        "",
        "![KV cache TTFT](kv_cache_ttft.png)",
        "",
        "缓存验证：所有正式请求都报告正的 `cached_tokens`；总输入长度与前缀＋追加相符；不同重复的追加内容互异；没有请求命中超过目标前缀的 token。完整校验和逐样本值见 JSON/CSV。",
        "",
        "仅包含每个请求首 token 的 TTFT，不报告 decode TPOT。CPU、互连及服务器上其他 GPU 任务未独占，结果是该配置下的实测，不作排队或尾延迟保证。",
        "",
    ]
    (run / "实验结果.md").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = [
        [
            next(
                row["ttft_ms"]["median"]
                for row in rows
                if row["prefix_tokens"] == prefix and row["append_tokens"] == added
            )
            for added in manifest["append_lengths"]
        ]
        for prefix in manifest["prefix_lengths"]
    ]
    fig, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    image = axis.imshow(matrix, cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(manifest["append_lengths"])), manifest["append_lengths"])
    axis.set_yticks(range(len(manifest["prefix_lengths"])), manifest["prefix_lengths"])
    axis.set_xlabel("Appended tokens")
    axis.set_ylabel("Cached prefix tokens")
    axis.set_title("Nano / H20 / radix KV cache hit / median TTFT (ms)")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            axis.text(j, i, f"{value:.1f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=axis, label="TTFT (ms)")
    fig.savefig(run / "kv_cache_ttft.png", dpi=180)
    fig.savefig(run / "kv_cache_ttft.svg")
    plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    build(parser.parse_args().run.resolve())
