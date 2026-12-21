"""Copy W1 result bytes, audit occupancy independently, and render the report."""

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime

from sync_container import OUT, ROOT, remote

NAME = "w1_alpha1_h120_q1_m6"
REMOTE_FILE = "/workspace/inference/experiments/mem_fairness/results/" + NAME + ".json"
REFERENCE_SHA = "6febe1f01df542cae13daa2e509d22d1a86b78b22bfad21ef4f44b027c549e53"


def audit_result(result):
    policy = result["policy"]
    assert policy["alpha"] == 1
    assert policy["active_window_seconds"] == 120
    assert policy["minimum_residency_seconds"] == 1
    assert policy["slot_count_M"] == 6
    assert result["trace_sha256"] == REFERENCE_SHA
    assert result["baseline_reproduction_check"]["matches_saved_w1_result"]
    assert result["request_accounting_verified"]
    assert result["measurement_requests"] == 867
    assert result["warmup_requests"] == 451
    records = result["request_records"]
    assert len(records) == 1318
    assert len({r["trace_order"] for r in records}) == len(records)
    assert sum(r["measured"] for r in records) == 867
    start = int(datetime.fromisoformat(result["measurement_start"]).timestamp() * 1000)
    end = int(datetime.fromisoformat(result["measurement_end"]).timestamp() * 1000)
    resident = {}
    seconds = Counter()
    last = int(datetime.fromisoformat(result["warmup_start"]).timestamp() * 1000)
    for row in records:
        at = row["admitted_ms"]
        assert at >= last
        left, right = max(last, start), min(at, end)
        if right > left:
            for tenant, count in Counter(resident.values()).items():
                seconds[tenant] += (right - left) / 1000 * count
        if row["victim"] is not None:
            assert row["victim"] in resident
            del resident[row["victim"]]
        actual = "hit" if row["session"] in resident else None
        if actual is not None:
            assert row["actual_outcome"] == actual
        resident[row["session"]] = row["tenant"]
        assert len(resident) <= 6
        assert row["resident_counts_after"] == dict(Counter(resident.values()))
        assert row["completion_ms"] - row["admitted_ms"] == row["service_duration_ms"]
        assert row["admitted_ms"] - row["arrival_ms"] == row["admission_wait_ms"]
        assert row["admission_wait_ms"] >= 0
        last = at
    if last < end:
        for tenant, count in Counter(resident.values()).items():
            seconds[tenant] += (end - max(last, start)) / 1000 * count

    for tenant, values in result["users"].items():
        rows = [r for r in records if r["measured"] and r["tenant"] == tenant]
        assert len(rows) == values["requests"]
        outcomes = Counter(r["arrival_outcome"] for r in rows)
        assert outcomes["hit"] == values["hits"]
        assert outcomes["miss"] == values["restoration_misses"]
        assert outcomes["allocation"] == values["first_touch_allocations"]
        assert (
            sum(r["admission_wait_ms"] for r in rows)
            == values["admission_wait_ms_total"]
        )
        assert (
            sum(r["admission_wait_ms"] > 0 for r in rows)
            == values["admission_wait_positive_requests"]
        )
        assert math.isclose(seconds[tenant], values["slot_seconds"], abs_tol=1e-7)
    assert math.isclose(sum(seconds.values()), 6 * 3600, abs_tol=1e-7)
    return {
        "passed": True,
        "independent_occupancy_reconstruction": True,
        "warmup_requests": 451,
        "measurement_requests": 867,
        "unique_request_records": 1318,
        "slot_seconds_total": sum(seconds.values()),
    }


def percent(value):
    return f"{value * 100:.2f}%"


def render(result, digest):
    lines = [
        "# W1 同段离线回放：α=1、H=120 秒、Q=1 秒、M=6",
        "",
        f"执行时间：{result['executed_at']}。本机开发回放与核验脚本，在 `memt-dev` 容器内运行，未启动模型服务、未使用 GPU。",
        "",
        "## 方法与统计口径",
        "",
        "沿用原 [实验结果.md](实验结果.md) 的 W1：FreeInference 2026-06-21 分片，北京时间 18:05–18:35 预热，18:35–19:35 测量。所有账号与请求均纳入，保留原始到达时间、账号/session 归属及请求时长。预热 451 次；测量 867 次、5 个租户、20 个 session。预热开始前的 1 个已有 session 置于 CPU 后备。",
        "",
        f"分片 SHA-256：`{result['trace_sha256']}`。CPU 后备上限沿用 4,026,531,840 字节（96 份 40 MiB 状态），租户等权。M=6 是整个共享 Mem 槽池的总数；按原 W1 仅回放会话访问，不凭空添加 commit/candidate 工作负载。",
        "",
        "新策略直接调用当前 `memt_sglang.runtime.fairness.MemFairness` 的 shares/victims/order。α=1，H=120 秒，Q=1 秒。前台开始与结束刷新活跃/LRU；命中已有驻留状态不重启 Q。分配依次使用空闲槽、陈旧租户、满足底线的让出者、自租户 LRU，仍不足则等待。",
        "",
        "原 W1 在无空闲 victim 时立即拒绝；本轮新策略在此处排队。请求到达时间不变，准入后仍服务原 `end_ms-start_ms` 时长，即模拟完成时间为准入时间加原服务时长，期间固定 GPU 状态。同 session 如产生执行重叠则按到达顺序等待；本段未发生这种序列化。H、Q 和完成事件均按事件时钟推进。",
        "",
        "命中/恢复未命中按原请求到达时的驻留状态计量，命中率分母为命中数 + 成功恢复未命中数，首次分配、容量拒绝不进入分母。槽·时间只在测量的一小时内积分，分母为所有租户实际占用槽·时间之和。准入队列入口包含可立即准入的恢复/分配；只有等待时间大于 0 才计实际等待。",
        "",
        "原 trace 没有 Mem 事务和备份版本标记，因此沿用旧 W1 的租户内 LRU 抽象，不推断 clean/dirty。不模拟物理传输耗时、恢复带宽、原生计算排队或控制超时；不估计 TTFT。结果是离线策略回放，不是在线吞吐或尾延迟实测。",
        "",
        "## 本轮结果",
        "",
        "| 租户 | 请求数 | 命中数 | 恢复未命中数 | 首次分配数 | 容量拒绝数 | Mem 命中率 | 槽·时间占比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tenant, v in result["users"].items():
        lines.append(
            f"| {tenant} | {v['requests']} | {v['hits']} | {v['restoration_misses']} | {v['first_touch_allocations']} | {v['capacity_errors']} | {percent(v['restored_state_hit_rate'])} | {percent(v['slot_time_share'])} |"
        )
    lines += [
        "",
        "## 与同段全局 LRU 对照",
        "",
        "| 租户 | 原命中率 | 本轮命中率 | 差值（百分点） | 原槽·时间占比 | 本轮槽·时间占比 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tenant, v in result["users"].items():
        old = result["legacy_users"][tenant]
        lines.append(
            f"| {tenant} | {percent(old['restored_state_hit_rate'])} | {percent(v['restored_state_hit_rate'])} | {(v['restored_state_hit_rate'] - old['restored_state_hit_rate']) * 100:+.2f} | {percent(old['slot_time_share'])} | {percent(v['slot_time_share'])} |"
        )
    lines += [
        "",
        "U1、U4 命中率不变，U2、U3 的恢复未命中降至 0。U5 恢复未命中从 219 增至 293，命中率从 66.26% 降至 54.92%；其槽·时间占比从 72.70% 变为 72.51%。本段大多数 U5 回收为自租户替换。该对照描述这段负载的行为变化，不能由跨租户原始命中率或槽时间差直接推出普遍公平性保证。",
        "",
        "旧基线有 1 次容量拒绝，本轮 0 次。U5 旧命中率分母为 649（430+219），本轮为 650（357+293），因此对照包含原先被拒请求现已准入的影响。",
        "",
        "## 实际等待与回收",
        "",
        "| 租户 | 实际等待请求数 | 等待总计（毫秒） | 最大等待（毫秒） | 陈旧回收 | 让出者回收 | 自租户回收 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tenant, v in result["users"].items():
        lines.append(
            f"| {tenant} | {v['admission_wait_positive_requests']} | {v['admission_wait_ms_total']} | {v['admission_wait_ms_max']} | {v['stale_evictions']} | {v['cross_tenant_evictions']} | {v['own_tenant_evictions']} |"
        )
    lines += [
        "",
        "本轮共 7 个测量请求发生正等待，均为 U5；总等待 3,846 毫秒、最大 1,437 毫秒。其余请求在此零传输耗时模型中等待为 0。回收按触发请求属于测量窗口计数；槽时间始终按实际驻留的墙钟区间裁剪。",
        "",
        "## 核验与复现",
        "",
        "- 先重新回放旧 W1 全局 LRU，逐租户请求、命中、恢复未命中、首次分配、拒绝和槽·时间与原 JSON 一致。",
        "- 1,318 个预热及测量请求逐一记录，trace_order 唯一且无遗漏；测量请求保持 867。独立按准入/逐出记录重建槽·时间，与汇总一致，总计 21,600 槽秒。",
        "- 每步断言驻留数 ≤6、CPU 后备 ≤96、GPU/CPU 状态互斥、逻辑状态不丢失；active 必为驻留。回收时断言非 active 且满 Q，跨活跃租户让出后不得低于保底。",
        "- 5 项针对回放器的回归测试通过，覆盖命中不重启 Q、等待后的时长保持、Q 单独唤醒、完成刷新 H、同 session 序列化。",
        "",
        "容器内复现：",
        "",
        "```sh",
        "cd /workspace/inference",
        "/opt/memt-venv/bin/python experiments/mem_fairness/replay_w1_fairness.py --alpha 1 --horizon-seconds 120 --quantum-seconds 1 --slots 6 --cpu-capacity 96",
        "```",
        "",
        f"- [完整 JSON]({NAME}.json)，包含所有请求记录、基线对照、参数及代码哈希。",
        f"- [逐请求 CSV]({NAME}_requests.csv)。",
        f"- [独立核验]({NAME}_audit.json)。",
        f"- JSON SHA-256：`{digest}`。",
        "- 回放代码位于 `MemT-1.0/inference/experiments/mem_fairness/replay_w1_fairness.py`；容器结果位于 `/workspace/inference/experiments/mem_fairness/results/`。",
        "",
        "原实验结果文档保留原样，本文件作为新参数结果单独保存。",
        "",
    ]
    return "\n".join(lines)


def main():
    destination = ROOT.parent / ".research/rq2_lru"
    original = destination / "实验结果.md"
    original_hash = hashlib.sha256(original.read_bytes()).hexdigest()
    response = remote(
        "import sys,pathlib;sys.stdout.buffer.write(pathlib.Path("
        + repr(REMOTE_FILE)
        + ").read_bytes())"
    )
    raw = response.stdout
    result = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    remote_hash = (
        remote(
            "import hashlib,pathlib;print(hashlib.sha256(pathlib.Path("
            + repr(REMOTE_FILE)
            + ").read_bytes()).hexdigest())"
        )
        .stdout.decode()
        .strip()
    )
    assert digest == remote_hash
    audit = audit_result(result)
    audit.update(
        result_sha256=digest,
        remote_bytes_equal=True,
        original_report_sha256=original_hash,
    )
    for target in (destination, OUT / "results"):
        target.mkdir(parents=True, exist_ok=True)
        (target / (NAME + ".json")).write_bytes(raw)
        (target / (NAME + "_audit.json")).write_text(
            json.dumps(audit, indent=2), encoding="utf-8"
        )
    records = result["request_records"]
    with (destination / (NAME + "_requests.csv")).open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = render(result, digest)
    (destination / (NAME + ".md")).write_text(report, encoding="utf-8")
    assert hashlib.sha256(original.read_bytes()).hexdigest() == original_hash
    print(
        json.dumps(
            {"audit": audit, "report": str(destination / (NAME + ".md"))},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
