"""Measure TTFT after a shared input prefix is present in SGLang's radix cache."""

import argparse
import hashlib
import json
import random
import socket
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from run import (
    HERE,
    Server,
    append,
    build_prompts,
    dump,
    gpu_probe,
    monitor,
    stream_query,
)

LENGTHS = [64, 512, 2048, 8192, 32768]


def word_token_ids(tokenizer):
    """Find ordinary, single-token ASCII words for exact synthetic input IDs."""
    special = set(tokenizer.all_special_ids)
    values = []
    for token, token_id in sorted(tokenizer.get_vocab().items(), key=lambda item: item[1]):
        if token_id in special:
            continue
        text = tokenizer.decode(
            [token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).strip()
        if text.isascii() and text.isalpha() and 2 <= len(text) <= 16:
            values.append(token_id)
    if len(values) < 256:
        raise RuntimeError("Tokenizer did not provide enough ordinary word tokens")
    return values


def case_token_ids(pool, prefix_len, append_len, case_index, repeat=None):
    """Use an isolated first token per case and per appended suffix."""
    prefix_rng = random.Random(81120261222 + case_index)
    marker_count = len(LENGTHS) * len(LENGTHS) * 6
    marker = pool[case_index]
    prefix = [marker]
    prefix.extend(prefix_rng.choices(pool[marker_count:], k=prefix_len - 1))
    if repeat is None:
        return prefix
    suffix_rng = random.Random(93020261222 + case_index * 10 + repeat)
    suffix_marker = (
        pool[len(LENGTHS) ** 2 + case_index * 5 + repeat]
        if repeat < 5
        else pool[len(LENGTHS) ** 2 * 6 + case_index]
    )
    suffix = [suffix_marker]
    suffix.extend(suffix_rng.choices(pool[marker_count:], k=append_len - 1))
    return prefix, suffix


def main(args):
    if sys.platform != "linux" or not Path("/.dockerenv").exists():
        raise RuntimeError("Execute inside the authorized memt-dev container")
    if args.repeats < 1:
        raise ValueError("repeats must be positive")
    run = (
        HERE
        / "results"
        / (
            datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
            + "-kv-cache"
        )
    )
    run.mkdir(parents=True)
    (run / "state").mkdir()
    args.enable_radix_cache = True
    manifest = dict(
        design="radix_prefix_cache_ttft",
        started_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        run=str(run),
        model=args.model,
        gpu_uuids=args.gpu_uuids.split(","),
        tp=len(args.gpu_uuids.split(",")),
        ep=1,
        dp=1,
        concurrency=1,
        prefix_lengths=LENGTHS,
        append_lengths=LENGTHS,
        cases=[
            dict(prefix_tokens=prefix, append_tokens=added)
            for prefix in LENGTHS
            for added in LENGTHS
        ],
        repeats=args.repeats,
        warmups_per_case=2,
        output_tokens=1,
        radix_cache_enabled=True,
        cache_hit_source="meta_info.cached_tokens returned by SGLang",
        input_ids="Synthetic ordinary tokenizer token IDs; exact lengths; unique first prefix token per cell and unique first append token per repeat",
        memory_state="One Nano MemT session seeded once, then held read-only across all cache warmups and measured requests",
    )
    status = dict(
        phase="starting",
        ok=False,
        run=str(run),
        expected_queries=len(manifest["cases"]) * (args.repeats + 2),
        completed_formal=0,
        total_formal=len(manifest["cases"]) * args.repeats,
    )
    dump(run / "manifest.json", manifest)
    dump(run / "status.json", status)
    append(run / "gpu_checks.jsonl", gpu_probe()[0])
    print(json.dumps(dict(event="run", **status)), flush=True)
    server = Server(args, run)
    stop = threading.Event()
    thread = None
    session = None
    current = None
    try:
        server.start()
        thread = threading.Thread(target=monitor, args=(run, stop), daemon=True)
        thread.start()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False
        )
        prompt_pool = word_token_ids(tokenizer)
        if len(prompt_pool) <= 6 * len(LENGTHS) ** 2 + len(LENGTHS) ** 2 - 1:
            raise RuntimeError("Tokenizer pool cannot provide unique prefix/suffix markers")
        seed_prompt = build_prompts(tokenizer, [2048])[2048]
        session = "lat_kv_" + uuid4().hex[:12]
        server.client.create_session(
            session,
            tenant_id="kv-cache-ttft",
            epoch=server.capabilities["epoch"],
        )
        server.client.commit(session, seed_prompt)

        for case_index, case in enumerate(manifest["cases"]):
            prefix_len = case["prefix_tokens"]
            append_len = case["append_tokens"]
            prefix_ids = case_token_ids(
                prompt_pool, prefix_len, append_len, case_index
            )
            # Complete a request containing precisely the shared prefix so SGLang
            # inserts its KV blocks before any timed append request.
            warm = dict(
                prefix_tokens=prefix_len,
                append_tokens=append_len,
                repeat=-1,
                warmup=True,
                warmup_type="prefix_insert",
                session=session,
                prefix_sha256=hashlib.sha256(
                    json.dumps(prefix_ids).encode()
                ).hexdigest(),
                suffix_sha256=None,
            )
            current = warm
            with server.client.lease(session) as lease:
                observed = server.client.control(session, "status", lease=lease)
                if not observed["resident"]:
                    raise RuntimeError("The seeded Mem state must stay GPU resident")
                warm.update(
                    stream_query(
                        server.client,
                        server.client.base_url,
                        session,
                        prefix_ids,
                        1,
                        lease,
                    )
                )
            warm["ok"] = True
            append(run / "queries.jsonl", warm)

            # Warm the exact measured input length once without reusing its
            # appended branch: all formal suffixes have another first token.
            shape_prefix, shape_suffix = case_token_ids(
                prompt_pool,
                prefix_len,
                append_len,
                case_index,
                repeat=args.repeats,
            )
            forbidden_warm_ids = set(warm["output_ids"])
            if shape_suffix[0] in forbidden_warm_ids:
                shape_suffix[0] = next(
                    token_id
                    for token_id in reversed(prompt_pool[6 * len(LENGTHS) ** 2 :])
                    if token_id not in forbidden_warm_ids
                )
            shape_warm = dict(
                prefix_tokens=prefix_len,
                append_tokens=append_len,
                repeat=-2,
                warmup=True,
                warmup_type="full_input_shape",
                session=session,
                prefix_sha256=hashlib.sha256(
                    json.dumps(shape_prefix).encode()
                ).hexdigest(),
                suffix_sha256=hashlib.sha256(
                    json.dumps(shape_suffix).encode()
                ).hexdigest(),
            )
            current = shape_warm
            with server.client.lease(session) as lease:
                observed = server.client.control(session, "status", lease=lease)
                if not observed["resident"]:
                    raise RuntimeError("The seeded Mem state must stay GPU resident")
                shape_warm.update(
                    stream_query(
                        server.client,
                        server.client.base_url,
                        session,
                        shape_prefix + shape_suffix,
                        1,
                        lease,
                    )
                )
            if shape_warm.get("cached_tokens") != prefix_len:
                raise RuntimeError(
                    "Full-length warmup did not reuse exactly the shared prefix: "
                    + json.dumps(
                        {
                            "prefix_tokens": prefix_len,
                            "cached_tokens": shape_warm.get("cached_tokens"),
                        }
                    )
                )
            shape_warm["ok"] = True
            append(run / "queries.jsonl", shape_warm)

            used_suffix_markers = set()
            for repeat in range(args.repeats):
                prefix_ids, suffix_ids = case_token_ids(
                    prompt_pool, prefix_len, append_len, case_index, repeat
                )
                # The first suffix ID must differ from the one-token warm output;
                # otherwise the cache could reuse a generated tail beyond P.
                suffix_marker = suffix_ids[0]
                forbidden = (
                    set(used_suffix_markers)
                    | set(warm["output_ids"])
                    | set(shape_warm["output_ids"])
                )
                while suffix_marker in forbidden:
                    suffix_marker = prompt_pool[(suffix_marker + repeat + 1) % len(prompt_pool)]
                    suffix_ids[0] = suffix_marker
                used_suffix_markers.add(suffix_marker)
                row = dict(
                    prefix_tokens=prefix_len,
                    append_tokens=append_len,
                    input_tokens=prefix_len + append_len,
                    requested_output_tokens=1,
                    repeat=repeat,
                    warmup=False,
                    session=session,
                    prefix_sha256=hashlib.sha256(
                        json.dumps(prefix_ids).encode()
                    ).hexdigest(),
                    suffix_sha256=hashlib.sha256(
                        json.dumps(suffix_ids).encode()
                    ).hexdigest(),
                    suffix_first_token=suffix_marker,
                )
                current = row
                status.update(
                    phase="query",
                    prefix_tokens=prefix_len,
                    append_tokens=append_len,
                    repeat=repeat,
                )
                dump(run / "status.json", status)
                with server.client.lease(session) as lease:
                    observed = server.client.control(session, "status", lease=lease)
                    if not observed["resident"]:
                        raise RuntimeError("The seeded Mem state was evicted")
                    row.update(
                        stream_query(
                            server.client,
                            server.client.base_url,
                            session,
                            prefix_ids + suffix_ids,
                            1,
                            lease,
                        )
                    )
                cached = row.get("cached_tokens")
                if type(cached) is not int or cached <= 0:
                    raise RuntimeError(
                        "Measured query did not report a positive meta_info.cached_tokens: "
                        + json.dumps({k: row.get(k) for k in ("prefix_tokens", "append_tokens", "server_meta")})
                    )
                if cached > prefix_len:
                    raise RuntimeError(
                        f"Cache hit {cached} exceeds the intended shared prefix {prefix_len}"
                    )
                row["cache_hit_verified"] = True
                row["cached_prefix_fraction"] = min(cached, prefix_len) / prefix_len
                row["full_prefix_hit"] = cached >= prefix_len
                row["ok"] = True
                append(run / "queries.jsonl", row)
                status["completed_formal"] += 1
                current = None
                print(
                    json.dumps(
                        {
                            "event": "query",
                            **{
                                key: value
                                for key, value in row.items()
                                if key != "server_meta"
                            },
                        }
                    ),
                    flush=True,
                )
                dump(run / "status.json", status)
        server.client.close(session)
        session = None
        status.update(
            phase="complete",
            ok=True,
            finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        )
    except BaseException as error:
        if current is not None:
            current.update(
                ok=False,
                error=f"{type(error).__name__}: {error}",
                failed_at_ns=time.time_ns(),
            )
            append(run / "failures.jsonl", current)
        status.update(
            phase="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        stop.set()
        if thread is not None:
            thread.join(timeout=25)
        if session is not None:
            try:
                server.client.close(session)
            except Exception as error:
                append(run / "cleanup_errors.jsonl", dict(error=str(error)))
        server.stop()
        status["server_cleaned_up"] = True
        with socket.socket() as check:
            check.settimeout(2)
            status["server_port_closed"] = (
                check.connect_ex(("127.0.0.1", args.port)) != 0
            )
        status["gpu_after"] = gpu_probe()[0]
        dump(run / "status.json", status)
        print(json.dumps(dict(event="finished", **status)), flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/zh/models/MemT-1.0-Nano")
    parser.add_argument("--gpu-uuids", required=True)
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument("--port", type=int, default=31021)
    parser.add_argument("--repeats", type=int, default=5)
    raise SystemExit(main(parser.parse_args()))
