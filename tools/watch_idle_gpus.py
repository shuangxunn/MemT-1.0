#!/usr/bin/env python3
"""Poll GPUs inside memt-dev and resume one explicit local Codex session."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone


CONTAINER = "memt-dev"
REMOTE_SCRIPT = "/workspace/tools/watch_idle_gpus.py"
DEFAULT_HOST = "zh@154.8.195.211"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def nonnegative_number(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative number")
    return result


def numeric(value: str, field: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid {field}: {value!r}")
    return result


def parse_gpu_csv(gpu_csv: str, process_csv: str) -> list[dict]:
    """Unknown/incomplete metrics fail closed instead of counting as idle."""
    busy_uuids = set()
    for row in csv.reader(io.StringIO(process_csv)):
        if not row or not any(part.strip() for part in row):
            continue
        if len(row) != 2 or not row[0].strip().startswith("GPU-"):
            raise ValueError(f"invalid compute-process record: {row!r}")
        if int(row[1].strip()) < 1:
            raise ValueError("invalid compute PID")
        busy_uuids.add(row[0].strip())

    gpus = []
    seen_indices, seen_uuids = set(), set()
    for row in csv.reader(io.StringIO(gpu_csv)):
        if not row or not any(part.strip() for part in row):
            continue
        if len(row) != 6:
            raise ValueError(f"invalid GPU record: {row!r}")
        index, gpu_uuid, name, used, total, util = (part.strip() for part in row)
        index = int(index)
        if index < 0 or index in seen_indices or gpu_uuid in seen_uuids:
            raise ValueError("invalid or duplicate GPU identity")
        if not gpu_uuid.startswith("GPU-") or not name:
            raise ValueError("missing GPU identity")
        used, total, util = numeric(used, "memory.used"), numeric(total, "memory.total"), numeric(util, "utilization.gpu")
        if total <= 0 or used > total or util > 100:
            raise ValueError("GPU metrics out of range")
        seen_indices.add(index)
        seen_uuids.add(gpu_uuid)
        gpus.append({"index": index, "uuid": gpu_uuid, "name": name,
                     "memory_used_mib": used, "memory_total_mib": total,
                     "utilization_pct": util, "has_compute_process": gpu_uuid in busy_uuids})
    if not gpus:
        raise ValueError("nvidia-smi returned no GPUs")
    if busy_uuids - seen_uuids:
        raise ValueError("compute-process UUID does not match a visible physical GPU")
    return sorted(gpus, key=lambda gpu: gpu["index"])


def probe() -> dict:
    def query(fields: str, kind: str) -> str:
        return subprocess.run(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="strict",
            check=True, timeout=15,
        ).stdout

    gpu_csv = query("index,uuid,name,memory.used,memory.total,utilization.gpu", "gpu")
    process_csv = query("gpu_uuid,pid", "compute-apps")
    return {"version": 1, "checked_at": now(), "gpus": parse_gpu_csv(gpu_csv, process_csv)}


def ssh_command(host: str, arguments: list[str]) -> list[str]:
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        raise ValueError("invalid SSH destination")
    # No remote shell probes, host files, or other containers are used.
    remote_command = shlex.join(["docker", "exec", "-i", CONTAINER, *arguments])
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
            host, remote_command]


def remote_run(host: str, arguments: list[str], data: bytes | None = None) -> str:
    result = subprocess.run(ssh_command(host, arguments), input=data, capture_output=True, timeout=60)
    if result.returncode:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"container command failed ({result.returncode}): {error}")
    return result.stdout.decode("utf-8")


def sync_probe(host: str) -> str:
    data = Path(__file__).read_bytes()
    expected = hashlib.sha256(data).hexdigest()
    installer = (
        "import hashlib,pathlib,sys; data=sys.stdin.buffer.read(); "
        f"p=pathlib.Path({REMOTE_SCRIPT!r}); p.parent.mkdir(parents=True,exist_ok=True); "
        "p.write_bytes(data); print(hashlib.sha256(p.read_bytes()).hexdigest())"
    )
    actual = remote_run(host, ["python3", "-c", installer], data).strip()
    if actual != expected:
        raise RuntimeError("remote script SHA-256 mismatch")
    return actual


def remote_probe(host: str) -> dict:
    result = json.loads(remote_run(host, ["python3", REMOTE_SCRIPT, "probe"]))
    if result.get("version") != 1 or not isinstance(result.get("gpus"), list) or not result["gpus"]:
        raise ValueError("invalid remote GPU snapshot")
    # Validate the complete snapshot again before it may trigger a wake.
    rows, processes = [], []
    for gpu in result["gpus"]:
        if not isinstance(gpu["has_compute_process"], bool):
            raise ValueError("invalid compute-process flag")
        rows.append([gpu["index"], gpu["uuid"], gpu["name"], gpu["memory_used_mib"],
                     gpu["memory_total_mib"], gpu["utilization_pct"]])
        if gpu["has_compute_process"]:
            processes.append([gpu["uuid"], 1])
    def as_csv(records: list[list]) -> str:
        buffer = io.StringIO()
        csv.writer(buffer).writerows(records)
        return buffer.getvalue()
    result["gpus"] = parse_gpu_csv(as_csv(rows), as_csv(processes))
    return result


def idle_gpus(snapshot: dict, memory_mib: float, utilization_pct: float) -> list[dict]:
    return [gpu for gpu in snapshot["gpus"]
            if gpu["memory_used_mib"] <= memory_mib
            and gpu["utilization_pct"] <= utilization_pct
            and not gpu["has_compute_process"]]


def codex_binary(explicit: str | None) -> str:
    # VS Code may bundle a newer CLI than the npm command on PATH. Prefer the
    # running session's version when it can be identified without changing config.
    version = os.environ.get("CODEX_VERSION")
    if not explicit and os.name == "nt" and version:
        extensions = Path.home() / ".vscode" / "extensions"
        for bundled in sorted(extensions.glob("openai.chatgpt-*/bin/windows-*/codex.exe"), reverse=True):
            try:
                info = subprocess.run([str(bundled), "--version"], stdin=subprocess.DEVNULL,
                                      capture_output=True, text=True, timeout=5, check=True)
            except (OSError, subprocess.SubprocessError):
                continue
            if info.stdout.strip() == f"codex-cli {version}":
                return str(bundled.resolve())
    candidate = explicit or shutil.which("codex")
    if not candidate:
        raise RuntimeError("codex is not on PATH; supply --codex-bin")
    path = Path(candidate)
    if os.name == "nt" and path.suffix.lower() in (".cmd", ".bat", ".ps1"):
        # Prefer the native binary over npm's shell wrapper; prompts travel via stdin.
        native = list((path.parent / "node_modules" / "@openai" / "codex" / "node_modules" /
                       "@openai").glob("codex-win32-*/vendor/*/bin/codex.exe"))
        if len(native) != 1:
            raise RuntimeError("supply --codex-bin pointing to the native codex.exe")
        path = native[0]
    if not path.is_file():
        raise RuntimeError(f"Codex binary does not exist: {path}")
    return str(path.resolve())


def wake_prompt(args: argparse.Namespace, snapshot: dict, available: list[dict]) -> str:
    selected = available[:args.k]
    details = "\n".join(
        f"- GPU {gpu['index']}: {gpu['uuid']}, {gpu['memory_used_mib']:g} MiB, "
        f"utilization {gpu['utilization_pct']:g}%" for gpu in selected
    )
    return (
        f"GPU watcher: {args.host}, container {CONTAINER}, checked at {snapshot['checked_at']}.\n"
        f"At least {args.k} idle GPU(s) are available. Suggested physical GPU identities:\n{details}\n"
        "This snapshot does not reserve GPUs. Recheck inside memt-dev before using them; "
        "prefer UUIDs when setting CUDA_VISIBLE_DEVICES.\n"
        "服务器操作只能发生在 memt-dev 容器内。请继续当前会话中已获授权且尚未完成的工作；"
        "如果没有待续任务，只报告 GPU 已就绪。不要因为此通知自行启动新的实验。"
        "本监控触发后即结束，不要自动重新启动监控。\n"
        + (args.message or "")
    )


def wake(args: argparse.Namespace, snapshot: dict, available: list[dict], state_dir: Path) -> int:
    command = [args.codex_bin, "exec", "--cd", str(args.workspace), "resume",
               "--skip-git-repo-check", "--json", "--output-last-message",
               str(state_dir / "wake_reply.txt"), args.session_id, "-"]
    prompt = wake_prompt(args, snapshot, available)
    (state_dir / "wake_prompt.txt").write_text(prompt, encoding="utf-8")
    environment = os.environ.copy()
    environment.pop("CODEX_THREAD_ID", None)
    environment.pop("CODEX_SESSION_ID", None)
    with (state_dir / "codex.jsonl").open("ab") as output, (state_dir / "codex.stderr.log").open("ab") as error:
        result = subprocess.run(command, input=prompt.encode("utf-8"), stdout=output, stderr=error,
                                cwd=args.workspace, env=environment)
    return result.returncode


class SessionLock:
    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.file = self.path.open("a+b")
        self.file.seek(0, io.SEEK_END)
        if self.file.tell() == 0:
            self.file.write(b"0")
            self.file.flush()
        self.file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise RuntimeError("another watcher is already running for this session") from None
        return self

    def __exit__(self, *exc):
        # Explicit unlock is needed on Windows; POSIX close releases flock.
        if os.name == "nt":
            import msvcrt
            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        self.file.close()


def record(state_dir: Path, **fields) -> None:
    state = {"updated_at": now(), "pid": os.getpid(), **fields}
    temporary = state_dir / "status.tmp"
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(state_dir / "status.json")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def watch(args: argparse.Namespace) -> int:
    if not args.session_id:
        raise ValueError("--session-id or CODEX_THREAD_ID/CODEX_SESSION_ID is required")
    args.session_id = str(uuid.UUID(args.session_id))
    args.workspace = args.workspace.resolve()
    if not args.workspace.is_dir():
        raise ValueError("workspace directory does not exist")
    if not args.dry_run:
        args.codex_bin = codex_binary(args.codex_bin)
    state_dir = args.workspace / "MemT-1.0" / ".gpu-watch" / args.session_id
    state_dir.mkdir(parents=True, exist_ok=True)
    with SessionLock(state_dir / "watch.lock"):
        record(state_dir, status="starting", session_id=args.session_id, k=args.k)
        if args.initial_delay:
            log(f"Starting in {args.initial_delay:g}s; session={args.session_id}; k={args.k}")
            time.sleep(args.initial_delay)
        synced = False
        while True:
            try:
                if not synced:
                    digest = sync_probe(args.host)
                    log(f"Synced probe to {CONTAINER}:{REMOTE_SCRIPT}; SHA-256={digest}")
                    synced = True
                snapshot = remote_probe(args.host)
                available = idle_gpus(snapshot, args.max_memory_mib, args.max_utilization)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
                log(f"Query failed; retry in {args.interval}s: {error}")
                record(state_dir, status="query_failed", session_id=args.session_id, k=args.k, error=str(error))
            else:
                indices = [gpu["index"] for gpu in available]
                log(f"Idle GPUs: {indices} ({len(available)}/{args.k} required)")
                status = "ready" if len(available) >= args.k else "waiting"
                record(state_dir, status=status, session_id=args.session_id, k=args.k,
                       idle_gpus=available, snapshot=snapshot)
                if len(available) >= args.k:
                    if args.dry_run:
                        log("Dry run: condition satisfied; no Codex turn submitted")
                        return 0
                    record(state_dir, status="waking", session_id=args.session_id, k=args.k, idle_gpus=available)
                    log(f"Resuming Codex session {args.session_id}; output in {state_dir}")
                    # A submitted turn is attempted once. An ambiguous failure is never auto-resubmitted.
                    try:
                        result = wake(args, snapshot, available, state_dir)
                    except OSError as error:
                        record(state_dir, status="wake_failed", session_id=args.session_id, error=str(error))
                        raise
                    record(state_dir, status="completed" if result == 0 else "wake_failed",
                           session_id=args.session_id, k=args.k, idle_gpus=available, codex_exit_code=result)
                    log(f"Codex exited with code {result}; watcher stopped")
                    return result
            time.sleep(args.interval)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("probe", help="run inside memt-dev; emit nvidia-smi JSON")
    for command in ("sync", "check", "watch"):
        child = commands.add_parser(command)
        child.add_argument("--host", default=DEFAULT_HOST)
        if command != "sync":
            child.add_argument("-k", type=positive_int, default=2)
            child.add_argument("--max-memory-mib", type=nonnegative_number, default=1024)
            child.add_argument("--max-utilization", type=nonnegative_number, default=5)
        if command == "watch":
            child.add_argument("--interval", type=positive_int, default=180, help="seconds between queries")
            child.add_argument("--initial-delay", type=nonnegative_number, default=0)
            child.add_argument("--session-id", default=os.environ.get("CODEX_THREAD_ID") or os.environ.get("CODEX_SESSION_ID"))
            child.add_argument("--workspace", type=Path, default=Path.cwd())
            child.add_argument("--codex-bin")
            child.add_argument("--message", help="extra instructions for the resumed turn")
            child.add_argument("--dry-run", action="store_true", help="wait for availability without resuming Codex")
    return result


def main() -> int:
    args = parser().parse_args()
    try:
        if args.command == "probe":
            print(json.dumps(probe()))
            return 0
        if args.command == "sync":
            print(sync_probe(args.host))
            return 0
        if args.command == "check":
            sync_probe(args.host)
            snapshot = remote_probe(args.host)
            snapshot["idle_gpus"] = idle_gpus(snapshot, args.max_memory_mib, args.max_utilization)
            snapshot["required"] = args.k
            snapshot["ready"] = len(snapshot["idle_gpus"]) >= args.k
            print(json.dumps(snapshot, ensure_ascii=False, indent=2))
            return 0 if snapshot["ready"] else 2
        return watch(args)
    except KeyboardInterrupt:
        log("Stopped by user")
        return 130
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
