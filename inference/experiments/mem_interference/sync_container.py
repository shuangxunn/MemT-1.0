"""Sync this checkout directly through docker exec; no remote host files."""

import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEST = "/workspace/imr-v1"
OUT = Path(__file__).resolve().parent
EXCLUDE = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "results",
    ".venv",
    ".gpu-watch",
}
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "zh@154.8.195.211"]


def remote(code, *, check=True):
    return subprocess.run(
        SSH + ["docker exec -i memt-dev /opt/memt-venv/bin/python -"],
        input=code.encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def sync():
    remote(
        "import pathlib;pathlib.Path("
        + repr(DEST)
        + ").mkdir(parents=True,exist_ok=True)"
    )
    files = sorted(
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and not any(
            x in EXCLUDE or x.endswith(".egg-info") for x in p.relative_to(ROOT).parts
        )
    )
    manifest = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for p in files:
            archive.add(p, arcname=p.relative_to(ROOT).as_posix(), recursive=False)
    subprocess.run(
        SSH + ["docker exec -i memt-dev tar -xzf - -C " + DEST],
        input=stream.getvalue(),
        check=True,
    )
    result = remote(
        "import hashlib,json,pathlib\n"
        "root=pathlib.Path(" + repr(DEST) + ")\n"
        "expected=json.loads(" + repr(json.dumps(manifest)) + ")\n"
        "mismatches=[name for name,digest in expected.items() if not (root/name).is_file() or hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest]\n"
        "print(json.dumps({'files':len(expected),'mismatches':mismatches}))\n"
        "raise SystemExit(bool(mismatches))\n"
    )
    report = json.loads(result.stdout)
    report["commit"] = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    report["dirty"] = bool(
        subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"])
    )
    report["destination"] = DEST
    (OUT / "results").mkdir(exist_ok=True)
    (OUT / "results" / "sync_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf8"
    )
    (OUT / "results" / "sync_verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    remote(
        "import pathlib; p=pathlib.Path("
        + repr(DEST + "/inference/experiments/mem_interference/results")
        + "); p.mkdir(parents=True,exist_ok=True); (p/'source_sync.json').write_text("
        + repr(json.dumps({**report, "sha256": manifest}, indent=2))
        + ")"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    sync()
