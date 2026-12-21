"""Collect result bytes from memt-dev and independently verify each file hash."""

import hashlib
import io
import json
import tarfile

from .sync_container import DEST, OUT, remote


def main():
    target = OUT / "results"
    target.mkdir(exist_ok=True)
    code = (
        "import pathlib,hashlib,json,tarfile,sys,io\n"
        "root=pathlib.Path("
        + repr(DEST + "/inference/experiments/mem_interference/results")
        + ")\n"
        "files=[p for p in sorted(root.rglob('*')) if p.is_file() and 'state' not in p.relative_to(root).parts]\n"
        "hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}\n"
        "with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:\n"
        " for p in files: archive.add(p,arcname=p.relative_to(root).as_posix(),recursive=False)\n"
        " data=json.dumps(hashes,indent=2).encode(); entry=tarfile.TarInfo('collected_manifest.json');entry.size=len(data);archive.addfile(entry,io.BytesIO(data))\n"
    )
    result = remote(code)
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:gz") as archive:
        for item in archive:
            path = (target / item.name).resolve()
            if not item.isfile() or not path.is_relative_to(target.resolve()):
                raise ValueError("Invalid result archive entry")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(item).read())
    hashes = json.loads((target / "collected_manifest.json").read_text())
    mismatches = [
        name
        for name, digest in hashes.items()
        if hashlib.sha256((target / name).read_bytes()).hexdigest() != digest
    ]
    report = {"files": len(hashes), "mismatches": mismatches}
    (target / "collection_verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
