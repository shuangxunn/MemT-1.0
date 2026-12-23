"""Copy one experiment result tree directly out of memt-dev, with hashes."""

import argparse
import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(name):
    if (
        not name
        or Path(name).name != name
        or any(value in name for value in ("/", "\\", ".."))
    ):
        raise ValueError("Pass one run directory name")
    spec = importlib.util.spec_from_file_location(
        "memt_sync", HERE.parent / "mem_fairness/sync_container.py"
    )
    sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync)
    code = """
import hashlib,io,json,pathlib,sys,tarfile
root=pathlib.Path('/workspace/inference/experiments/nano_latency/results')/RUN_NAME
manifest={}
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as out:
    for path in sorted(root.rglob('*')):
        if not path.is_file() or 'state' in path.relative_to(root).parts or path.suffix=='.tmp':
            continue
        manifest[path.relative_to(root).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
        out.add(path,arcname=path.relative_to(root).as_posix(),recursive=False)
    data=json.dumps(manifest,indent=2).encode()
    item=tarfile.TarInfo('collected_manifest.json');item.size=len(data)
    out.addfile(item,io.BytesIO(data))
"""
    result = sync.remote("RUN_NAME=" + repr(name) + "\n" + code)
    target = (HERE / "results" / name).resolve()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:gz") as archive:
        for member in archive:
            path = (target / member.name).resolve()
            if not path.is_relative_to(target) or not member.isfile():
                raise ValueError("Invalid archive member")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(member).read())
    manifest = json.loads((target / "collected_manifest.json").read_text())
    mismatches = [
        name
        for name, digest in manifest.items()
        if hashlib.sha256((target / name).read_bytes()).hexdigest() != digest
    ]
    (target / "collection_verification.json").write_text(
        json.dumps(dict(files=len(manifest), mismatches=mismatches), indent=2)
    )
    if mismatches:
        raise RuntimeError("Collected result hashes differ")
    print(
        json.dumps(dict(path=str(target), files=len(manifest), mismatches=mismatches))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    main(parser.parse_args().run_name)
