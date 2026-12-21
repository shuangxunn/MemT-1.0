"""Collect final tests, dry-run and remote result files without host operations."""

import argparse
import io
import json
import tarfile

from sync_container import OUT, remote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-checks", action="store_true")
    args = parser.parse_args()
    result = remote(
        "reuse_checks = "
        + repr(args.reuse_checks)
        + "\n"
        + """
import json,os,pathlib,subprocess,sys,tarfile
root=pathlib.Path('/workspace/inference')
results=root/'experiments/mem_fairness/results'
results.mkdir(parents=True,exist_ok=True)
env={**os.environ,'CUDA_VISIBLE_DEVICES':''}
summary_file=results/'validation_summary.json'
if reuse_checks and summary_file.exists():
    summary=json.loads(summary_file.read_text())
else:
    tests=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],
                         cwd=root,env=env,capture_output=True,text=True)
    (results/'unit_tests.log').write_text(tests.stdout+tests.stderr)
    summary={'unit_tests_exit_code':tests.returncode}
live=sorted(results.glob('*/live_result.json'))
if live:
    info=json.loads(live[-1].read_text())
    command=info['command']+['--dry-run']
    if not reuse_checks or "dry_run_exit_code" not in summary:
        check=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True)
        (results/'dry_run.log').write_text(check.stdout+check.stderr)
        summary['dry_run_exit_code']=check.returncode
    summary['latest_live_result']=str(live[-1])
    summary['live_ok']=info['ok']
skeleton=sorted(results.glob('*-skeleton/skeleton_result.json'))
if skeleton:
    info=json.loads(skeleton[-1].read_text())
    summary['latest_skeleton_result']=str(skeleton[-1])
    summary['skeleton_ok']=info['ok']
    summary['skeleton_tests_run']=info.get('tests_run',0)
(results/'validation_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary))
"""
    )
    print(result.stdout.decode(), end="")
    if result.stderr:
        print(result.stderr.decode(), end="")
    archive = remote("""
import pathlib,sys,tarfile
root=pathlib.Path('/workspace/inference/experiments/mem_fairness/results')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as out:
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix in {'.json','.log','.md','.txt'} and 'state' not in path.relative_to(root).parts:
            out.add(path,arcname=path.relative_to(root).as_posix(),recursive=False)
""")
    target = (OUT / "results").resolve()
    target.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:gz") as incoming:
        for member in incoming:
            path = (target / member.name).resolve()
            if not path.is_relative_to(target) or not member.isfile():
                raise ValueError("Unexpected result archive member")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(incoming.extractfile(member).read())
    print("Results copied to " + str(target))
    summary = json.loads((target / "validation_summary.json").read_text())
    return (
        0
        if summary["unit_tests_exit_code"] == 0
        and summary.get("dry_run_exit_code") == 0
        and summary.get("live_ok")
        and summary.get("skeleton_ok", True)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
