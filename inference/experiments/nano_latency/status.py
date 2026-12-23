"""Read compact live experiment status and generation progress in memt-dev."""

import argparse
import importlib.util
from pathlib import Path


def main(name):
    if not name or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("Pass one run directory name")
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "latency_watch", root / "tools/watch_idle_gpus.py"
    )
    watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(watch)
    code = """
import json,pathlib,re
root=pathlib.Path('/workspace/inference/experiments/nano_latency/results')/RUN_NAME
status=json.loads((root/'status.json').read_text())
status.pop('gpu_after',None);status.pop('traceback',None)
logs=sorted(root.glob('server-*.log'),key=lambda p:int(p.stem.split('-')[-1]))
if logs:
    with logs[-1].open('rb') as stream:
        stream.seek(max(0,logs[-1].stat().st_size-20000))
        lines=stream.read().decode(errors='replace').splitlines()
    decode=[line for line in lines if 'Decode batch' in line]
    if decode:
        line=decode[-1]
        match=re.search(r'#full token: (\\d+)',line)
        speed=re.search(r'gen throughput \\(token/s\\): ([\\d.]+)',line)
        status['last_decode']=line
        if match:status['approx_generated_tokens']=max(0,int(match.group(1))-status.get('input_tokens',0))
        if speed:status['recent_tokens_per_second']=float(speed.group(1))
print(json.dumps(status))
"""
    print(
        watch.remote_run(
            watch.DEFAULT_HOST,
            ["/opt/memt-venv/bin/python", "-"],
            ("RUN_NAME=" + repr(name) + "\n" + code).encode(),
        ).strip()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name")
    main(parser.parse_args().run_name)
