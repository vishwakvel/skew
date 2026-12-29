"""Run many project commands side by side on Modal, without ever passing a spending limit.

    modal run cloud/run.py --jobs jobs.json --out data/cloud/name --minutes 20

`jobs.json` is a list of {"name": ..., "args": [...]}. Each runs `python -m args`, with "{out}"
replaced by a folder whose files are sent back. Finished jobs are skipped when run again. A job may
also have "env", settings for its process, and "data", the only files of the volume it needs.
"""

import json
import subprocess
from pathlib import Path

import modal

LIMIT = 29.0  # dollars of metered use this month. The workspace's free credits cover 30
CPU, MEMORY_GIB = 2.0, 6.0
LONGEST = 360  # minutes a job may ask for
CPU_HOUR, GIB_HOUR = 0.0473, 0.008  # from `modal billing rates`
HOME, DATA = "/root/skew", "/data"

project = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("gcc", "libc6-dev")
    .uv_pip_install("torch==2.16.0", extra_index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install("numpy==2.5.5", "polars==2.2.0", "scipy==1.18.1", "websockets==17.4")
    .env({"PYTHONPATH": f"{HOME}/src", "THREADS": "2"})
)
for folder in ("src", "configs", "agents", "attackers"):
    if (project / folder).exists():
        image = image.add_local_dir(project / folder, f"{HOME}/{folder}", ignore=["**/__pycache__"])
app = modal.App("skew", image=image)
volume = modal.Volume.from_name("skew-windows", create_if_missing=True)


@app.function(
    cpu=(CPU, CPU),
    memory=(int(1024 * MEMORY_GIB), int(1024 * MEMORY_GIB)),
    volumes={DATA: volume.read_only()},
    timeout=60 * (LONGEST + 10),
    max_containers=60,
    retries=0,
)
def work(job: dict, minutes: float) -> dict:
    import os
    import shutil
    import tempfile
    import time

    here = Path(HOME, "data/windows")
    here.mkdir(parents=True, exist_ok=True)
    for name in job.get("data", ["fit.pt", "fit_delays.pt"]):
        if not (here / name).exists():  # a local copy, because training reads it at random
            shutil.copy(Path(DATA, name), here / name)
    out, began = Path(tempfile.mkdtemp()), time.monotonic()
    args = [a.replace("{out}", str(out)) for a in job["args"]]
    try:
        done = subprocess.run(
            ["python", "-m", *args],
            cwd=HOME,
            env=os.environ | job.get("env", {}),
            capture_output=True,
            text=True,
            timeout=60 * minutes,
        )
        code, text = done.returncode, done.stdout + done.stderr[-4000:]
    except subprocess.TimeoutExpired as late:
        code, text = -1, f"out of time\n{(late.stdout or b'').decode()[-4000:]}"
    files = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    return {
        "name": job["name"],
        "code": code,
        "text": text,
        "files": files,
        "minutes": (time.monotonic() - began) / 60,
    }


LEDGER = project / "data/cloud/spent.json"
HOURLY = CPU * CPU_HOUR + MEMORY_GIB * GIB_HOUR
BEFORE = 3.47  # already used this month when this file was written


def spent() -> float:
    """The larger of the bill, which can lag, and our own count."""
    said = subprocess.run(
        ["modal", "billing", "summary", "--json"], capture_output=True, text=True, check=True
    )
    counted = json.loads(LEDGER.read_text()) if LEDGER.exists() else BEFORE
    return max(float(json.loads(said.stdout)["metered_cost"]), counted)


def count(dollars: float) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    now = json.loads(LEDGER.read_text()) if LEDGER.exists() else BEFORE
    LEDGER.write_text(json.dumps(now + dollars))


@app.local_entrypoint()
def main(jobs: str, out: str, minutes: float = 20):
    if minutes > LONGEST:
        raise SystemExit(f"a job may take {LONGEST} minutes at most")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    todo = [j for j in json.loads(Path(jobs).read_text()) if not (folder / f"{j['name']}.log").exists()]
    # two minutes more than the time limit, for starting up and copying the data
    worst = len(todo) * (minutes + 2) / 60 * HOURLY
    used = spent()
    print(f"{len(todo)} jobs. Used ${used:.2f} this month; this can cost ${worst:.2f} at most")
    if used + worst > LIMIT:
        raise SystemExit(f"refused: that could pass ${LIMIT:.2f}")
    failed = 0
    for r in work.map(todo, kwargs={"minutes": minutes}, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("lost a job:", repr(r)[:300])
            count((minutes + 2) / 60 * HOURLY)
            failed += 1
            continue
        count((r["minutes"] + 1) / 60 * HOURLY)
        for name, data in r["files"].items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        ok = r["code"] == 0
        failed += not ok
        (folder / f"{r['name']}.{'log' if ok else 'failed'}").write_text(r["text"])
        print(r["name"], "done" if ok else "FAILED", f"{r['minutes']:.1f} min", flush=True)
    print(f"finished, {failed} failed")
