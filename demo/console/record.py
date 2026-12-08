"""Record every console workflow once, for real, so the page's demonstration mode can replay
exactly what ScaleLab printed and how long it took. Nothing here is written by hand: each line
is a command's own output, with the second it appeared.

    uv run python demo/console/record.py --lab /tmp/lab --dataset ~/scalelab-runs

The lab workflows run in order in a fresh home on this computer's CPU (the warm start first:
the others start from it); the dataset ones read the public runs. Writes data/transcripts.json.
Paths are shortened to $SCALELAB_HOME so no machine details leave the computer.
"""

import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from workflows import BY_ID, HERE, WORKFLOWS, argv, combos, key, shown

REPO = Path(os.environ.get("SCALELAB_REPO", HERE.parent.parent)).resolve()
SCALELAB = [
    sys.executable,
    "-m",
    "scalelab.cli",
]  # the same everywhere: no venv script paths to guess
LAB_ORDER = [
    "warmstart",
    "grade",
    "calibrate",
    "predict",
    "rl",
    "validate",
    "gains",
    "change",
    "collapse",
]


def machine() -> str:
    try:
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        chip = platform.processor()
    system = "macOS" if platform.system() == "Darwin" else platform.system()
    return f"{chip or platform.machine()} laptop, CPU only ({system})"


def clean(line: str, home: Path) -> str:
    line = line.replace(str(home), "$SCALELAB_HOME").replace(str(REPO), ".")
    return re.sub(r"/Users/[^/\s]+", "~", line)


def execute(args: list[str], home: Path) -> dict:
    env = {
        **os.environ,
        "SCALELAB_HOME": str(home),
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    start = time.monotonic()
    proc = subprocess.Popen(
        [*SCALELAB, *args],
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append([round(time.monotonic() - start, 2), clean(line.rstrip("\n"), home)])
    code = proc.wait()
    return {"lines": lines, "exit": code, "seconds": round(time.monotonic() - start, 2)}


def warm_start(home: Path) -> str:
    """The lab's finished warm start, as the server finds it."""
    import sqlite3

    with sqlite3.connect(home / "registry.db") as db:
        rows = db.execute(
            "select r.run_id from runs r join experiments e on e.config_hash = r.config_hash "
            "where r.status = 'done' and e.name = 'warmstart' order by r.started_at"
        ).fetchall()
    return rows[-1][0]


def record(workflow: dict, values: dict, home: Path, ws: str = "") -> dict:
    steps = []
    for step in workflow["steps"]:
        result = execute(argv(step, values, ws), home)
        steps.append({"command": shown(step, values), **result})
        print(
            f"  {key(workflow, values)}: exit {result['exit']} in {result['seconds']} s", flush=True
        )
        if result["exit"]:
            break
    return {
        "steps": steps,
        "recorded": datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lab", type=Path, required=True, help="a fresh, empty home for the lab runs"
    )
    parser.add_argument("--dataset", type=Path, required=True, help="the public dataset's folder")
    parser.add_argument("--only", choices=["lab", "data"], help="record one group")
    args = parser.parse_args()
    out = HERE / "data" / "transcripts.json"
    found = json.loads(out.read_text()) if out.exists() else {}
    found.setdefault("machine", {})
    if args.only != "data":
        args.lab.mkdir(parents=True, exist_ok=True)
        ws = ""
        for wid in LAB_ORDER:
            workflow = BY_ID[wid]
            for values in combos(workflow):
                found[key(workflow, values)] = {
                    **record(workflow, values, args.lab, ws),
                    "home": "lab",
                }
            if wid == "warmstart":
                ws = warm_start(args.lab)
                found["machine"]["lab"] = machine()
            out.write_text(json.dumps(found, ensure_ascii=False))
    if args.only != "lab":
        jobs = [(w, v) for w in WORKFLOWS if w["home"] == "dataset" for v in combos(w)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            done = pool.map(
                lambda job: (key(*job), record(job[0], job[1], args.dataset.expanduser())), jobs
            )
            for k, result in done:
                found[k] = {**result, "home": "dataset"}
        found["machine"]["dataset"] = machine()
        out.write_text(json.dumps(found, ensure_ascii=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
