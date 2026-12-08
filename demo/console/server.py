"""The ScaleLab console, live: serves the console page and runs its workflows for real on
this computer, streaming what ScaleLab prints and the run's own telemetry as it is written.

    uv run python demo/console/server.py            # then open http://127.0.0.1:8770

The page asks for a workflow by id and its parameters by value; the server checks both
against workflows.py and builds the command itself, so it never runs text a browser sent.
It listens on 127.0.0.1 only, and runs one workflow at a time.

  --lab      where the lab's runs go (default ~/scalelab-console), a ScaleLab home
  --dataset  the public dataset's folder (default ~/scalelab-runs), for the analyses
"""

import argparse
import json
import os
import queue
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from workflows import BY_ID, HERE, argv, check, shown

REPO = Path(os.environ.get("SCALELAB_REPO", HERE.parent.parent)).resolve()
SCALELAB = [
    sys.executable,
    "-m",
    "scalelab.cli",
]  # the same everywhere: no venv script paths to guess
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".json": "application/json",
    ".js": "text/javascript",
    ".css": "text/css",
}
DATASET = "argo-navis-research-laboratory/scalelab-runs"
WATCHED = ("rollout/reward_mean", "policy/flat_groups", "system/step_s", "policy/entropy")
busy = threading.Lock()
args: argparse.Namespace


def lab_runs(home: Path) -> list[tuple[str, str, str]]:
    """(run_id, experiment name, status) of the lab's runs, oldest first."""
    if not (home / "registry.db").exists():
        return []
    with sqlite3.connect((home / "registry.db").resolve().as_uri() + "?mode=ro", uri=True) as db:
        return db.execute(
            "select r.run_id, e.name, r.status from runs r join experiments e "
            "on e.config_hash = r.config_hash order by r.started_at"
        ).fetchall()


def warm_start(home: Path) -> str | None:
    done = [run for run, name, status in lab_runs(home) if name == "warmstart" and status == "done"]
    return done[-1] if done else None


def telemetry(home: Path, run_id: str, after: int) -> list[dict]:
    """The run's steps after `after`, read from its metrics files as written."""
    from scalelab.telemetry.sink import read_metrics

    try:
        rows = read_metrics(home, run_id)
    except Exception:  # the first part may not be written yet
        return []
    steps: dict[int, dict] = {}
    for row in rows:
        if row.layer is None and row.metric in WATCHED and row.step > after:
            steps.setdefault(row.step, {"step": row.step})[row.metric] = row.value
    return [steps[s] for s in sorted(steps)]


def run_workflow(workflow: dict, values: dict, out: "queue.Queue[dict | None]") -> None:
    try:
        _run(workflow, values, out)
    finally:
        out.put(None)
        busy.release()  # held from the request: one workflow at a time, even if the page left


def _run(workflow: dict, values: dict, out: "queue.Queue[dict | None]") -> None:
    home = (args.lab if workflow["home"] == "lab" else args.dataset).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    ws = ""
    if workflow.get("needs") == "ws":
        ws = warm_start(home) or ""
        if not ws:
            out.put({"type": "error", "code": "no_ws"})
            return
    if workflow["home"] == "dataset" and not (home / "registry.db").exists():
        out.put({"type": "error", "code": "no_dataset"})
        return
    env = {
        **os.environ,
        "SCALELAB_HOME": str(home),
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    for step in workflow["steps"]:
        before = {run for run, _, _ in lab_runs(home)} if workflow["home"] == "lab" else set()
        command = argv(step, values, ws)
        out.put({"type": "command", "text": shown(step, values, ws or "$WS")})
        start = time.monotonic()
        proc = subprocess.Popen(
            [*SCALELAB, *command],
            cwd=REPO,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        stop = threading.Event()

        def watch(stop: threading.Event = stop, before: set[str] = before) -> None:
            """The new run's telemetry as its sink writes it (every 30 s), then the rest."""
            seen, run_id, last = 0, None, False
            while not last:
                last = stop.wait(1.5)
                if run_id is None:
                    new = [run for run, _, _ in lab_runs(home) if run not in before]
                    run_id = new[0] if new else None
                    if run_id:
                        out.put({"type": "run", "id": run_id})
                if run_id:
                    for row in telemetry(home, run_id, seen):
                        seen = row["step"]
                        out.put({"type": "metrics", **row})

        watcher = threading.Thread(target=watch, daemon=True)
        if workflow.get("streams"):
            watcher.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            out.put(
                {"type": "line", "t": round(time.monotonic() - start, 2), "text": line.rstrip("\n")}
            )
        code = proc.wait()
        stop.set()
        if workflow.get("streams"):
            watcher.join()
        out.put({"type": "exit", "code": code, "seconds": round(time.monotonic() - start, 2)})
        if code:
            break


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a) -> None:  # quiet
        pass

    def send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/status":
            lab = args.lab.expanduser()
            body = {
                "live": True,
                "busy": busy.locked(),
                "ws": warm_start(lab),
                "dataset": (args.dataset.expanduser() / "registry.db").exists(),
                "labRuns": len(lab_runs(lab)),
            }
            return self.send(200, json.dumps(body).encode(), TYPES[".json"])
        if url.path == "/api/run":
            return self.stream(parse_qs(url.query))
        name = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
        path = (HERE / name).resolve()
        if HERE not in path.parents or not path.is_file() or path.suffix not in TYPES:
            return self.send(404, b"not found", "text/plain")
        return self.send(200, path.read_bytes(), TYPES[path.suffix])

    def stream(self, query: dict) -> None:
        workflow = BY_ID.get(query.get("workflow", [""])[0])
        try:
            if workflow is None:
                raise ValueError("unknown workflow")
            values = check(workflow, {k: v[0] for k, v in query.items() if k != "workflow"})
        except ValueError as err:
            return self.send(400, str(err).encode(), "text/plain")
        if not busy.acquire(blocking=False):
            return self.send(409, b"another workflow is running", "text/plain")
        events: queue.Queue[dict | None] = queue.Queue()
        threading.Thread(target=run_workflow, args=(workflow, values, events), daemon=True).start()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while (event := events.get()) is not None:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b'data: {"type": "end"}\n\n')
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page went away; the command still finishes and is recorded


def main() -> None:
    global args
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lab", type=Path, default=Path("~/scalelab-console"))
    parser.add_argument("--dataset", type=Path, default=Path("~/scalelab-runs"))
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--no-browser", action="store_true", help="don't open the page")
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit(f"port {args.port} is taken: start with --port 8771 (or another free port)")
    url = f"http://127.0.0.1:{args.port}"
    dataset = args.dataset.expanduser()
    print(f"ScaleLab console:  {url}   (Ctrl+C stops it)")
    print(f"lab runs go to:    {args.lab.expanduser()}")
    if (dataset / "registry.db").exists():
        print(f"public runs:       {dataset}")
    else:
        print(f"public runs:       not found in {dataset}; workflows 10-14 need them:")
        get = f"uvx --from huggingface_hub hf download {DATASET} --repo-type dataset"
        print(f"  {get} --local-dir {dataset}")
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
