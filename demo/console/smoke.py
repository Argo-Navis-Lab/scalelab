"""The console's smoke test: start server.py on a free port with an empty lab home, then
drive it as the page does (status, the lab workflows in order, refusals) and check what
comes back. Runs on macOS, Linux and Windows; CI runs it on all three.

    uv run python demo/console/smoke.py                  # about 2-4 minutes on a laptop
    uv run python demo/console/smoke.py --dataset ~/scalelab-runs   # the analyses too
"""

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Smoke:
    def __init__(self, base: str) -> None:
        self.base = base
        self.failures: list[str] = []

    def get(self, path: str) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()

    def run(self, query: str) -> list[dict]:
        """One workflow's events, as the page's EventSource receives them."""
        events = []
        with urllib.request.urlopen(f"{self.base}/api/run?{query}", timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("data: "):
                    event = json.loads(line[6:])
                    events.append(event)
                    if event["type"] == "line":
                        print("    " + event["text"], flush=True)
                    if event["type"] == "end":
                        break
        return events

    def check(self, ok: bool, what: str) -> None:
        print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
        if not ok:
            self.failures.append(what)

    def workflow(
        self, query: str, expect: str | None = None, error: str | None = None
    ) -> list[dict]:
        print(f"\n> {query}", flush=True)
        start = time.monotonic()
        events = self.run(query)
        took = time.monotonic() - start
        if error:
            self.check(
                any(e.get("code") == error for e in events), f"{query}: refused with {error}"
            )
            return events
        exits = [e["code"] for e in events if e["type"] == "exit"]
        self.check(
            bool(exits) and all(c == 0 for c in exits),
            f"{query}: exit codes {exits} ({took:.0f} s)",
        )
        if expect:
            lines = [e["text"] for e in events if e["type"] == "line"]
            self.check(any(expect in line for line in lines), f"{query}: printed {expect!r}")
        return events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, help="the public runs; without it, the analyses must be refused"
    )
    a = parser.parse_args()
    lab = Path(tempfile.mkdtemp(prefix="scalelab-console-lab-"))
    dataset = a.dataset.expanduser() if a.dataset else Path(tempfile.mkdtemp(prefix="no-dataset-"))
    port = free_port()
    server = subprocess.Popen(
        [
            sys.executable,
            str(HERE / "server.py"),
            "--lab",
            str(lab),
            "--dataset",
            str(dataset),
            "--port",
            str(port),
            "--no-browser",
        ],
    )
    s = Smoke(f"http://127.0.0.1:{port}")
    try:
        for _ in range(120):
            try:
                code, body = s.get("/api/status")
                break
            except OSError:
                time.sleep(0.5)
        else:
            sys.exit("the server did not start")
        status = json.loads(body)
        s.check(
            code == 200 and status["live"] is True and status["ws"] is None,
            "status: live, no warm start yet",
        )
        code, body = s.get("/")
        s.check(code == 200 and b"ScaleLab console" in body, "the page is served")
        code, _ = s.get("/data/workflows.json")
        s.check(code == 200, "its data are served")
        s.check(s.get("/server.py")[0] == 404, "code files are not served")
        s.check(s.get("/../../etc/hosts")[0] == 404, "nothing outside the console folder is served")
        s.check(
            s.get("/api/run?workflow=rl&algo=evil")[0] == 400,
            "an unlisted parameter value is refused",
        )
        s.check(s.get("/api/run?workflow=rm")[0] == 400, "an unknown workflow is refused")

        s.workflow("workflow=grade", error="no_ws")
        s.workflow("workflow=warmstart", expect="done: ran")
        s.workflow("workflow=grade", expect="arithmetic-2/*")
        s.workflow("workflow=calibrate", expect="saved:")
        s.workflow("workflow=predict&algo=grpo", expect="FLOPs")
        events = s.workflow("workflow=rl&algo=dapo", expect="done: ran")
        s.check(any(e["type"] == "metrics" for e in events), "the RL run's telemetry streamed")
        s.workflow("workflow=validate", expect="verdict:")
        s.workflow("workflow=gains", expect="verdict")
        s.workflow("workflow=change", expect="speedup: predicted")
        if a.dataset:
            s.workflow("workflow=joint&algo=grpo", expect="residuals:")
            s.workflow("workflow=versus&other=dapo&at=samples", expect="m5: other - base")
        else:
            s.workflow("workflow=joint&algo=grpo", error="no_dataset")
    finally:
        server.terminate()
        server.wait(timeout=30)
    if s.failures:
        print(f"\n{len(s.failures)} check(s) failed:", *s.failures, sep="\n  ")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
