"""Read the recorded runs' own telemetry, gradings and configs into data/replay.json, for the
console's demonstration mode: the 15 public T4 runs of seed 0 (three algorithms, five sizes)
and the lab runs record.py just made. Values are thinned for size (every grading step is
kept), never changed.

    uv run python demo/console/extract.py --lab /tmp/lab --dataset ~/scalelab-runs
"""

import argparse
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
from workflows import ALGOS, COMMIT, HASHES, HERE, SIZES

from scalelab.analysis.scaling import cumulative_compute, pooled_rate
from scalelab.rl.gradings import load_gradings
from scalelab.telemetry.sink import read_metrics

METRICS = {
    "rollout/reward_mean": "reward",
    "policy/flat_groups": "flat",
    "policy/entropy": "entropy",
    "policy/kl_ref": "kl",
    "rollout/length_mean": "length",
    "system/step_s": "step_s",
    "system/generate_s": "gen_s",
    "system/logprobs_s": "lp_s",
    "system/train_s": "train_s",
    "system/peak_memory": "memory",
}


def thin(last: int, keep: set[int], n: int = 260) -> list[int]:
    picks = set(np.unique(np.round(np.geomspace(1, last, n // 2)).astype(int)))
    picks |= set(np.unique(np.round(np.linspace(1, last, n // 2)).astype(int)))
    return sorted(int(s) for s in picks | keep if 1 <= s <= last)


def one_run(home: Path, run_id: str, ops: str) -> dict:
    rows = [r for r in read_metrics(home, run_id) if r.layer is None and r.metric in METRICS]
    by_step: dict[int, dict] = {}
    for r in rows:
        by_step.setdefault(r.step, {})[METRICS[r.metric]] = r.value
    compute = cumulative_compute(read_metrics(home, run_id))
    gradings = load_gradings(home, run_id)
    graded = []
    for g in gradings:
        rate, n = pooled_rate(g, ops)
        whole = {res.name: round(100 * res.pass_rate, 2) for res in g.greedy if "/" not in res.name}
        graded.append({"step": g.step, "R": round(100 * rate, 2), "n": n, "sets": whole})
    last = max(by_step)
    steps = thin(last, {g["step"] for g in graded})
    cols = ["step", "C", *METRICS.values()]
    table = []
    for s in steps:
        row = by_step.get(s, {})
        table.append(
            [s, float(f"{compute.get(s, 0):.4g}")]
            + [
                None if row.get(c) is None or not np.isfinite(row[c]) else float(f"{row[c]:.4g}")
                for c in cols[2:]
            ]
        )
    return {"cols": cols, "rows": table, "gradings": graded, "last": last}


def registry_info(home: Path, run_id: str) -> dict:
    with sqlite3.connect((home / "registry.db").resolve().as_uri() + "?mode=ro", uri=True) as db:
        run = db.execute(
            "select config_hash, seed, hardware, started_at, ended_at, env_json from runs "
            "where run_id = ?",
            (run_id,),
        ).fetchone()
        config = json.loads(
            db.execute(
                "select config_json from experiments where config_hash = ?", (run[0],)
            ).fetchone()[0]
        )
        anomalies = db.execute(
            "select step, detector, metric, severity from anomalies where run_id = ? order by step",
            (run_id,),
        ).fetchall()
        rt = db.execute("select runtime_json from runtimes where run_id = ?", (run_id,)).fetchone()
    env = json.loads(run[5])
    hw = env.get("hardware", {})
    gpus = hw.get("gpus") or []
    return {
        "config": config,
        "seed": run[1],
        "hardware": (gpus[0].get("name") if gpus and isinstance(gpus[0], dict) else run[2]),
        "started": run[3],
        "ended": run[4],
        "torch": env.get("software", {}).get("packages", {}).get("torch"),
        "anomalies": [
            {"step": a[0], "detector": a[1], "metric": a[2], "severity": a[3]}
            for a in anomalies[:60]
        ],
        "anomalyCount": len(anomalies),
        "anomalySteps": [a[0] for a in anomalies],
        "precision": json.loads(rt[0]).get("precision") if rt else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    a = parser.parse_args()
    dataset = a.dataset.expanduser()
    out: dict = {"t4": {}, "lab": {}}
    probe = f"{HASHES['grpo'][4]}-s0-{COMMIT}"
    out["metricsPerStep"] = len(
        {r.metric for r in read_metrics(dataset, probe) if r.layer is None and r.step == 5}
    )
    for algo in ALGOS:
        for size, h in zip(SIZES, HASHES[algo], strict=True):
            run_id = f"{h}-s0-{COMMIT}"
            info = registry_info(dataset, run_id)
            ops = info["config"]["task"].get("ops") or "+-*"
            out["t4"][f"{algo}|{size}"] = {"id": run_id, **info, **one_run(dataset, run_id, ops)}
            print(algo, size, out["t4"][f"{algo}|{size}"]["last"], "steps", flush=True)
    # the lab's RL runs, named by the transcript that made them
    transcripts = json.loads((HERE / "data" / "transcripts.json").read_text())
    for key, rec in transcripts.items():
        if key == "machine" or rec.get("home") != "lab":
            continue
        for step in rec["steps"]:
            found = [
                m.group(1) for _, line in step["lines"] if (m := re.match(r"run:\s+(\S+)", line))
            ]
            if found and ("rl" in key.split("|")[0] or key.startswith("collapse")):
                run_id = found[0]
                info = registry_info(a.lab, run_id)
                if info["config"].get("rl") is None:
                    continue
                ops = info["config"]["task"].get("ops") or "+-*"
                out["lab"][key] = {"id": run_id, **info, **one_run(a.lab, run_id, ops)}
                print(key, run_id, flush=True)
            if found and key == "warmstart":  # its telemetry is timing only: seconds per step
                rows = read_metrics(a.lab, found[0])
                per = {
                    r.step: r.value for r in rows if r.metric == "system/step_s" and r.layer is None
                }
                out["lab"][key] = {
                    "id": found[0],
                    "step_s": [round(per[s], 4) for s in sorted(per)],
                }
                print(key, found[0], len(per), "steps", flush=True)
    path = HERE / "data" / "replay.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", path, path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
