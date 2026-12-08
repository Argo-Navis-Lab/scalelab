# ScaleLab console

A bilingual (English / Turkish) control console for ScaleLab. Pick a workflow, set its
parameters, read the exact `scalelab` command, run it, and follow its output, telemetry and
result in the browser. It runs on macOS, Linux and Windows.

## Run it on your laptop

**1. Install uv** (once). It installs Python and every dependency for you.

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then open a new terminal so `uv` is on the path. You also need `git`.

**2. Get the code and the public runs** (once). The runs (312 MB) are needed for workflows
10-14, the analyses of the 90 GPU runs; workflows 1-9 work without them.

macOS / Linux:

```bash
git clone https://github.com/Argo-Navis-Lab/scalelab
cd scalelab
uvx --from huggingface_hub hf download argo-navis-research-laboratory/scalelab-runs --repo-type dataset --local-dir ~/scalelab-runs
```

Windows (PowerShell):

```powershell
git clone https://github.com/Argo-Navis-Lab/scalelab
cd scalelab
uvx --from huggingface_hub hf download argo-navis-research-laboratory/scalelab-runs --repo-type dataset --local-dir $HOME\scalelab-runs
```

**3. Start the console** from the `scalelab` folder (the same command on every system):

```bash
uv run python demo/console/server.py
```

It opens http://127.0.0.1:8770 in your browser. The first start installs PyTorch and the
other dependencies, which takes a few minutes (several GB on Linux, where PyTorch ships with
its GPU libraries). Start with workflow 1, "Train a small model from scratch": workflows 2, 4,
5 and 9 start from the model it trains. Stop the server with Ctrl+C.

Options: `--port 8771` if 8770 is taken, `--no-browser`, `--lab <folder>` for where the lab's
runs go (default `~/scalelab-console`), `--dataset <folder>` if you downloaded the runs
somewhere else.

## Two modes

- **Live**: the page served by `server.py`. Buttons run the real commands on your computer
  (lab workflows on its CPU, analyses on the public runs) and stream their output and the
  run's telemetry. The telemetry is written by ScaleLab every 30 seconds, so those charts
  fill in batches.
- **Demonstration**: the same page anywhere else, for example as a hosted link. Nothing
  runs: it replays real recordings, each command's own output with its timing (`record.py`)
  and the runs' own telemetry (`extract.py`). The page says which mode it is in.

The Copy button gives each command for macOS / Linux or for Windows PowerShell (switch above
the command), to run it in a terminal yourself.

## How it is built

- `workflows.py`: the single list of workflows. The page shows their commands, the server
  builds them from it (a parameter takes only its listed values: nothing a browser sends is
  run as text), and the recorder records every combination.
- `server.py`: Python's standard library only. Listens on 127.0.0.1, runs one workflow at
  a time, streams events to the page.
- `smoke.py`: starts the server and drives it as the page does. CI runs it on macOS, Linux
  and Windows (`.github/workflows/console.yml`).
- `data/results.json`: the analyses' figures (computed with `scalelab.analysis`: the code
  behind `joint`, `backtest` with 4,000 seed resamples, `versus` and the bootstrap
  intervals) and the cost model's record from `docs/writeups/figs/tables.md`;
  `data/repo.json` counts the package's lines, tests and commits.

Re-record the demonstration data from a clean checkout (runs record the code version):

```bash
uv run python demo/console/workflows.py
uv run python demo/console/record.py --lab /tmp/scalelab-lab --dataset ~/scalelab-runs
uv run python demo/console/extract.py --lab /tmp/scalelab-lab --dataset ~/scalelab-runs
```
